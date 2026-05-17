import os
import sys
import glob
import time
import threading
import tempfile
from pathlib import Path
import subprocess
from datetime import datetime, timedelta

import cv2
import numpy as np
from ultralytics import YOLO

from fastapi import FastAPI, UploadFile, File
from fastapi.responses import StreamingResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

# ============================================================
#   SETTINGS
# ============================================================
GENDER_MODEL_PATH  = "my_model/my_model.pt"
POSE_MODEL_PATH    = "my_model/yolo26m-pose.pt"
MIN_THRESH         = 0.6
INPUT_SIZE         = 640
SMOOTH_FACTOR      = 0.8
GHOST_FRAMES       = 15
ZONE_PADDING       = 1.6    # safety zone = bbox size * this
MAX_WOMEN_FOR_ZONE = 2      # only activate zone if women count <= this
# ============================================================

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# ── Global state ─────────────────────────────────────────────
state = {
    "frame":        None,
    "male_count":   0,
    "female_count": 0,
    "alert":        "inactive",   # inactive / monitoring / green / yellow / red
    "fps":          0.0,
    "source":       "none",
    "running":      False,
    "lock":         threading.Lock(),
}

gender_model = None
pose_model   = None
device       = "cpu"
# ----------------- Notification globals -----------------
twilio_client = None
TWILIO_FROM = None
ALERT_TO = None
MEDIA_BASE_URL = None
NOTIFY_COOLDOWN = 300
last_notification_times = {}

try:
    from twilio.rest import Client as TwilioClient
except Exception:
    TwilioClient = None

def init_notifications():
    """Initialize Twilio client and notification settings from environment."""
    global twilio_client, TWILIO_FROM, ALERT_TO, MEDIA_BASE_URL, NOTIFY_COOLDOWN
    acct = os.getenv("TWILIO_ACCOUNT_SID")
    token = os.getenv("TWILIO_AUTH_TOKEN")
    TWILIO_FROM = os.getenv("TWILIO_FROM_NUMBER")
    ALERT_TO = os.getenv("ALERT_TO_NUMBER")
    MEDIA_BASE_URL = os.getenv("MEDIA_BASE_URL")
    try:
        NOTIFY_COOLDOWN = int(os.getenv("NOTIFY_COOLDOWN", str(NOTIFY_COOLDOWN)))
    except Exception:
        pass

    if acct and token and TwilioClient is not None:
        try:
            twilio_client = TwilioClient(acct, token)
            print("✅ Twilio initialized")
        except Exception as e:
            twilio_client = None
            print("⚠️ Twilio initialization failed:", e)
    else:
        print("⚠️ Twilio not configured or library missing. Set TWILIO_ACCOUNT_SID/TWILIO_AUTH_TOKEN and install 'twilio'.")


def send_sms_alert(threat_id, image_path=None):
    """Send an SMS (or MMS if MEDIA_BASE_URL is set) for a detected threat.

    - `threat_id`: numeric id of tracked person
    - `image_path`: local path to saved screenshot (optional)
    """
    global twilio_client, TWILIO_FROM, ALERT_TO, MEDIA_BASE_URL
    if twilio_client is None or not TWILIO_FROM or not ALERT_TO:
        print("⚠️ SMS not sent — Twilio not configured")
        return

    body = f"ALERT: Threat detected (ID {threat_id}) at {datetime.now().isoformat()}"

    try:
        if image_path and MEDIA_BASE_URL:
            media_url = MEDIA_BASE_URL.rstrip("/") + "/" + Path(image_path).name
            msg = twilio_client.messages.create(body=body, from_=TWILIO_FROM, to=ALERT_TO, media_url=[media_url])
        else:
            msg = twilio_client.messages.create(body=body, from_=TWILIO_FROM, to=ALERT_TO)
        print(f"📩 SMS sent (sid={getattr(msg,'sid',None)})")
    except Exception as e:
        print("⚠️ Failed to send SMS via Twilio:", e)


# ── Device detection ─────────────────────────────────────────
def get_device():
    try:
        import torch
        if torch.cuda.is_available():
            print(f"✅ GPU: {torch.cuda.get_device_name(0)}")
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
        pass
    except Exception:
        pass
    print("⚠️  CPU mode")
    return "cpu"


# ── Simple IoU tracker ───────────────────────────────────────
class SimpleTracker:
    def __init__(self, max_lost=15, iou_thresh=0.3):
        self.next_id    = 0
        self.tracks     = {}
        self.max_lost   = max_lost
        self.iou_thresh = iou_thresh

    def _iou(self, a, b):
        ax1,ay1,ax2,ay2 = a
        bx1,by1,bx2,by2 = b
        ix1,iy1 = max(ax1,bx1), max(ay1,by1)
        ix2,iy2 = min(ax2,bx2), min(ay2,by2)
        inter = max(0,ix2-ix1)*max(0,iy2-iy1)
        if inter == 0: return 0.0
        return inter/((ax2-ax1)*(ay2-ay1)+(bx2-bx1)*(by2-by1)-inter)

    def update(self, detections):
        for t in self.tracks.values():
            t["lost"] += 1
        matched, results = set(), []

        for (xyxy, cls, conf) in detections:
            best_id, best_iou = None, self.iou_thresh
            for tid, t in self.tracks.items():
                if tid in matched: continue
                iou = self._iou(xyxy, t["box"])
                if iou > best_iou:
                    best_iou, best_id = iou, tid

            if best_id is not None:
                t = self.tracks[best_id]
                sm = SMOOTH_FACTOR*np.array(t["smoothed_box"])+(1-SMOOTH_FACTOR)*np.array(xyxy)
                t.update({"box":xyxy,"smoothed_box":sm.tolist(),"cls":cls,"lost":0})
                matched.add(best_id)
                results.append((sm, cls, conf, best_id))
            else:
                tid = self.next_id; self.next_id += 1
                self.tracks[tid] = {"box":xyxy,"smoothed_box":list(xyxy),"cls":cls,"lost":0}
                matched.add(tid)
                results.append((np.array(xyxy), cls, conf, tid))

        for tid, t in self.tracks.items():
            if tid not in matched and t["lost"] <= self.max_lost:
                results.append((np.array(t["smoothed_box"]), t["cls"], 0.0, tid))

        self.tracks = {tid:t for tid,t in self.tracks.items() if t["lost"]<=self.max_lost}
        return results


# ── Safety zone ──────────────────────────────────────────────
def get_safety_zone(xmin, ymin, xmax, ymax, frame_shape):
    """Zone size proportional to bbox size (closer = bigger zone)."""
    w = xmax - xmin
    h = ymax - ymin
    pad_x = int(w * ZONE_PADDING * 0.5)
    pad_y = int(h * ZONE_PADDING * 0.5)
    fh, fw = frame_shape[:2]
    zx1 = max(0,    xmin - pad_x)
    zy1 = max(0,    ymin - pad_y)
    zx2 = min(fw-1, xmax + pad_x)
    zy2 = min(fh-1, ymax + pad_y)
    return zx1, zy1, zx2, zy2


def is_inside_zone(person_box, zone):
    px1,py1,px2,py2 = person_box
    zx1,zy1,zx2,zy2 = zone
    cx = (px1+px2)//2
    cy = (py1+py2)//2
    return zx1 <= cx <= zx2 and zy1 <= cy <= zy2


# ── Pose classification (ORIGINAL) ───────────────────────────
def angle_between(a, b, c):
    """Angle at point b formed by a-b-c."""
    a, b, c = np.array(a), np.array(b), np.array(c)
    ba = a - b
    bc = c - b
    cos_a = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    return np.degrees(np.arccos(np.clip(cos_a, -1, 1)))


def classify_pose(keypoints):
    """
    keypoints : np array shape (17, 2) — COCO format

    Returns: 'Normal', 'Defensive', or 'Threat'

    COCO keypoint indices:
    0=nose, 1=left_eye, 2=right_eye, 3=left_ear, 4=right_ear,
    5=left_shoulder, 6=right_shoulder, 7=left_elbow, 8=right_elbow,
    9=left_wrist, 10=right_wrist, 11=left_hip, 12=right_hip,
    13=left_knee, 14=right_knee, 15=left_ankle, 16=right_ankle
    """
    kp = keypoints

    def valid(idx):
        return kp[idx][0] > 0 and kp[idx][1] > 0

    l_shoulder = kp[5];  r_shoulder = kp[6]
    l_elbow    = kp[7];  r_elbow    = kp[8]
    l_wrist    = kp[9];  r_wrist    = kp[10]
    l_hip      = kp[11]; r_hip      = kp[12]
    nose       = kp[0]

    threat_score    = 0
    defensive_score = 0

    # ── THREAT signals ──────────────────────────────────────

    # 1. Arm raised HIGH (wrist above shoulder) + extended
    if valid(5) and valid(7) and valid(9):
        if angle_between(l_shoulder, l_elbow, l_wrist) > 140 and l_wrist[1] < l_shoulder[1]:
            threat_score += 2
    if valid(6) and valid(8) and valid(10):
        if angle_between(r_shoulder, r_elbow, r_wrist) > 140 and r_wrist[1] < r_shoulder[1]:
            threat_score += 2

    # 2. Both wrists above nose (very aggressive)
    if valid(0) and valid(9) and valid(10):
        if l_wrist[1] < nose[1] and r_wrist[1] < nose[1]:
            threat_score += 3

    # 3. Leaning forward aggressively (shoulders far ahead of hips)
    if valid(5) and valid(6) and valid(11) and valid(12):
        shoulder_mid_x = (l_shoulder[0] + r_shoulder[0]) / 2
        hip_mid_x      = (l_hip[0]      + r_hip[0])      / 2
        if abs(shoulder_mid_x - hip_mid_x) > 40:
            threat_score += 1

    # ── DEFENSIVE signals ───────────────────────────────────

    # 1. Arms crossed in front (wrists close together near chest)
    if valid(9) and valid(10) and valid(5) and valid(6):
        wrist_dist     = np.linalg.norm(np.array(l_wrist) - np.array(r_wrist))
        shoulder_width = np.linalg.norm(np.array(l_shoulder) - np.array(r_shoulder))
        if wrist_dist < shoulder_width * 0.5:
            defensive_score += 2

    # 2. Both elbows raised above shoulders (protecting face)
    if valid(7) and valid(8) and valid(5) and valid(6):
        if l_elbow[1] < l_shoulder[1] and r_elbow[1] < r_shoulder[1]:
            defensive_score += 2

    # 3. Crouching (hips lower than usual relative to shoulders)
    if valid(5) and valid(6) and valid(11) and valid(12):
        shoulder_mid_y = (l_shoulder[1] + r_shoulder[1]) / 2
        hip_mid_y      = (l_hip[1]      + r_hip[1])      / 2
        torso_height   = hip_mid_y - shoulder_mid_y
        if torso_height < 60:
            defensive_score += 1

    # ── Classification ───────────────────────────────────────
    if threat_score >= 3:
        return "Threat"
    elif defensive_score >= 2:
        return "Defensive"
    else:
        return "Normal"


# ── Draw alert banner ────────────────────────────────────────
def draw_alert_banner(frame, alert_level):
    h, w = frame.shape[:2]
    if alert_level == "green":
        color, text = (34, 197, 94),   "✓  SAFE — Group of women detected"
    elif alert_level == "yellow":
        color, text = (251, 191, 36),  "⚠  ALERT — Defensive pose detected"
    elif alert_level == "red":
        color, text = (239, 68, 68),   "✦  DANGER — Threat pose detected"
    elif alert_level == "monitoring":
        color, text = (99, 179, 237),  "◉  MONITORING — Watching for threats"
    else:
        return frame

    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h-50), (w, h), color, -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
    cv2.putText(frame, text, (20, h-15),
        cv2.FONT_HERSHEY_DUPLEX, 0.75, (255,255,255), 2)
    return frame


# ── Core detection loop (runs in thread) ────────────────────
def detection_loop(source, source_type, usb_idx=0):
    global state

    tracker = SimpleTracker(max_lost=GHOST_FRAMES)

    CLASS_COLORS = {
        "male":   (228,148,68),
        "man":    (228,148,68),
        "female": (203,108,230),
        "woman":  (203,108,230),
    }

    frame_rate_buffer = []
    frame_count       = 0

    # ✅ NEW: persistent threat storage
    persistent_threats = set()

    if source_type in ["video","usb"]:
        cap = cv2.VideoCapture(source if source_type=="video" else usb_idx)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    elif source_type == "image":
        imgs_list = [source]
    elif source_type == "folder":
        exts = ['.jpg','.jpeg','.png','.bmp','.JPG','.JPEG','.PNG','.BMP']
        imgs_list = [f for f in glob.glob(source+"/*") if Path(f).suffix in exts]

    img_count = 0

    with state["lock"]:
        state["running"] = True
        state["alert"]   = "monitoring"

    while state["running"]:
        t_start = time.perf_counter()

        # --- Read frame ---
        if source_type in ["image","folder"]:
            if img_count >= len(imgs_list):
                break
            frame = cv2.imread(imgs_list[img_count])
            img_count += 1
        elif source_type == "video":
            ret, frame = cap.read()
            if not ret: break
        elif source_type == "usb":
            ret, frame = cap.read()
            if not ret or frame is None: break

        frame_count += 1

        # --- Gender detection ---
        gender_res = gender_model(frame, imgsz=INPUT_SIZE, verbose=False, device=device)
        raw_boxes  = gender_res[0].boxes
        det_list   = []

        for i in range(len(raw_boxes)):
            conf = raw_boxes[i].conf.item()
            if conf < MIN_THRESH: continue
            xyxy     = raw_boxes[i].xyxy.cpu().numpy().squeeze().tolist()
            classidx = int(raw_boxes[i].cls.item())
            det_list.append((xyxy, classidx, conf))

        tracked = tracker.update(det_list)
        labels = gender_model.names

        women_boxes = []
        men_boxes   = []
        all_tracked = []

        for (sbox, cls, conf, tid) in tracked:
            if conf == 0.0: continue
            name = labels[cls].lower()
            box  = list(np.array(sbox).astype(int))
            if name in ["female","woman"]:
                women_boxes.append((box, tid))
            elif name in ["male","man"]:
                men_boxes.append((box, tid))
            all_tracked.append((sbox, cls, conf, tid))

        female_count = len(women_boxes)
        male_count   = len(men_boxes)

        alert_level = "monitoring"
        zones       = []
        threat_men  = {}

        if female_count == 0:
            alert_level = "monitoring"

        elif female_count >= 3:
            alert_level = "green"

        else:
            for (wbox, _) in women_boxes:
                zone = get_safety_zone(*wbox, frame.shape)
                zones.append(zone)

                men_in_zone = []
                for (mbox, mtid) in men_boxes:
                    if is_inside_zone(mbox, zone):
                        men_in_zone.append((mbox, mtid))

                for (mbox, mtid) in men_in_zone:
                    mx1, my1, mx2, my2 = mbox
                    crop = frame[max(0,my1-20):min(frame.shape[0],my2+20),
                                 max(0,mx1-20):min(frame.shape[1],mx2+20)]

                    if crop.size == 0:
                        continue

                    pose_res = pose_model(crop, imgsz=INPUT_SIZE,
                                          verbose=False, device=device)

                    pose_label = "Normal"
                    if (pose_res[0].keypoints is not None and
                            len(pose_res[0].keypoints.xy) > 0):
                        kp = pose_res[0].keypoints.xy.cpu().numpy()[0]
                        if kp.shape[0] == 17:
                            pose_label = classify_pose(kp)

                    threat_men[mtid] = pose_label

                    # ✅ STORE THREAT and notify via SMS (with cooldown)
                    if pose_label == "Threat":
                        alert_level = "red"
                        now_ts = time.time()
                        try:
                            with state["lock"]:
                                last = last_notification_times.get(mtid, 0)
                                if now_ts - last >= NOTIFY_COOLDOWN:
                                    os.makedirs("outputs", exist_ok=True)
                                    fname = f"outputs/alert_{mtid}_{int(now_ts)}.jpg"
                                    try:
                                        cv2.imwrite(fname, crop)
                                    except Exception:
                                        fname = None
                                    try:
                                        send_sms_alert(mtid, fname)
                                    except Exception as e:
                                        print("⚠️ SMS send error:", e)
                                    last_notification_times[mtid] = now_ts
                        except Exception:
                            pass
                        persistent_threats.add(mtid)
                    elif pose_label == "Defensive" and alert_level != "red":
                        alert_level = "yellow"

        # ---------------- DRAW ----------------

        for (sbox, cls, conf, tid) in all_tracked:
            xmin,ymin,xmax,ymax = np.array(sbox).astype(int)
            name  = labels[cls].lower()
            color = CLASS_COLORS.get(name, (169,162,241))

            cv2.rectangle(frame, (xmin,ymin), (xmax,ymax), color, 2)

            pose_tag = ""

            # ✅ PRIORITY: persistent threat
            if tid in persistent_threats:
                pose_tag = " [Threat]"
                cv2.rectangle(frame, (xmin,ymin), (xmax,ymax), (0,0,255), 3)

            elif tid in threat_men:
                pl = threat_men[tid]
                pose_tag = f" [{pl}]"

                if pl == "Threat":
                    cv2.rectangle(frame, (xmin,ymin), (xmax,ymax), (0,0,255), 3)
                    persistent_threats.add(tid)
                elif pl == "Defensive":
                    cv2.rectangle(frame, (xmin,ymin), (xmax,ymax), (0,165,255), 3)

            label = f"ID:{tid} {name}: {int(conf*100)}%{pose_tag}"
            cv2.putText(frame, label, (xmin, max(ymin-5,10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 2)

        # ✅ CLEANUP old IDs
        current_ids = set(tracker.tracks.keys())
        persistent_threats.intersection_update(current_ids)

        # --- Encode ---
        _, buf = cv2.imencode(".jpg", frame)

        with state["lock"]:
            state["frame"] = buf.tobytes()
            state["male_count"] = male_count
            state["female_count"] = female_count
            state["alert"] = alert_level

    if source_type in ["video","usb"]:
        cap.release()

    with state["lock"]:
        state["running"] = False
        state["alert"]   = "inactive"


# ── Load models on startup ───────────────────────────────────
@app.on_event("startup")
def load_models():
    global gender_model, pose_model, device
    device       = get_device()
    print("⏳ Loading gender model...")
    gender_model = YOLO(GENDER_MODEL_PATH, task="detect")
    gender_model.to(device)
    print("⏳ Loading pose model...")
    pose_model   = YOLO(POSE_MODEL_PATH)
    pose_model.to(device)
    # initialize notification service (Twilio) after models
    try:
        init_notifications()
    except Exception:
        pass
    print("✅ Models ready!")


# ── API routes ───────────────────────────────────────────────
@app.get("/video_feed")
def video_feed():
    def generate():
        while True:
            with state["lock"]:
                frame = state["frame"]
            if frame:
                yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n")
            time.sleep(0.03)
    return StreamingResponse(generate(),
        media_type="multipart/x-mixed-replace; boundary=frame")


@app.post("/start_webcam")
def start_webcam(cam_index: int = 0):
    with state["lock"]:
        if state["running"]:
            state["running"] = False
    time.sleep(0.6)

    t = threading.Thread(target=detection_loop,
                         args=(cam_index, "usb", cam_index),
                         daemon=True)
    t.start()
    time.sleep(0.3)
    return {"status": "started", "source": "webcam"}


@app.post("/upload_video")
async def upload_video(file: UploadFile = File(...)):
    with state["lock"]:
        if state["running"]:
            state["running"] = False
    time.sleep(0.6)

    suffix = Path(file.filename).suffix
    tmp    = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp.write(await file.read())
    tmp.close()

    t = threading.Thread(target=detection_loop,
                         args=(tmp.name, "video"),
                         daemon=True)
    t.start()
    time.sleep(0.3)
    return {"status": "started", "source": file.filename}


@app.post("/stop")
def stop_detection():
    with state["lock"]:
        state["running"] = False
    return {"status": "stopped"}


@app.get("/stats")
def get_stats():
    with state["lock"]:
        return {
            "male_count":   state["male_count"],
            "female_count": state["female_count"],
            "alert":        state["alert"],
            "fps":          state["fps"],
            "running":      state["running"],
        }


@app.post("/screenshot")
def take_screenshot():
    with state["lock"]:
        frame = state["frame"]
    if frame is None:
        return JSONResponse({"status": "error", "message": "No frame available"})
    os.makedirs("outputs", exist_ok=True)
    fname = f"outputs/capture_{int(time.time())}.jpg"
    with open(fname, "wb") as f:
        f.write(frame)
    return {"status": "saved", "file": fname}


@app.get("/", response_class=HTMLResponse)
def index():
    with open("templates/index.html", "r", encoding="utf-8") as f:
        return f.read()


@app.get("/about", response_class=HTMLResponse)
def about():
    """Serve the About page template."""
    try:
        with open("templates/about.html", "r", encoding="utf-8") as f:
            return f.read()
    except Exception as e:
        return HTMLResponse(content=f"<h1>About page not found</h1><pre>{e}</pre>", status_code=500)


# ── Streamlit control endpoints ─────────────────────────────
streamlit_process = None


def _streamlit_is_running():
        global streamlit_process
        return streamlit_process is not None and streamlit_process.poll() is None


@app.post('/start_streamlit')
def start_streamlit():
        """Start the Streamlit app (app.py) on port 8501 in background."""
        global streamlit_process
        if _streamlit_is_running():
                return JSONResponse({"status": "already_running", "url": "http://localhost:8501"})

        cwd = os.path.dirname(__file__) or '.'
        cmd = [sys.executable, "-m", "streamlit", "run", "app.py", "--server.port", "8501", "--server.headless", "true"]
        try:
                streamlit_process = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                return JSONResponse({"status": "started", "url": "http://localhost:8501"})
        except Exception as e:
                return JSONResponse({"status": "error", "message": str(e)})


@app.post('/stop_streamlit')
def stop_streamlit():
        """Stop the background Streamlit process if running."""
        global streamlit_process
        if not _streamlit_is_running():
                return JSONResponse({"status": "not_running"})
        try:
                streamlit_process.terminate()
                streamlit_process.wait(timeout=4)
        except Exception:
                try:
                        streamlit_process.kill()
                except Exception:
                        pass
        streamlit_process = None
        return JSONResponse({"status": "stopped"})


@app.get('/streamlit', response_class=HTMLResponse)
def streamlit_embed():
        """Return a small page that links to or embeds the Streamlit dashboard."""
        url = "http://localhost:8501"
        html = f"""
        <!doctype html>
        <html>
            <head>
                <meta charset=\"utf-8\"> <meta name=\"viewport\" content=\"width=device-width,initial-scale=1\"> 
                <title>Woman Safety Dashboard</title>
                <style>body{{margin:0;font-family:sans-serif;background:#0f172a;color:#fff;display:flex;flex-direction:column;height:100vh}}.top{{padding:12px;background:#071033}}.tools{{padding:12px;display:flex;gap:8px}}a.btn{{background:#2563eb;color:white;padding:8px 12px;border-radius:8px;text-decoration:none}}iframe{{flex:1;border:0;height:100%}}@media(max-width:720px){{iframe{{height:60vh}}}}</style>
            </head>
            <body>
                <div class=\"top\">
                    <div style=\"display:flex;justify-content:space-between;align-items:center;gap:12px\">
                        <div><strong>Woman Safety — Dashboard</strong></div>
                        <div class=\"tools\">
                            <a class=\"btn\" href=\"{url}\" target=\"_blank\">Open in new tab</a>
                            <a class=\"btn\" href=\"/start_streamlit\" onclick=\"event.preventDefault(); startStreamlit();\">Start Streamlit</a>
                            <a class=\"btn\" href=\"/stop_streamlit\" onclick=\"event.preventDefault(); stopStreamlit();\">Stop Streamlit</a>
                        </div>
                    </div>
                </div>
                <iframe id=\"stFrame\" src=\"{url}\" title=\"Streamlit app\"></iframe>

                <script>
                async function startStreamlit(){{
                    try{{
                        const res = await fetch('/start_streamlit', {{ method:'POST' }});
                        const j = await res.json();
                        if (j.url) window.open(j.url,'_blank');
                        setTimeout(()=>{{ document.getElementById('stFrame').src = '{url}'; }},1200);
                    }}catch(e){{alert(e.message)}}
                }}
                async function stopStreamlit(){{
                    try{{ await fetch('/stop_streamlit', {{ method:'POST' }}); document.getElementById('stFrame').src = 'about:blank'; }}catch(e){{}}
                }}
                </script>
        </body>
        </html>
        """
        return HTMLResponse(content=html)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)