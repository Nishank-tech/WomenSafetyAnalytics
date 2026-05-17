import os
import time
import threading
import tempfile
from datetime import datetime
from collections import deque
from contextlib import asynccontextmanager

import cv2
import numpy as np
from ultralytics import YOLO

from fastapi import FastAPI, UploadFile, File
from fastapi.responses import StreamingResponse, HTMLResponse, JSONResponse, RedirectResponse
import subprocess
import sys
import socket
from fastapi.middleware.cors import CORSMiddleware

# ============================================================
#   SETTINGS
# ============================================================
GENDER_MODEL_PATH   = "my_model/my_model.pt"
POSE_MODEL_PATH     = "my_model/yolo26m-pose.pt"
MIN_THRESH          = 0.7          
INPUT_SIZE          = 640

# Safety zone calibrations
ZONE_SCALE_NEAR     = 1.2           
ZONE_SCALE_MID      = 1.5           
ZONE_SCALE_FAR      = 2.0           

# Temporal smoothing
POSE_HISTORY_LEN    = 20            
THREAT_VOTE_RATIO   = 0.55          
DEFENSIVE_VOTE_RATIO= 0.50          

KP_CONF_THRESH      = 0.4
NOTIFY_COOLDOWN     = 300
MAX_GHOST_FRAMES    = 16
STREAMLIT_PORT      = 8501
FASTAPI_PORT        = 8000

# Subprocess handle for streamlit process
streamlit_process: subprocess.Popen | None = None

# ============================================================
#   GLOBAL STATE & LIFESPAN
# ============================================================

state = {
    "frame":        None,
    "male_count":   0,
    "female_count": 0,
    "alert":        "inactive",
    "fps":          0.0,
    "running":      False,
    "lock":         threading.Lock(),
}

gender_model = None
pose_model   = None
device       = "cpu"

# Notification globals
twilio_client = None
TWILIO_FROM   = None
ALERT_TO      = None
MEDIA_BASE_URL = None
last_notification_times: dict = {}

try:
    from twilio.rest import Client as TwilioClient
except Exception:
    TwilioClient = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Handles startup and shutdown lifecycle events using FastAPI Lifespan."""
    global gender_model, pose_model, device
    
    # --- STARTUP LOGIC ---
    device = get_device()
    gender_model = YOLO(GENDER_MODEL_PATH, task="detect")
    gender_model.to(device)
    pose_model = YOLO(POSE_MODEL_PATH)
    pose_model.to(device)
    try:
        init_notifications()
    except Exception:
        pass
    print("✅ System Ready & Models Loaded via Lifespan!")
    
    yield  # FastAPI runs and processes requests here
    
    # --- SHUTDOWN LOGIC ---
    print("Shutting down applications cleanly...")
    stop_detection()
    stop_streamlit()


app = FastAPI(lifespan=lifespan)
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)

# ============================================================
#   HELPER FUNCTIONS
# ============================================================

def init_notifications():
    global twilio_client, TWILIO_FROM, ALERT_TO, MEDIA_BASE_URL, NOTIFY_COOLDOWN
    acct  = os.getenv("TWILIO_ACCOUNT_SID")
    token = os.getenv("TWILIO_AUTH_TOKEN")
    TWILIO_FROM    = os.getenv("TWILIO_FROM_NUMBER")
    ALERT_TO       = os.getenv("ALERT_TO_NUMBER")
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
            print("⚠️ Twilio initialization failed:", e)


def send_sms_alert(threat_id, image_path=None):
    global twilio_client, TWILIO_FROM, ALERT_TO, MEDIA_BASE_URL
    if twilio_client is None or not TWILIO_FROM or not ALERT_TO:
        return
    body = f"ALERT: Threat detected (ID {threat_id}) at {datetime.now().isoformat()}"
    try:
        if image_path and MEDIA_BASE_URL:
            url = MEDIA_BASE_URL.rstrip("/") + "/" + os.path.basename(image_path)
            msg = twilio_client.messages.create(body=body, from_=TWILIO_FROM, to=ALERT_TO, media_url=[url])
        else:
            msg = twilio_client.messages.create(body=body, from_=TWILIO_FROM, to=ALERT_TO)
        print(f"📩 SMS sent (sid={getattr(msg,'sid',None)})")
    except Exception as e:
        print("⚠️ SMS failed:", e)


def get_device():
    try:
        import torch
        if torch.cuda.is_available():
            print(f"✅ GPU: {torch.cuda.get_device_name(0)}")
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    print("⚠️  CPU mode")
    return "cpu"


def get_safety_zone(xmin, ymin, xmax, ymax, frame_shape):
    w  = xmax - xmin
    h  = ymax - ymin
    fh, fw = frame_shape[:2]

    norm_h = h / fh
    if norm_h > 0.35:          
        scale = ZONE_SCALE_NEAR
    elif norm_h > 0.18:        
        scale = ZONE_SCALE_MID
    else:                      
        scale = ZONE_SCALE_FAR

    pad_x = int(w * scale * 0.5)
    pad_y = int(h * scale * 0.5)

    zx1 = max(0,    xmin - pad_x)
    zy1 = max(0,    ymin - pad_y)
    zx2 = min(fw-1, xmax + pad_x)
    zy2 = min(fh-1, ymax + pad_y)
    return zx1, zy1, zx2, zy2


def is_inside_zone(person_box, zone):
    px1, py1, px2, py2 = person_box
    zx1, zy1, zx2, zy2 = zone
    cx = (px1 + px2) // 2
    cy = (py1 + py2) // 2
    return zx1 <= cx <= zx2 and zy1 <= cy <= zy2


def angle_between(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    ba = a - b
    bc = c - b
    denom = np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6
    return np.degrees(np.arccos(np.clip(np.dot(ba, bc) / denom, -1, 1)))


def classify_pose(keypoints, keypoint_confs):
    kp   = keypoints          
    conf = keypoint_confs     

    def ok(idx):
        return (idx < len(kp) and conf[idx] >= KP_CONF_THRESH and kp[idx][0] > 0 and kp[idx][1] > 0)

    NOSE, L_SH, R_SH, L_EL, R_EL, L_WR, R_WR, L_HIP, R_HIP = 0, 5, 6, 7, 8, 9, 10, 11, 12
    threat_score = 0
    defensive_score = 0

    shoulder_width = 1.0
    if ok(L_SH) and ok(R_SH):
        shoulder_width = max(1.0, np.linalg.norm(kp[L_SH] - kp[R_SH]))

    torso_h = 1.0
    if ok(L_SH) and ok(L_HIP):
        torso_h = max(1.0, abs(kp[L_HIP][1] - kp[L_SH][1]))
    elif ok(R_SH) and ok(R_HIP):
        torso_h = max(1.0, abs(kp[R_HIP][1] - kp[R_SH][1]))

    # 1. Arm raised and extended
    left_arm_raised = False
    right_arm_raised = False

    if ok(L_SH) and ok(L_EL) and ok(L_WR):
        if angle_between(kp[L_SH], kp[L_EL], kp[L_WR]) > 130 and kp[L_WR][1] < kp[L_SH][1]:
            left_arm_raised = True

    if ok(R_SH) and ok(R_EL) and ok(R_WR):
        if angle_between(kp[R_SH], kp[R_EL], kp[R_WR]) > 130 and kp[R_WR][1] < kp[R_SH][1]:
            right_arm_raised = True

    if left_arm_raised and right_arm_raised:
        threat_score += 2       
    elif left_arm_raised or right_arm_raised:
        threat_score += 1       

    # 2. Wrists above nose
    if ok(NOSE) and ok(L_WR) and ok(R_WR):
        l_above = kp[L_WR][1] < kp[NOSE][1]
        r_above = kp[R_WR][1] < kp[NOSE][1]
        if l_above and r_above:
            threat_score += 2   
        elif l_above or r_above:
            threat_score += 1   

    # 3. Aggressive forward lean
    if ok(L_SH) and ok(R_SH) and ok(L_HIP) and ok(R_HIP):
        sh_mid_x  = (kp[L_SH][0] + kp[R_SH][0]) / 2
        hip_mid_x = (kp[L_HIP][0] + kp[R_HIP][0]) / 2
        if (abs(sh_mid_x - hip_mid_x) / shoulder_width) > 0.55:
            threat_score += 1

    # 4. Wide fighting stance
    if ok(L_WR) and ok(R_WR) and ok(L_SH) and ok(R_SH):
        wide_stance  = np.linalg.norm(kp[L_WR] - kp[R_WR]) > shoulder_width * 1.4
        both_high    = kp[L_WR][1] < kp[L_SH][1] and kp[R_WR][1] < kp[R_SH][1]
        if wide_stance and both_high:
            threat_score += 2

    # Defensive signals
    if ok(L_WR) and ok(R_WR) and ok(L_SH) and ok(R_SH):
        if np.linalg.norm(kp[L_WR] - kp[R_WR]) < shoulder_width * 0.4:
            defensive_score += 2

    if ok(L_EL) and ok(R_EL) and ok(L_SH) and ok(R_SH):
        if kp[L_EL][1] < kp[L_SH][1] and kp[R_EL][1] < kp[R_SH][1]:
            defensive_score += 2

    if ok(L_SH) and ok(R_SH) and ok(L_HIP) and ok(R_HIP):
        sh_mid_y  = (kp[L_SH][1] + kp[R_SH][1]) / 2
        hip_mid_y = (kp[L_HIP][1] + kp[R_HIP][1]) / 2
        if (hip_mid_y - sh_mid_y) < torso_h * 0.55:
            defensive_score += 1

    if threat_score >= 5:
        return "Threat"
    elif defensive_score >= 3 and threat_score >= 1:
        return "Defensive"
    return "Normal"


def draw_dashed_rect(frame, pt1, pt2, color, thickness=2, dash_len=10):
    x1, y1 = pt1
    x2, y2 = pt2
    def dash_line(a, b):
        dist = int(np.linalg.norm(np.array(b) - np.array(a)))
        if dist == 0: return
        steps = dist // (dash_len * 2) or 1
        xs = np.linspace(a[0], b[0], steps * 2 + 1).astype(int)
        ys = np.linspace(a[1], b[1], steps * 2 + 1).astype(int)
        for i in range(0, len(xs) - 1, 2):
            cv2.line(frame, (xs[i], ys[i]), (xs[i+1], ys[i+1]), color, thickness)
    dash_line((x1, y1), (x2, y1))
    dash_line((x2, y1), (x2, y2))
    dash_line((x2, y2), (x1, y2))
    dash_line((x1, y2), (x1, y1))


def draw_safety_zone(frame, zone, alert_level, alpha=0.12):
    zx1, zy1, zx2, zy2 = zone
    zone_colors = {
        "monitoring": (99,  179, 237),   
        "green":      (34,  197,  94),   
        "yellow":     (251, 191,  36),   
        "red":        (239,  68,  68),   
    }
    color = zone_colors.get(alert_level, (99, 179, 237))

    overlay = frame.copy()
    cv2.rectangle(overlay, (zx1, zy1), (zx2, zy2), color, -1)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
    cv2.rectangle(frame, (zx1, zy1), (zx2, zy2), color, 2)
    cv2.putText(frame, "Safety Zone", (zx1 + 4, zy1 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)


class PoseVoter:
    def __init__(self):
        self._history: dict[int, deque] = {}

    def vote(self, track_id: int, label: str) -> str:
        if track_id not in self._history:
            self._history[track_id] = deque(maxlen=POSE_HISTORY_LEN)
        self._history[track_id].append(label)
        
        h = self._history[track_id]
        n = len(h)
        if h.count("Threat") / n >= THREAT_VOTE_RATIO:
            return "Threat"
        if h.count("Defensive") / n >= DEFENSIVE_VOTE_RATIO:
            return "Defensive"
        return "Normal"

    def evict(self, active_ids: set):
        for tid in list(self._history.keys()):
            if tid not in active_ids:
                del self._history[tid]


def draw_alert_banner(frame, alert_level):
    h, w = frame.shape[:2]
    palette = {
        "green":      ((34,  197,  94), "✓  SAFE — Group of women detected"),
        "yellow":     ((251, 191,  36), "⚠  ALERT — Defensive pose detected"),
        "red":        ((239,  68,  68), "✦  DANGER — Threat pose detected"),
        "monitoring": ((99,  179, 237), "◉  MONITORING — Watching for threats"),
    }
    if alert_level not in palette:
        return frame
    color, text = palette[alert_level]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h-50), (w, h), color, -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
    cv2.putText(frame, text, (20, h-15), cv2.FONT_HERSHEY_DUPLEX, 0.75, (255, 255, 255), 2)
    return frame

# ============================================================
#   CORE COMPUTER VISION LOOP
# ============================================================

def detection_loop(source, source_type, usb_idx=0):
    global state

    CLASS_COLORS = {"male": (228, 148,  68), "man": (228, 148,  68), "female": (203, 108, 230), "woman": (203, 108, 230)}
    voter = PoseVoter()
    
    ghost_frames_tracker: dict[int, tuple[list, int, list]] = {}
    persistent_threats: set = set()

    if source_type == "usb":
        cap = cv2.VideoCapture(usb_idx)
    else:
        cap = cv2.VideoCapture(source)
    
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    fps_timer = time.time()
    fps_frames = 0

    with state["lock"]:
        state["running"] = True
        state["alert"]   = "monitoring"

    while state["running"]:
        ret, frame = cap.read()
        if not ret or frame is None:
            break

        gender_res = gender_model.track(
            frame, imgsz=INPUT_SIZE, verbose=False, device=device,
            persist=True, tracker="bytetrack.yaml", conf=MIN_THRESH,
        )

        raw_boxes = gender_res[0].boxes
        labels    = gender_model.names

        women_boxes, men_boxes, all_tracked = [], [], []
        current_frame_ids = set()

        if raw_boxes is not None and raw_boxes.id is not None:
            track_ids = raw_boxes.id.int().cpu().tolist()
            for i, tid in enumerate(track_ids):
                conf_val = raw_boxes[i].conf.item()
                if conf_val < MIN_THRESH:
                    continue
                xyxy = raw_boxes[i].xyxy.cpu().numpy().squeeze().astype(int).tolist()
                classidx = int(raw_boxes[i].cls.item())
                name = labels[classidx].lower()

                current_frame_ids.add(tid)
                ghost_frames_tracker[tid] = (xyxy, 0, xyxy.copy())
                all_tracked.append((xyxy, classidx, conf_val, tid))

                if name in ["female", "woman"]:
                    women_boxes.append((xyxy, tid))
                elif name in ["male", "man"]:
                    men_boxes.append((xyxy, tid))

        voter.evict(current_frame_ids)

        female_count = len(women_boxes)
        male_count   = len(men_boxes)
        alert_level  = "monitoring"
        threat_decision: dict[int, str] = {}

        if female_count >= 3:
            alert_level = "green"
            persistent_threats.clear()

        elif female_count in [1, 2]:
            for (wbox, _) in women_boxes:
                zone = get_safety_zone(*wbox, frame.shape)

                for (mbox, mtid) in men_boxes:
                    if not is_inside_zone(mbox, zone):
                        continue

                    mx1, my1, mx2, my2 = mbox
                    pad = 20
                    crop = frame[max(0, my1 - pad): min(frame.shape[0], my2 + pad), max(0, mx1 - pad): min(frame.shape[1], mx2 + pad)]
                    if crop.size == 0:
                        continue

                    pose_label = "Normal"
                    pose_res   = pose_model(crop, imgsz=INPUT_SIZE, verbose=False, device=device)

                    if pose_res[0].keypoints is not None and len(pose_res[0].keypoints.xy) > 0:
                        kp_xy   = pose_res[0].keypoints.xy.cpu().numpy()[0]
                        kp_conf = pose_res[0].keypoints.conf.cpu().numpy()[0] if pose_res[0].keypoints.conf is not None else np.ones(len(kp_xy))

                        if kp_xy.shape[0] == 17:
                            pose_label = classify_pose(kp_xy, kp_conf)

                    voted = voter.vote(mtid, pose_label)
                    threat_decision[mtid] = voted

                    if voted == "Threat":
                        alert_level = "red"
                        persistent_threats.add(mtid)

                        now_ts = time.time()
                        if now_ts - last_notification_times.get(mtid, 0) >= NOTIFY_COOLDOWN:
                            os.makedirs("outputs", exist_ok=True)
                            fname = f"outputs/alert_{mtid}_{int(now_ts)}.jpg"
                            cv2.imwrite(fname, crop)
                            threading.Thread(target=send_sms_alert, args=(mtid, fname), daemon=True).start()
                            last_notification_times[mtid] = now_ts

                    elif voted == "Defensive" and alert_level != "red":
                        alert_level = "yellow"
        else:
            alert_level = "monitoring"
            if not any(tid in ghost_frames_tracker for tid in persistent_threats):
                persistent_threats.clear()

        if any(tid in persistent_threats and tid not in current_frame_ids for tid in ghost_frames_tracker):
            alert_level = "red"

        if female_count in [1, 2]:
            for (wbox, _) in women_boxes:
                zone = get_safety_zone(*wbox, frame.shape)
                draw_safety_zone(frame, zone, alert_level)

        for (box, cls, conf_val, tid) in all_tracked:
            xmin, ymin, xmax, ymax = box
            name  = labels[cls].lower()
            color = CLASS_COLORS.get(name, (169, 162, 241))

            cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), color, 2)
            pose_tag = ""

            if tid in persistent_threats:
                pose_tag = " [THREAT]"
                cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), (0, 0, 255), 3)
            elif tid in threat_decision:
                if threat_decision[tid] == "Defensive":
                    pose_tag = " [Defensive]"
                    cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), (0, 165, 255), 3)

            label = f"ID:{tid} {name}: {int(conf_val*100)}%{pose_tag}"
            cv2.putText(frame, label, (xmin, max(ymin - 5, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)

        for tid in list(ghost_frames_tracker.keys()):
            if tid in current_frame_ids:
                continue

            box, missing_count, ema_box = ghost_frames_tracker[tid]
            missing_count += 1

            if missing_count <= MAX_GHOST_FRAMES:
                try:
                    alpha = 0.72
                    ema_box = [int(alpha * e + (1 - alpha) * b) for e, b in zip(ema_box, box)]
                except Exception:
                    ema_box = box.copy()

                ghost_frames_tracker[tid] = (box, missing_count, ema_box)
                gx1, gy1, gx2, gy2 = ema_box

                if tid in persistent_threats:
                    ghost_color = (0, 0, 255)
                    label_tag = " [THREAT GHOST]"
                else:
                    ghost_color = (0, 200, 255)
                    label_tag = " [lost]"

                overlay = frame.copy()
                cv2.rectangle(overlay, (gx1, gy1), (gx2, gy2), ghost_color, -1)
                cv2.addWeighted(overlay, 0.06, frame, 0.94, 0, frame)

                draw_dashed_rect(frame, (gx1, gy1), (gx2, gy2), ghost_color, thickness=1, dash_len=8)

                label = f"ID:{tid}{label_tag}"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                lx, ly = gx1, max(gy1 - 8, 8)
                cv2.rectangle(frame, (lx - 2, ly - th - 2), (lx + tw + 2, ly + 4), (0, 0, 0), -1)
                cv2.putText(frame, label, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            else:
                del ghost_frames_tracker[tid]
                if tid in persistent_threats:
                    persistent_threats.remove(tid)

        valid_threat_ids = current_frame_ids.union(set(ghost_frames_tracker.keys()))
        persistent_threats.intersection_update(valid_threat_ids)

        frame = draw_alert_banner(frame, alert_level)

        fps_frames += 1
        if fps_frames >= 30:
            elapsed = time.time() - fps_timer
            fps_val  = fps_frames / elapsed if elapsed > 0 else 0
            fps_timer  = time.time()
            fps_frames = 0
            with state["lock"]:
                state["fps"] = round(fps_val, 1)

        _, buf = cv2.imencode(".jpg", frame)
        with state["lock"]:
            state["frame"]        = buf.tobytes()
            state["male_count"]   = male_count
            state["female_count"] = female_count
            state["alert"]        = alert_level

    cap.release()
    with state["lock"]:
        state["running"] = False
        state["alert"]   = "inactive"

# ============================================================
#   FASTAPI ENDPOINTS
# ============================================================

@app.get("/video_feed")
def video_feed():
    def generate():
        while True:
            with state["lock"]:
                frame = state["frame"]
            if frame:
                yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n")
            time.sleep(0.03)
    return StreamingResponse(generate(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.post("/start_webcam")
def start_webcam(cam_index: int = 0):
    with state["lock"]:
        if state["running"]:
            state["running"] = False
    time.sleep(0.4)
    threading.Thread(target=detection_loop, args=(cam_index, "usb", cam_index), daemon=True).start()
    return {"status": "started", "source": "webcam"}


@app.post("/upload_video")
async def upload_video(file: UploadFile = File(...)):
    with state["lock"]:
        if state["running"]:
            state["running"] = False
    time.sleep(0.4)

    suffix = os.path.splitext(file.filename)[1]
    tmp    = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp.write(await file.read())
    tmp.close()

    threading.Thread(target=detection_loop, args=(tmp.name, "video"), daemon=True).start()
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
    try:
        with open("templates/index.html", "r", encoding="utf-8") as f:
            return f.read()
    except Exception:
        return HTMLResponse(content="<h1>Index template missing</h1>", status_code=404)


@app.get("/about", response_class=HTMLResponse)
def about():
    try:
        with open("templates/about.html", "r", encoding="utf-8") as f:
            return f.read()
    except Exception:
        return HTMLResponse(content="<h1>About page not found</h1>", status_code=500)


def _is_port_open(port: int, host: str = "127.0.0.1") -> bool:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(0.5)
    try:
        s.connect((host, port))
        s.close()
        return True
    except Exception:
        return False


@app.post("/start_streamlit")
def start_streamlit():
    """Start Streamlit dashboard as a clean background subprocess."""
    global streamlit_process
    url = f"http://127.0.0.1:{STREAMLIT_PORT}"
    
    if _is_port_open(STREAMLIT_PORT):
        return {"status": "already_running", "url": url}

    cmd = [sys.executable, "-m", "streamlit", "run", "app.py", "--server.port", str(STREAMLIT_PORT), "--server.headless", "true"]
    try:
        streamlit_process = subprocess.Popen(
            cmd, 
            stdout=subprocess.DEVNULL, 
            stderr=subprocess.DEVNULL, 
            cwd=os.getcwd(),
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0
        )
        
        # Actively poll the port for 4 seconds until Streamlit finishes waking up
        for _ in range(20):
            if _is_port_open(STREAMLIT_PORT):
                break
            time.sleep(0.2)
            
    except Exception as e:
        return JSONResponse({"status": "error", "message": str(e)}, status_code=500)

    return {"status": "started", "pid": getattr(streamlit_process, "pid", None), "url": url}


@app.post("/stop_streamlit")
def stop_streamlit():
    """Stop the running Streamlit subprocess cleanly."""
    global streamlit_process
    stopped = False
    if streamlit_process:
        try:
            streamlit_process.terminate()
            streamlit_process.wait(timeout=3)
            stopped = True
        except Exception:
            try:
                streamlit_process.kill()
                stopped = True
            except Exception:
                stopped = False
        streamlit_process = None

    return {"status": "stopped" if stopped else "no_process"}


@app.get("/streamlit")
def streamlit_redirect():
    """Safe gateway redirect route called by home and about page nav links."""
    url = f"http://127.0.0.1:{STREAMLIT_PORT}"
    
    # If it's already active, send the user over immediately
    if _is_port_open(STREAMLIT_PORT):
        return RedirectResponse(url)

    # Otherwise, boot it up in the background
    start_streamlit()
    
    # Check if it loaded in time. If yes, redirect.
    if _is_port_open(STREAMLIT_PORT):
        return RedirectResponse(url)
    else:
        # Fallback graceful UI rendering if the system takes a few extra moments to bind
        return HTMLResponse(
            content=f"<div style='font-family:sans-serif; text-align:center; margin-top:100px;'>"
                    f"<h2>Initializing Woman Safety Analysis Dashboard...</h2>"
                    f"<p>The dashboard environment is loading. If it doesn't open automatically, "
                    f"<strong><a href='{url}' target='_blank'>click here to open dashboard</a></strong>.</p></div>",
            status_code=202
        )


if __name__ == "__main__":
    import uvicorn
    
    # Pre-execution runtime protection check
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.bind(("0.0.0.0", FASTAPI_PORT))
        s.close()
        # Port is unblocked, initialization context handed over to Uvicorn server safely
        uvicorn.run("main:app", host="0.0.0.0", port=FASTAPI_PORT, reload=False)
    except socket.error:
        print(f"\n❌ ERROR: Port {FASTAPI_PORT} is completely locked by an existing process context.")
        print("💡 QUICK FIX: Run 'taskkill /f /im python.exe' in your terminal to kill lingering scripts.")
