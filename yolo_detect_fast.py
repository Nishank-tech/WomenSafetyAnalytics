import os
import sys
import glob
import time

import cv2
import numpy as np
from ultralytics import YOLO

# ============================================================
#   SETTINGS
# ============================================================
MODEL_PATH    = "C:\\Users\\nisha\\WomanSafetyAnalysis\\my_model\\my_model.pt"
MIN_THRESH    = 0.7           # confidence threshold
INPUT_SIZE    = 640           # 320 = faster, 640 = more accurate
SMOOTH_FACTOR = 0.7           # bbox smoothing
GHOST_FRAMES  = 15            # frames to keep box alive after person disappears
# ============================================================


def pick_source():
    print("\n╔══════════════════════════════╗")
    print("║   YOLO Gender Detection      ║")
    print("╠══════════════════════════════╣")
    print("║  1. Webcam (live)            ║")
    print("║  2. Video file               ║")
    print("║  3. Image file               ║")
    print("║  4. Folder (batch images)    ║")
    print("╚══════════════════════════════╝")

    choice = input("\nEnter choice (1-4): ").strip()

    if choice == "1":
        cam = input("Camera index (default 0): ").strip()
        cam = int(cam) if cam.isdigit() else 0
        return f"usb{cam}"
    elif choice == "2":
        path = input("Video file path: ").strip().strip('"')
        if not os.path.isfile(path):
            print("❌ File not found.")
            sys.exit(1)
        return path
    elif choice == "3":
        path = input("Image file path: ").strip().strip('"')
        if not os.path.isfile(path):
            print("❌ File not found.")
            sys.exit(1)
        return path
    elif choice == "4":
        path = input("Folder path: ").strip().strip('"')
        if not os.path.isdir(path):
            print("❌ Folder not found.")
            sys.exit(1)
        return path
    else:
        print("❌ Invalid choice.")
        sys.exit(1)


def get_device():
    try:
        import torch
        if torch.cuda.is_available():
            print(f"✅ GPU detected: {torch.cuda.get_device_name(0)}")
            return "cuda"
        if torch.backends.mps.is_available():
            print("✅ Apple MPS detected")
            return "mps"
    except Exception:
        pass
    print("⚠️  No GPU found — running on CPU")
    return "cpu"


# ── Lightweight position-based tracker ──────────────────────
class SimpleTracker:
    """
    Assigns stable IDs based on IoU overlap between frames.
    No external dependencies — replaces bytetrack entirely.
    """
    def __init__(self, max_lost=15, iou_thresh=0.3):
        self.next_id    = 0
        self.tracks     = {}   # id → {box, cls, lost, smoothed_box}
        self.max_lost   = max_lost
        self.iou_thresh = iou_thresh

    def _iou(self, a, b):
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        if inter == 0:
            return 0.0
        area_a = (ax2 - ax1) * (ay2 - ay1)
        area_b = (bx2 - bx1) * (by2 - by1)
        return inter / (area_a + area_b - inter)

    def update(self, detections):
        """
        detections: list of (xyxy, classidx, conf)
        returns:    list of (smoothed_xyxy, classidx, conf, track_id)
        """
        # increment lost counter for all existing tracks
        for t in self.tracks.values():
            t["lost"] += 1

        matched_ids = set()
        results     = []

        for (xyxy, classidx, conf) in detections:
            best_id  = None
            best_iou = self.iou_thresh

            for tid, t in self.tracks.items():
                if tid in matched_ids:
                    continue
                iou = self._iou(xyxy, t["box"])
                if iou > best_iou:
                    best_iou = iou
                    best_id  = tid

            if best_id is not None:
                # matched existing track
                t = self.tracks[best_id]
                smoothed = (SMOOTH_FACTOR * np.array(t["smoothed_box"])
                            + (1 - SMOOTH_FACTOR) * np.array(xyxy))
                t["box"]          = xyxy
                t["smoothed_box"] = smoothed.tolist()
                t["cls"]          = classidx
                t["lost"]         = 0
                matched_ids.add(best_id)
                results.append((smoothed, classidx, conf, best_id))
            else:
                # new track
                tid = self.next_id
                self.next_id += 1
                self.tracks[tid] = {
                    "box": xyxy, "smoothed_box": list(xyxy),
                    "cls": classidx, "lost": 0
                }
                matched_ids.add(tid)
                results.append((np.array(xyxy), classidx, conf, tid))

        # add ghost boxes (recently lost tracks) so box stays on screen
        for tid, t in self.tracks.items():
            if tid not in matched_ids and t["lost"] <= self.max_lost:
                results.append((
                    np.array(t["smoothed_box"]),
                    t["cls"], 0.0, tid   # conf=0 marks ghost
                ))

        # remove dead tracks
        self.tracks = {tid: t for tid, t in self.tracks.items()
                       if t["lost"] <= self.max_lost}

        return results


def run_detection(source):
    if not os.path.exists(MODEL_PATH):
        print(f"❌ Model not found: {MODEL_PATH}")
        sys.exit(1)

    device  = get_device()
    model   = YOLO(MODEL_PATH, task="detect")
    model.to(device)

    print("⏳ Warming up model...")
    dummy = np.zeros((INPUT_SIZE, INPUT_SIZE, 3), dtype=np.uint8)
    for _ in range(3):
        model(dummy, imgsz=INPUT_SIZE, verbose=False)
    print("✅ Ready!\n")

    labels  = model.names
    tracker = SimpleTracker(max_lost=GHOST_FRAMES)

    img_ext_list = ['.jpg', '.JPG', '.jpeg', '.JPEG', '.png', '.PNG', '.bmp', '.BMP']
    vid_ext_list = ['.avi', '.mov', '.mp4', '.mkv', '.wmv']

    # --- Detect source type ---
    if os.path.isdir(source):
        source_type = "folder"
    elif os.path.isfile(source):
        _, ext = os.path.splitext(source)
        if ext in img_ext_list:
            source_type = "image"
        elif ext in vid_ext_list:
            source_type = "video"
        else:
            print(f"❌ Unsupported file type: {ext}")
            sys.exit(1)
    elif "usb" in source:
        source_type = "usb"
        usb_idx = int(source[3:])
    else:
        print(f"❌ Invalid source: {source}")
        sys.exit(1)

    # --- Open capture ---
    if source_type == "image":
        imgs_list = [source]
    elif source_type == "folder":
        imgs_list = [f for f in glob.glob(source + "/*")
                     if os.path.splitext(f)[1] in img_ext_list]
        print(f"Found {len(imgs_list)} image(s) in folder.")
    elif source_type in ["video", "usb"]:
        cap = cv2.VideoCapture(source if source_type == "video" else usb_idx)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    # male = blue, female = pink
    CLASS_COLORS = {
        "male":   (228, 148, 68),
        "man":    (228, 148, 68),
        "female": (203, 108, 230),
        "woman":  (203, 108, 230),
    }
    DEFAULT_COLOR = (169, 162, 241)

    print("▶  Running  |  Q = quit  |  P = screenshot\n")

    avg_frame_rate    = 0
    frame_rate_buffer = []
    img_count         = 0

    while True:
        t_start = time.perf_counter()

        # --- Read frame ---
        if source_type in ["image", "folder"]:
            if img_count >= len(imgs_list):
                print("✅ All images processed.")
                break
            frame = cv2.imread(imgs_list[img_count])
        elif source_type == "video":
            ret, frame = cap.read()
            if not ret:
                print("✅ End of video.")
                break
        elif source_type == "usb":
            ret, frame = cap.read()
            if not ret or frame is None:
                print("❌ Camera read failed.")
                break

        # --- Inference (plain model(), no tracker dependency) ---
        t1      = time.perf_counter()
        results = model(frame, imgsz=INPUT_SIZE, verbose=False, device=device)
        t2      = time.perf_counter()

        raw_detections = results[0].boxes
        det_list       = []

        for i in range(len(raw_detections)):
            conf = raw_detections[i].conf.item()
            if conf < MIN_THRESH:
                continue
            xyxy     = raw_detections[i].xyxy.cpu().numpy().squeeze().tolist()
            classidx = int(raw_detections[i].cls.item())
            det_list.append((xyxy, classidx, conf))

        # --- Update custom tracker ---
        tracked = tracker.update(det_list)

        object_count = 0
        male_count   = 0
        female_count = 0

        for (smoothed_box, classidx, conf, track_id) in tracked:
            xmin, ymin, xmax, ymax = np.array(smoothed_box).astype(int)
            classname = labels[classidx]
            is_ghost  = (conf == 0.0)   # ghost = lost track, still showing box

            color = CLASS_COLORS.get(classname.lower(), DEFAULT_COLOR)

            # draw box (dashed style for ghost boxes)
            thickness = 1 if is_ghost else 2
            cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), color, thickness)

            if not is_ghost:
                # count only live detections
                if classname.lower() in ["male", "man"]:
                    male_count += 1
                elif classname.lower() in ["female", "woman"]:
                    female_count += 1
                object_count += 1

                # label
                label = f"ID:{track_id} {classname}: {int(conf * 100)}%"
            else:
                label = f"ID:{track_id} {classname} ..."

            labelSize, baseLine = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            label_ymin = max(ymin, labelSize[1] + 10)
            cv2.rectangle(frame,
                (xmin, label_ymin - labelSize[1] - 10),
                (xmin + labelSize[0], label_ymin + baseLine - 10),
                color, cv2.FILLED)
            cv2.putText(frame, label, (xmin, label_ymin - 7),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

        # --- Overlay ---
        infer_ms = (t2 - t1) * 1000
        if source_type in ["video", "usb"]:
            cv2.putText(frame, f"FPS: {avg_frame_rate:.1f}", (10, 20),
                cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 255, 255), 2)
        cv2.putText(frame, f"Total: {object_count}", (10, 40),
            cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 255, 255), 2)
        cv2.putText(frame, f"Male: {male_count}", (10, 65),
            cv2.FONT_HERSHEY_SIMPLEX, .6, (228, 148, 68), 2)
        cv2.putText(frame, f"Female: {female_count}", (10, 90),
            cv2.FONT_HERSHEY_SIMPLEX, .6, (203, 108, 230), 2)
        cv2.putText(frame, f"Device: {device.upper()}  |  imgsz: {INPUT_SIZE}", (10, 115),
            cv2.FONT_HERSHEY_SIMPLEX, .5, (180, 180, 180), 1)
        cv2.putText(frame, f"Inference: {infer_ms:.1f}ms", (10, 135),
            cv2.FONT_HERSHEY_SIMPLEX, .5, (180, 255, 180), 1)

        cv2.imshow("YOLO Detection", frame)
        img_count += 1

        key = cv2.waitKey(1) if source_type in ["video", "usb"] else cv2.waitKey()
        if key in [ord("q"), ord("Q")]:
            break
        elif key in [ord("p"), ord("P")]:
            cv2.imwrite("capture.png", frame)
            print("📸 Saved capture.png")

        # --- FPS ---
        t_stop = time.perf_counter()
        frame_rate_buffer.append(1.0 / (t_stop - t_start))
        if len(frame_rate_buffer) > 60:
            frame_rate_buffer.pop(0)
        avg_frame_rate = np.mean(frame_rate_buffer)

    # --- Cleanup ---
    print(f"\nAverage FPS: {avg_frame_rate:.2f}")
    if source_type in ["video", "usb"]:
        cap.release()
    cv2.destroyAllWindows()


# ============================================================
if __name__ == "__main__":
    source = pick_source()
    run_detection(source)