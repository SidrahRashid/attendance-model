# core.py - video capture, models init, face+emotion processing and simple tracker
import os
import sys
import time
import json
import threading
import traceback
from datetime import datetime
from collections import deque
import cv2
import numpy as np
import pytz

# tensorflow imports
from tensorflow.keras.models import load_model

THIS_FILE = os.path.abspath(__file__)
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(THIS_FILE), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

try:
    from utils import detect_faces
except Exception:
    # fallback stub
    def detect_faces(frame):
        return []

# ------- Configurable Constants --------
TIMEZONE = "Asia/Kolkata"
VERBOSE = False

# Capture / performance tuning
DEFAULT_WIDTH = 640
DEFAULT_HEIGHT = 360
DEFAULT_FPS = 3
EMOTION_SKIP = 6          # run emotion model only every N frames
IOU_MATCH_THRESH = 0.35
TRACKER_TTL_FRAMES = 8
SMOOTHING_ALPHA = 0.4
MIN_CONFIDENCE = 0.80
CONFIRM_REQUIRED = 3
JPEG_QUALITY = 60       # lower for faster encode

# Model paths relative to project root
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
FACE_MODEL_PATH = os.path.join(MODELS_DIR, "faceid_model.h5")
FACE_LABELS_PATH = os.path.join(MODELS_DIR, "faceid_labels.json")
EMOTION_MODEL_PATH = os.path.join(MODELS_DIR, "emotion_model.h5")
EMOTION_LABELS_PATH = os.path.join(MODELS_DIR, "emotion_labels.json")

# --------- State / Globals ----------
_models_initted = False
face_model = None
labels = {}
emotion_model = None
emotion_classes = []

# trackers: name -> dict { box, smoothed, ttl, last_prob, emotion, stable_count }
trackers = {}
_latest_jpeg = None
_latest_frame_ts = None
_streaming_thread = None
_streaming_thread_stop = threading.Event()
_stream_lock = threading.Lock()

# capture parameters
_capture_device = 0
_capture_fps = DEFAULT_FPS
_capture_width = DEFAULT_WIDTH
_capture_height = DEFAULT_HEIGHT

# for attendance logging (simple)
attendance = {}
CSV_OUT = os.path.join(PROJECT_ROOT, "attendance_log.csv")
EXPORTS_DIR = os.path.join(PROJECT_ROOT, "exports") 

# helpers
def _now_tz():
    return datetime.now(pytz.timezone(TIMEZONE))

def _log_debug(*args, **kwargs):
    if VERBOSE:
        print(*args, **kwargs)

def _load_json(path):
    try:
        with open(path, 'r') as f:
            return json.load(f)
    except Exception:
        return None

def init_models():
    """Load models (idempodent)."""
    global _models_initted, face_model, labels, emotion_model, emotion_classes
    if _models_initted:
        _log_debug("[core] models already initialized")
        return
    print("[core] initializing models...")
    # face model + labels
    if os.path.exists(FACE_MODEL_PATH) and os.path.exists(FACE_LABELS_PATH):
        try:
            face_model = load_model(FACE_MODEL_PATH)
            fm = _load_json(FACE_LABELS_PATH)
            # face_label_map: name->idx, produce inv map
            labels = {int(v): k for k, v in fm.items()}
            _log_debug("[core] face labels loaded:", labels)
        except Exception as e:
            print("[core] failed to load face model:", repr(e))
            face_model = None
    else:
        print("[core] face model or labels missing:", FACE_MODEL_PATH, FACE_LABELS_PATH)

    # emotion model + labels
    if os.path.exists(EMOTION_MODEL_PATH) and os.path.exists(EMOTION_LABELS_PATH):
        try:
            emotion_model = load_model(EMOTION_MODEL_PATH)
            em = _load_json(EMOTION_LABELS_PATH)
            # convert to list by idx
            emotion_classes = [None] * len(em)
            for n, idx in em.items():
                emotion_classes[int(idx)] = n
            _log_debug("[core] emotion classes:", emotion_classes)
        except Exception as e:
            print("[core] failed to load emotion model:", repr(e))
            emotion_model = None
            emotion_classes = []
    else:
        _log_debug("[core] emotion model not present; emotion disabled.")

    _models_initted = True
    print("[core] models initialised.")

# -------- Preprocess helpers ----------
def preprocess_face_for_faceid_from_crop(crop_bgr):
    face_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    face_resized = cv2.resize(face_rgb, (160,160), interpolation=cv2.INTER_LINEAR)
    arr = face_resized.astype('float32')/255.0
    return np.expand_dims(arr, 0)

def preprocess_face_for_emotion_from_crop(crop_bgr):
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (48,48), interpolation=cv2.INTER_LINEAR)
    arr = gray.astype('float32')/255.0
    arr = np.expand_dims(arr, -1)
    return np.expand_dims(arr, 0)

# ---------- IoU and box helpers ----------
def iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    interW = max(0, xB - xA)
    interH = max(0, yB - yA)
    interArea = interW * interH
    areaA = max(0, (boxA[2]-boxA[0])) * max(0, (boxA[3]-boxA[1]))
    areaB = max(0, (boxB[2]-boxB[0])) * max(0, (boxB[3]-boxB[1]))
    union = areaA + areaB - interArea
    if union <= 0:
        return 0.0
    return interArea / union

def box_to_center(box):
    x1,y1,x2,y2 = box
    w = max(1, x2-x1)
    h = max(1, y2-y1)
    cx = x1 + w/2.0
    cy = y1 + h/2.0
    return (cx, cy, w, h)

def center_to_box(cx,cy,w,h):
    x1 = int(cx - w/2.0)
    y1 = int(cy - h/2.0)
    x2 = int(cx + w/2.0)
    y2 = int(cy + h/2.0)
    return (x1,y1,x2,y2)

# ---------- Attendance logging ----------
def log_present(name, emotion):
    t = _now_tz()
    if name not in attendance:
        attendance[name] = {'first_seen': t, 'emotion': emotion}
        row = {
            'name': name,
            'status': 'present',
            'first_seen': t.strftime('%Y-%m-%d %H:%M:%S'),
            'emotion': emotion
        }
        try:
            import pandas as pd
            df = pd.DataFrame([row])
            if os.path.exists(CSV_OUT):
                df.to_csv(CSV_OUT, mode='a', header=False, index=False)
            else:
                df.to_csv(CSV_OUT, index=False)
        except Exception:
            pass
        print(f"[{t.strftime('%H:%M:%S')}] Logged attendance: {name} ({emotion})")

# ---------- Capture / processing loop ----------
def _ensure_models():
    if not _models_initted:
        init_models()

def start_capture_if_needed(device=0, fps=DEFAULT_FPS, width=DEFAULT_WIDTH, height=DEFAULT_HEIGHT):
    """Start background capture thread (idempotent)."""
    global _streaming_thread, _streaming_thread_stop, _capture_device, _capture_fps, _capture_width, _capture_height
    _ensure_models()
    if _streaming_thread and _streaming_thread.is_alive():
        _log_debug("[core.capture] already running")
        return
    _capture_device = device
    _capture_fps = fps
    _capture_width = width
    _capture_height = height
    _streaming_thread_stop.clear()
    _streaming_thread = threading.Thread(target=_capture_worker, daemon=True)
    _streaming_thread.start()
    _log_debug("[core] capture thread started")

def stop_capture():
    global _streaming_thread_stop, _streaming_thread
    _streaming_thread_stop.set()
    if _streaming_thread:
        _streaming_thread.join(timeout=2.0)
    _streaming_thread = None
    _log_debug("[core] capture stopped")

def get_latest_frame():
    """Return bytes of latest JPEG or None."""
    global _latest_jpeg, _latest_frame_ts
    with _stream_lock:
        return (_latest_jpeg, _latest_frame_ts)

# Internal safe predict wrappers
def _safe_face_predict(X):
    try:
        preds = face_model.predict(X, verbose=0)
        return preds
    except Exception:
        return None

def _safe_emotion_predict(X):
    try:
        preds = emotion_model.predict(X, verbose=0)
        return None if emotion_model is None else preds
    except Exception:
        return None

def _encode_jpeg(frame):
    # Resize encode as JPEG with configured quality to reduce CPU/transfer
    params = [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY]
    ret, jpeg = cv2.imencode('.jpg', frame, params)
    if not ret:
        return None
    return jpeg.tobytes()

def _capture_worker():
    """Main capture loop: read frames, detect/update trackers, render overlay, store latest jpeg."""
    global _latest_jpeg, _latest_frame_ts, trackers
    cap = cv2.VideoCapture(_capture_device)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, _capture_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, _capture_height)
    # warm-up
    time.sleep(0.4)

    target_delay = 1.0 / max(1, _capture_fps)
    frame_idx = 0
    pred_buffer = {}

    if not cap.isOpened():
        print("[core.capture] Cannot open webcam.")
        return

    print(f"[core.capture] camera opened (device={_capture_device}). Target FPS={_capture_fps}")
    last_time = time.time()

    try:
        while not _streaming_thread_stop.is_set():
            t0 = time.time()
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.02)
                continue
            frame_idx += 1
            display = frame.copy()

            # Face detection
            detections = detect_faces(frame) or []
            _log_debug(f"[DEBUG] detections: {len(detections)} frame:{frame_idx}")

            # Build det_items with cropped boxes
            det_items = []
            for d in detections:
                x,y,w,h = d.get('box', (0,0,0,0))
                pad = 8
                x1 = max(0, int(x - pad))
                y1 = max(0, int(y - pad))
                x2 = min(frame.shape[1], int(x + w + pad))
                y2 = min(frame.shape[0], int(y + h + pad))
                if x2 <= x1 or y2 <= y1:
                    continue
                if (x2-x1) < 28 or (y2-y1) < 28:
                    continue
                det_items.append({'box':(x1,y1,x2,y2), 'crop': frame[y1:y2, x1:x2]})

            # Match detections -> trackers by IoU
            matched = set()
            for det in det_items:
                best_iou = 0.0
                best_name = None
                for tname, tinfo in trackers.items():
                    val = iou(det['box'], tinfo['box'])
                    if val > best_iou:
                        best_iou = val
                        best_name = tname
                if best_iou >= IOU_MATCH_THRESH:
                    t = trackers[best_name]
                    dcx, dcy, dw, dh = box_to_center(det['box'])
                    if 'smoothed' in t:
                        scx, scy, sw, sh = t['smoothed']
                        scx = SMOOTHING_ALPHA * dcx + (1-SMOOTHING_ALPHA) * scx
                        scy = SMOOTHING_ALPHA * dcy + (1-SMOOTHING_ALPHA) * scy
                        sw  = SMOOTHING_ALPHA * dw  + (1-SMOOTHING_ALPHA) * sw
                        sh  = SMOOTHING_ALPHA * dh  + (1-SMOOTHING_ALPHA) * sh
                    else:
                        scx, scy, sw, sh = dcx, dcy, dw, dh
                    t['smoothed'] = (scx, scy, sw, sh)
                    t['box'] = center_to_box(scx, scy, sw, sh)
                    t['ttl'] = TRACKER_TTL_FRAMES
                    t['pending_crop'] = det['crop']
                    matched.add(best_name)
                else:
                    det['unmatched'] = True

            # Update matched trackers: run faceid (and optionally emotion)
            for tname in list(trackers.keys()):
                t = trackers[tname]
                if 'pending_crop' in t:
                    crop = t.pop('pending_crop')
                    try:
                        X = preprocess_face_for_faceid_from_crop(crop)
                    except Exception:
                        continue
                    if X.shape != (1,160,160,3):
                        continue
                    preds = _safe_face_predict(X)
                    if preds is None:
                        continue
                    preds = preds[0]
                    idx = int(np.argmax(preds))
                    prob = float(preds[idx])
                    name_pred = labels.get(idx, 'Unknown')
                    t['last_prob'] = prob
                    # rename if very confident and differs (avoid flip-flop)
                    if name_pred != tname and prob >= 0.92:
                        trackers[name_pred] = trackers.pop(tname)
                        t = trackers.get(name_pred, t)
                        tname = name_pred
                        _log_debug(f"[DEBUG] renaming tracker -> {tname}")
                    # emotion: only every EMOTION_SKIP frames and only if model present
                    if emotion_model is not None and (frame_idx % EMOTION_SKIP == 0):
                        try:
                            XE = preprocess_face_for_emotion_from_crop(crop)
                            epreds = _safe_emotion_predict(XE)
                            if epreds is not None:
                                eidx = int(np.argmax(epreds[0]))
                                t['emotion'] = emotion_classes[eidx] if eidx < len(emotion_classes) else ''
                        except Exception:
                            t['emotion'] = t.get('emotion', '')
                    else:
                        t['emotion'] = t.get('emotion', '')

            # Create trackers for unmatched detections with confident faceid
            for det in det_items:
                if det.get('unmatched'):
                    crop = det['crop']
                    try:
                        X = preprocess_face_for_faceid_from_crop(crop)
                    except Exception:
                        continue
                    if X.shape != (1,160,160,3):
                        continue
                    preds = _safe_face_predict(X)
                    if preds is None:
                        continue
                    preds = preds[0]
                    idx = int(np.argmax(preds))
                    prob = float(preds[idx])
                    name_pred = labels.get(idx, 'Unknown')
                    if prob >= MIN_CONFIDENCE:
                        cx,cy,wc,hc = box_to_center(det['box'])
                        trackers[name_pred] = {
                            'box': det['box'],
                            'ttl': TRACKER_TTL_FRAMES,
                            'smoothed': (cx,cy,wc,hc),
                            'last_prob': prob,
                            'emotion': ''
                        }
                        pred_buffer[name_pred] = pred_buffer.get(name_pred, 0) + 1
                        if pred_buffer.get(name_pred, 0) >= CONFIRM_REQUIRED:
                            log_present(name_pred, '')
                            pred_buffer[name_pred] = 0
                        _log_debug(f"[DEBUG] new tracker created: {name_pred} p={prob:.3f} box={det['box']}")

            # Decrement TTL for trackers not matched this frame
            for tname in list(trackers.keys()):
                t = trackers[tname]
                # if matched we reset ttl earlier; so decrement now
                t['ttl'] = t.get('ttl', TRACKER_TTL_FRAMES) - 1
                if t['ttl'] <= 0:
                    del trackers[tname]
                    pred_buffer.pop(tname, None)

            # Draw trackers and update confirmation buffer
            for tname, tinfo in list(trackers.items()):
                box = tinfo['box']
                prob = tinfo.get('last_prob', 1.0)
                emotion = tinfo.get('emotion', '')
                cv2.rectangle(display, (box[0], box[1]), (box[2], box[3]), (0,200,0), 2)
                label = f"{tname} {prob:.2f}"
                cv2.putText(display, label, (box[0], box[1]-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
                if emotion:
                    cv2.putText(display, emotion, (box[0], box[1]-30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,200), 1)
                _log_debug(f"[DEBUG] tracker -> name: {tname}, prob: {prob:.3f}, box: {box}, ttl: {tinfo.get('ttl')}")

                pred_buffer[tname] = pred_buffer.get(tname, 0) + 1
                for other in list(pred_buffer.keys()):
                    if other != tname:
                        pred_buffer[other] = max(0, pred_buffer[other] - 1)
                        if pred_buffer[other] == 0:
                            del pred_buffer[other]
                if prob >= MIN_CONFIDENCE and pred_buffer.get(tname, 0) >= CONFIRM_REQUIRED:
                    log_present(tname, emotion)
                    pred_buffer[tname] = 0

            # store latest jpeg
            jpeg = _encode_jpeg(display)
            with _stream_lock:
                _latest_jpeg = jpeg
                _latest_frame_ts = time.time()

            # throttle to target_fps
            elapsed = time.time() - t0
            to_sleep = target_delay - elapsed
            if to_sleep > 0:
                time.sleep(min(to_sleep, 0.5))

    except Exception as e:
        print("[core.capture] exception in capture loop:", repr(e))
        traceback.print_exc()
    finally:
        try:
            cap.release()
        except Exception:
            pass
        with _stream_lock:
            _latest_jpeg = None
        print("[core.capture] worker exiting")

# -------- Utility functions for flask app ----------
def status():
    return {
        "streaming": _streaming_thread is not None and _streaming_thread.is_alive(),
        "capture_device": _capture_device,
        "fps": _capture_fps,
        "resolution": (_capture_width, _capture_height),
        "latest_frame_ts": _latest_frame_ts,
        "trackers": list(trackers.keys())
    }

def export_attendance_csv(filename=None):
    """
    Write current attendance dict to a CSV file inside EXPORTS_DIR.
    Returns absolute filepath (string) on success, or None on failure.
    """
    try:
        if not os.path.exists(EXPORTS_DIR):
            os.makedirs(EXPORTS_DIR, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        if filename:
            safe_name = filename
        else:
            safe_name = f"attendance_export_{ts}.csv"
        out_path = os.path.join(EXPORTS_DIR, safe_name)

        # Write CSV manually (no heavy deps)
        with open(out_path, 'w', encoding='utf-8') as fh:
            fh.write("name,status,first_seen,emotion\n")
            # present rows
            for name, info in attendance.items():
                first_seen = ""
                if isinstance(info.get('first_seen'), datetime):
                    first_seen = info['first_seen'].strftime("%Y-%m-%d %H:%M:%S")
                else:
                    first_seen = str(info.get('first_seen',''))
                emotion = info.get('emotion','')
                fh.write(f"{name},present,{first_seen},{emotion}\n")
        return out_path
    except Exception as e:
        print("[core] export_attendance_csv failed:", e)
        return None

def status():
    return {
        "streaming": _streaming_thread is not None and _streaming_thread.is_alive(),
        "capture_device": _capture_device,
        "fps": _capture_fps,
        "resolution": (_capture_width, _capture_height),
        "latest_frame_ts": _latest_frame_ts,
        "trackers": list(trackers.keys()),
        "attendance_count": len(attendance)
    }

# If run as script for quick test
if __name__ == "__main__":
    VERBOSE = True
    init_models()
    start_capture_if_needed()
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        stop_capture()
