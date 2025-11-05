# scripts/attendance_run.py
import sys
import os
import json
import cv2
import pytz
import time
import numpy as np
import pandas as pd
from datetime import datetime, time as dt_time
from tensorflow.keras.models import load_model

# ensure project root on sys.path (script is inside scripts/)
THIS_FILE = os.path.abspath(__file__)
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(THIS_FILE), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Try to import detect_faces; fallback to empty detector if missing
try:
    from utils import detect_faces
except Exception:
    print("[WARN] could not import detect_faces from utils.py. Faces won't be detected.")
    def detect_faces(frame):
        return []

# CONFIG
BASE_DIR = PROJECT_ROOT
FACE_MODEL_PATH = os.path.join(BASE_DIR, 'models', 'faceid_model.h5')
FACE_LABELS    = os.path.join(BASE_DIR, 'models', 'faceid_labels.json')
EMOTION_MODEL_PATH = os.path.join(BASE_DIR, 'models', 'emotion_model.h5')
EMOTION_LABELS     = os.path.join(BASE_DIR, 'models', 'emotion_labels.json')
CSV_OUT = os.path.join(BASE_DIR, 'attendance_log.csv')

TIMEZONE = 'Asia/Kolkata'
WINDOW_START = dt_time(0,0)   # change if needed
WINDOW_END   = dt_time(23,59)

MIN_CONFIDENCE = 0.80
CONFIRM_REQUIRED = 3
FRAME_SKIP = 1

# Tracking params
TRACKER_TTL_FRAMES = 8      # how many frames tracker survives without detection
IOU_MATCH_THRESH = 0.35    # IoU threshold to match detection->tracker
SMOOTHING_ALPHA = 0.4      # for exponential smoothing of box center/size

attendance = {}
pred_buffer = {}

if not os.path.exists(FACE_MODEL_PATH) or not os.path.exists(FACE_LABELS):
    raise SystemExit("Face model/labels missing. Train face model first.")
print("[DEBUG] Loading face model...")
face_model = load_model(FACE_MODEL_PATH)
with open(FACE_LABELS, 'r') as f:
    face_label_map = json.load(f)   # name->index
labels = {int(v): k for k, v in face_label_map.items()}
print(f"[DEBUG] Face labels loaded: {list(face_label_map.keys())[:10]}")

emotion_model = None
emotion_classes = []

print("[DEBUG] Checking emotion model files...")
if os.path.exists(EMOTION_MODEL_PATH) and os.path.exists(EMOTION_LABELS):
    print(f"[DEBUG] Emotion files found: {EMOTION_MODEL_PATH}, {EMOTION_LABELS}")
    try:
        emotion_model = load_model(EMOTION_MODEL_PATH)
        print("[DEBUG] Emotion model loaded successfully.")
        with open(EMOTION_LABELS, 'r') as f:
            emotion_map = json.load(f)
        emotion_classes = [None] * len(emotion_map)
        for name, idx in emotion_map.items():
            emotion_classes[int(idx)] = name
        print("[DEBUG] Emotion classes:", emotion_classes)
    except Exception as e:
        print("[ERROR] Failed to load emotion model or labels:", type(e).__name__, e)
        emotion_model = None
        emotion_classes = []
else:
    print("[DEBUG] Emotion model or labels NOT found at configured paths.")

def now_in_tz():
    return datetime.now(pytz.timezone(TIMEZONE))

def in_time_window():
    t = now_in_tz().time()
    return (t >= WINDOW_START) and (t <= WINDOW_END)

def iou(boxA, boxB):
    # boxes as (x1,y1,x2,y2)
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

def draw_label(img, name, prob, emotion, box, alpha=0.6):
    """
    Improved label renderer:
      - draws semi-transparent black background behind label (less flicker)
      - shows emotion as short text + emoji
      - adjusts scale with image height
      - returns nothing (draws in-place)
    """
    x1,y1,x2,y2 = box
    h_img, w_img = img.shape[:2]
    x1 = max(0, min(w_img-1, int(x1)))
    y1 = max(0, min(h_img-1, int(y1)))
    x2 = max(0, min(w_img-1, int(x2)))
    y2 = max(0, min(h_img-1, int(y2)))

    # Prepare labels
    label1 = f"{name} {prob:.2f}" if prob is not None else name
    # small emoji map (fallback to short text)
    emo_map = {
        'angry': '😠', 'disgust': '🤢', 'fear': '😨', 'happy': '😄',
        'neutral': '😐', 'sad': '😢', 'surprise': '😲', '': ''
    }
    emoji = emo_map.get(emotion, '')
    label2 = f"{emotion} {emoji}" if emotion else ''

    # Compute scale based on image size so UI looks similar on different resolutions
    base_scale = max(0.45, min(1.0, h_img / 720.0))
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = base_scale
    thickness = max(1, int(round(scale*2)))

    # Measure text sizes
    (w1, h1), _ = cv2.getTextSize(label1, font, scale, thickness)
    (w2, h2), _ = cv2.getTextSize(label2, font, scale, thickness) if label2 else ((0,0), None)
    pad = int(round(6 * base_scale))
    text_w = max(w1, w2)
    text_h = h1 + (h2 if label2 else 0)

    # Position: prefer above the box, otherwise below
    prefer_above = (y1 - (text_h + pad*3)) >= 0
    if prefer_above:
        rect_y2 = max(0, y1 - pad)
        rect_y1 = max(0, rect_y2 - (text_h + pad))
    else:
        rect_y1 = min(h_img-1, y2 + pad)
        rect_y2 = min(h_img-1, rect_y1 + (text_h + pad))

    rect_x1 = max(0, x1 - pad)
    rect_x2 = min(w_img-1, rect_x1 + text_w + pad*2)

    # Draw semi-transparent background using overlay -> less flicker and nicer
    overlay = img.copy()
    cv2.rectangle(overlay, (rect_x1, rect_y1), (rect_x2, rect_y2), (0, 0, 0), -1)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)

    # Put text lines with slight padding
    text_x = rect_x1 + pad//1
    text_y = rect_y1 + h1 + (pad//2)
    cv2.putText(img, label1, (text_x, text_y), font, scale, (255,255,255), thickness, cv2.LINE_AA)
    if label2:
        text2_y = text_y + h2 + 2
        cv2.putText(img, label2, (text_x, text2_y), font, scale, (200,200,200), thickness, cv2.LINE_AA)

def mark_absentees_and_finish():
    rows = []
    for name in face_label_map.keys():
        if name not in attendance:
            rows.append({'name': name, 'status': 'absent', 'first_seen': '', 'emotion': ''})
    if rows:
        df = pd.DataFrame(rows)
        if os.path.exists(CSV_OUT):
            df.to_csv(CSV_OUT, mode='a', header=False, index=False)
        else:
            df.to_csv(CSV_OUT, index=False)
    print("Attendance window closed. Results saved to", CSV_OUT)

def log_present(name, emotion):
    if name not in attendance:
        now_str = now_in_tz().strftime("%Y-%m-%d %H:%M:%S")
        attendance[name] = {'status': 'present', 'first_seen': now_str, 'emotion': emotion}
        row = {'name': name, 'status': 'present', 'first_seen': now_str, 'emotion': emotion}
        df = pd.DataFrame([row])
        if os.path.exists(CSV_OUT):
            df.to_csv(CSV_OUT, mode='a', header=False, index=False)
        else:
            df.to_csv(CSV_OUT, index=False)
        print(f"[INFO] Marked present: {name}, emotion: {emotion}, time: {now_str}")

def safe_predict_faceid(X):
    try:
        preds = face_model.predict(X, verbose=0)
        return preds
    except Exception as e:
        print("[WARN] faceid predict failed:", e)
        return None

def safe_predict_emotion(X):
    try:
        preds = emotion_model.predict(X, verbose=0)
        return preds
    except Exception:
        return None

# Load models & labels (redundant guard kept from previous version)
if not os.path.exists(FACE_MODEL_PATH) or not os.path.exists(FACE_LABELS):
    raise SystemExit(f"Face model or labels not found. Expected: {FACE_MODEL_PATH} and {FACE_LABELS}")

print("Loading face recognition model:", FACE_MODEL_PATH)
# (face_model already loaded above; keeping for compatibility)
# face_model = load_model(FACE_MODEL_PATH)
# with open(FACE_LABELS, 'r') as f:
#     face_label_map = json.load(f)
# labels = {int(v): k for k, v in face_label_map.items()}

# trackers: name -> {'box': (x1,y1,x2,y2), 'ttl':int, 'smoothed':(cx,cy,w,h), 'last_prob':float, 'emotion':str}
trackers = {}

def main():
    global pred_buffer
    # camera open + set resolution
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    # small wait so camera auto-adjusts exposure
    time.sleep(0.5)
    if not cap.isOpened():
        raise SystemExit("Cannot open webcam.")
    print("Starting attendance. Time window:", WINDOW_START, "-", WINDOW_END, TIMEZONE)

    frame_count = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("[ERROR] Failed to read frame from camera.")
                break
            display_frame = frame.copy()
            frame_count += 1

            if not in_time_window():
                cv2.putText(display_frame, "Outside attendance window", (10,30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255),2)
                cv2.imshow("Attendance", display_frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                if now_in_tz().time() > WINDOW_END:
                    break
                continue

            if frame_count % FRAME_SKIP != 0:
                # still show previous trackers even on skipped frames
                for tname, tinfo in list(trackers.items()):
                    box = tinfo['box']
                    prob = tinfo.get('last_prob', 1.0)
                    emotion = tinfo.get('emotion', '')
                    cv2.rectangle(display_frame, (box[0], box[1]), (box[2], box[3]), (0,255,0), 2)
                    draw_label(display_frame, tname, prob, emotion, box)
                cv2.imshow("Attendance", display_frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                if now_in_tz().time() > WINDOW_END:
                    break
                continue

            detections = detect_faces(frame) or []
            print(f"[DEBUG] detections: {len(detections)} frame:{frame_count}")

            # Build list of detection boxes and store face crops for prediction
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
                if (x2 - x1) < 30 or (y2 - y1) < 30:
                    continue
                det_items.append({'box':(x1,y1,x2,y2), 'crop': frame[y1:y2, x1:x2]})

                cv2.rectangle(display_frame, (x1,y1), (x2,y2), (0,255,0), 2)

            # match detections to existing trackers by IoU
            matched_trackers = set()
            for det in det_items:
                best_iou = 0.0
                best_name = None
                for tname, tinfo in trackers.items():
                    current_box = tinfo['box']
                    val = iou(det['box'], current_box)
                    if val > best_iou:
                        best_iou = val
                        best_name = tname
                if best_iou >= IOU_MATCH_THRESH:
                    # update matched tracker with smoothed center/size
                    t = trackers[best_name]
                    # convert to center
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
                    t['label_ttl'] = TRACKER_TTL_FRAMES
                    # attach crop for prediction
                    t['pending_crop'] = det['crop']
                    matched_trackers.add(best_name)
                else:
                    # create a temporary unmatched marker — prediction will create new tracker if confident
                    det['unmatched'] = True

            # Predict for trackers that have pending_crop (detections matched) and for unmatched detections
            # First handle existing trackers with pending crops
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
                    preds = safe_predict_faceid(X)
                    if preds is None:
                        continue
                    preds = preds[0]
                    idx = int(np.argmax(preds))
                    prob = float(preds[idx])
                    name_pred = labels.get(idx, 'Unknown')
                    # Update tracker name if predicted name matches the tracker key (should usually)
                    t['last_prob'] = prob
                    # ---- NEW: run emotion prediction for this tracker crop (if available) ----
                    t['emotion'] = t.get('emotion', '')
                    if emotion_model is not None:
                        try:
                            em_in = preprocess_face_for_emotion_from_crop(crop)
                            if em_in.shape == (1,48,48,1):
                                em_preds = safe_predict_emotion(em_in)
                                if em_preds is not None:
                                    em_idx = int(np.argmax(em_preds[0]))
                                    if 0 <= em_idx < len(emotion_classes):
                                        t['emotion'] = emotion_classes[em_idx]
                        except Exception:
                            # keep previous emotion if error
                            pass
                    # ---- end emotion prediction ----
                    # If prediction indicates a different name with high confidence, rename tracker
                    if name_pred != tname and prob >= 0.92:
                        # avoid renaming too easily; only rename if very confident
                        print(f"[DEBUG] renaming tracker {tname} -> {name_pred} (p={prob:.3f})")
                        trackers[name_pred] = trackers.pop(tname)
                        t = trackers.get(name_pred, t)
                    else:
                        # keep same tracker
                        pass

            # Now handle unmatched detections => run prediction and possibly create new trackers
            for det in det_items:
                if det.get('unmatched'):
                    crop = det['crop']
                    try:
                        X = preprocess_face_for_faceid_from_crop(crop)
                    except Exception:
                        continue
                    if X.shape != (1,160,160,3):
                        continue
                    preds = safe_predict_faceid(X)
                    if preds is None:
                        continue
                    preds = preds[0]
                    idx = int(np.argmax(preds))
                    prob = float(preds[idx])
                    name_pred = labels.get(idx, 'Unknown')
                    # compute emotion for this crop (if available)
                    em_name = ''
                    if emotion_model is not None:
                        try:
                            em_in = preprocess_face_for_emotion_from_crop(crop)
                            if em_in.shape == (1,48,48,1):
                                em_preds = safe_predict_emotion(em_in)
                                if em_preds is not None:
                                    em_idx = int(np.argmax(em_preds[0]))
                                    if 0 <= em_idx < len(emotion_classes):
                                        em_name = emotion_classes[em_idx]
                        except Exception:
                            em_name = ''
                    # create a new tracker only if model is sufficiently confident
                    if prob >= MIN_CONFIDENCE:
                        cx,cy,wc,hc = box_to_center(det['box'])
                        trackers[name_pred] = {
                                'box': det['box'],
                                'ttl': TRACKER_TTL_FRAMES,
                                'smoothed': (cx,cy,wc,hc),
                                'last_prob': prob,
                                'emotion': '',
                                'label_ttl': TRACKER_TTL_FRAMES   # keep label visible for several frames
                            }

                        print(f"[DEBUG] new tracker created: {name_pred} p={prob:.3f} box={det['box']} emotion={em_name}")
                        # Also update pred_buffer for confirmation logic
                        pred_buffer[name_pred] = pred_buffer.get(name_pred, 0) + 1
                        if prob >= MIN_CONFIDENCE and pred_buffer.get(name_pred, 0) >= CONFIRM_REQUIRED:
                            # when confirming presence, pass the known tracker emotion
                            log_present(name_pred, trackers[name_pred].get('emotion', ''))
                            pred_buffer[name_pred] = 0

            # For trackers without fresh prediction this frame, reduce TTL and optionally decay pred_buffer
            for tname in list(trackers.keys()):
                t = trackers[tname]
                # reduce ttl if not matched this frame
                # we set ttl earlier to full when matched; so decrement now
                t['ttl'] = t.get('ttl', TRACKER_TTL_FRAMES) - 1
                if t['ttl'] <= 0:
                    # remove tracker
                    del trackers[tname]
                    pred_buffer.pop(tname, None)

            # Finally, draw trackers (stable boxes) and update emotion if model exists
            for tname, tinfo in list(trackers.items()):
                if 'smoothed' in tinfo:
                    scx, scy, sw, sh = tinfo['smoothed']
                    box = center_to_box(scx, scy, sw, sh)
                else:
                    box = tinfo['box']

                prob = tinfo.get('last_prob', 1.0)
                emotion = tinfo.get('emotion', '')
                # if there's space, draw rectangle and persistent label from tracker (prevents flicker)
                cv2.rectangle(display_frame, (box[0], box[1]), (box[2], box[3]), (0,255,0), 2)
# draw label only if label_ttl still positive (prevents flicker and keeps it persistent)
                label_ttl = tinfo.get('label_ttl', 0)
                if label_ttl > 0:
                    try:
                        draw_label(display_frame, tname, prob, emotion, box)
                    except Exception:
                        cv2.putText(display_frame, f"{tname}", (box[0], box[1]-10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,0), 2)
                    # decrement label TTL for next frame
                    tinfo['label_ttl'] = label_ttl - 1

                # also print debug line
                print(f"[DEBUG] tracker -> name: {tname}, prob: {prob:.3f}, box: {box}, ttl: {tinfo.get('ttl')}")

                # confirmation logic (if tracker has been seen consecutively)
                pred_buffer[tname] = pred_buffer.get(tname, 0) + 1
                for other in list(pred_buffer.keys()):
                    if other != tname:
                        pred_buffer[other] = max(0, pred_buffer[other] - 1)
                        if pred_buffer[other] == 0:
                            del pred_buffer[other]
                if prob >= MIN_CONFIDENCE and pred_buffer.get(tname, 0) >= CONFIRM_REQUIRED:
                    # ensure we log the current known emotion
                    log_present(tname, tinfo.get('emotion', ''))
                    pred_buffer[tname] = 0

            cv2.imshow("Attendance", display_frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            if now_in_tz().time() > WINDOW_END:
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()
        mark_absentees_and_finish()

if __name__ == "__main__":
    main()
