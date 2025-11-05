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
WINDOW_START = dt_time(9,30)   # change if needed
WINDOW_END   = dt_time(10,00)

MIN_CONFIDENCE = 0.90
CONFIRM_REQUIRED = 4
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

def draw_label(img, name, prob, emotion, box):
    x1,y1,x2,y2 = box
    h, w = img.shape[:2]
    x1 = max(0, min(w-1, int(x1)))
    y1 = max(0, min(h-1, int(y1)))
    x2 = max(0, min(w-1, int(x2)))
    y2 = max(0, min(h-1, int(y2)))

    label1 = f"{name} {prob:.2f}" if prob is not None else name
    label2 = emotion if emotion else ''

    font = cv2.FONT_HERSHEY_SIMPLEX
    base_scale = max(0.45, min(1.0, h / 720.0))
    scale = base_scale
    thickness = max(1, int(round(scale*2)))

    (w1, h1), _ = cv2.getTextSize(label1, font, scale, thickness)
    (w2, h2), _ = cv2.getTextSize(label2, font, scale, thickness) if label2 else ((0,0), None)
    pad = 6
    text_w = max(w1, w2)

    # try above, else below
    if y1 - (h1 + (h2 if label2 else 0) + pad*3) >= 0:
        text_y_bottom = y1 - pad
    else:
        text_y_bottom = min(h-1, y2 + h1 + pad)

    rect_x1 = max(0, x1 - pad)
    rect_x2 = min(w-1, x1 + text_w + pad)
    rect_y2 = text_y_bottom + pad//2
    rect_y1 = max(0, rect_y2 - (h1 + (h2 if label2 else 0) + pad))

    cv2.rectangle(img, (rect_x1, rect_y1), (rect_x2, rect_y2), (0,0,0), -1)
    txt_y = rect_y1 + h1 + (pad//2)
    cv2.putText(img, label1, (rect_x1 + pad//2, txt_y), font, scale, (255,255,255), thickness, cv2.LINE_AA)
    if label2:
        txt2_y = txt_y + h2 + 2
        cv2.putText(img, label2, (rect_x1 + pad//2, txt2_y), font, scale, (200,200,200), thickness, cv2.LINE_AA)

def log_present(name, emotion):
    t = now_in_tz()
    if name not in attendance:
        attendance[name] = {'first_seen': t, 'emotion': emotion}
        row = {
            'name': name,
            'status': 'present',
            'first_seen': t.strftime('%Y-%m-%d %H:%M:%S'),
            'emotion': emotion
        }
        df = pd.DataFrame([row])
        if os.path.exists(CSV_OUT):
            df.to_csv(CSV_OUT, mode='a', header=False, index=False)
        else:
            df.to_csv(CSV_OUT, index=False)
        print(f"[{t.strftime('%H:%M:%S')}] Present: {name} ({emotion})")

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

def safe_predict_faceid(X):
    try:
        preds = face_model.predict(X, verbose=0)
        return preds
    except Exception as e:
        print("[WARN] faceid predict failed:", e)
        return None

# replaced/strengthened safe_predict_emotion to handle missing model
def safe_predict_emotion(X):
    if emotion_model is None:
        return None
    try:
        preds = emotion_model.predict(X, verbose=0)
        return preds
    except Exception as e:
        print("[WARN] emotion predict failed:", type(e).__name__, e)
        return None

# Load models & labels
if not os.path.exists(FACE_MODEL_PATH) or not os.path.exists(FACE_LABELS):
    raise SystemExit(f"Face model or labels not found. Expected: {FACE_MODEL_PATH} and {FACE_LABELS}")

print("Loading face recognition model:", FACE_MODEL_PATH)
face_model = load_model(FACE_MODEL_PATH)
with open(FACE_LABELS, 'r') as f:
    face_label_map = json.load(f)
labels = {int(v): k for k, v in face_label_map.items()}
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

                    # face id preds
                    preds = preds[0]
                    idx = int(np.argmax(preds))
                    prob = float(preds[idx])
                    name_pred = labels.get(idx, 'Unknown')

                    # debug: show top-3 predictions
                    try:
                        topk = np.argsort(preds)[-3:][::-1]
                        tops = ", ".join([f"{labels.get(int(i),'?')}:{preds[int(i)]:.3f}" for i in topk])
                        print(f"[DEBUG] FaceID top preds: {tops}")
                    except Exception:
                        pass

                    # Update tracker probability
                    t['last_prob'] = prob

                    # --- EMOTION PREDICTION and smoothing for this tracker (use same crop) ---
                    if emotion_model is not None:
                        try:
                            eX = preprocess_face_for_emotion_from_crop(crop)
                            e_preds = safe_predict_emotion(eX)
                            if e_preds is not None:
                                e_idx = int(np.argmax(e_preds[0]))
                                e_label = emotion_classes[e_idx] if (0 <= e_idx < len(emotion_classes)) else ''
                                # maintain a short history for smoothing
                                hist = t.get('emotion_hist', [])
                                hist.append(e_label)
                                if len(hist) > 5:
                                    hist = hist[-5:]
                                t['emotion_hist'] = hist
                                # set the tracker's visible emotion to the mode of history
                                try:
                                    t['emotion'] = max(set(hist), key=hist.count)
                                except Exception:
                                    t['emotion'] = hist[-1] if hist else ''
                        except Exception as e:
                            print("[WARN] emotion predict failed for tracker:", type(e).__name__, e)

                    # If prediction indicates a different name with very high confidence, rename tracker
                    # (raise threshold to avoid accidental renames)
                    RENAME_THRESH = 0.98
                    if name_pred != tname and prob >= RENAME_THRESH and name_pred != 'Unknown':
                        print(f"[DEBUG] renaming tracker {tname} -> {name_pred} (p={prob:.3f})")
                        trackers[name_pred] = trackers.pop(tname)
                        t = trackers.get(name_pred, t)
                    else:
                        # keep same tracker
                        pass


                    # --- EMOTION: run if available and store into tracker ---
                    if emotion_model is not None:
                        try:
                            em_in = preprocess_face_for_emotion_from_crop(crop)
                            print(f"[DEBUG] em_in.shape = {getattr(em_in,'shape',None)}, dtype={getattr(em_in,'dtype',None)}")
                            if em_in.shape == (1,48,48,1):
                                em_preds = safe_predict_emotion(em_in)
                                if em_preds is not None:
                                    em_preds = em_preds[0]
                                    top5 = sorted([(i,float(p)) for i,p in enumerate(em_preds)], key=lambda x:-x[1])[:5]
                                    print(f"[DEBUG] em_preds (top5) = {top5}")
                                    em_idx = int(np.argmax(em_preds))
                                    em_name = emotion_classes[em_idx] if em_idx < len(emotion_classes) else 'unknown'
                                    t['emotion'] = em_name
                                    print(f"[DEBUG] tracker emotion set: {tname} -> {em_name}")
                            else:
                                print("[DEBUG] emotion input has unexpected shape; skipping emotion predict for tracker")
                        except Exception as e:
                            print("[WARN] emotion predict for tracker failed:", type(e).__name__, e)
                    # -------------------------------------------------------

                    # If prediction indicates a different name with very high confidence, rename tracker
                    # (raise threshold to avoid accidental renames)
                    RENAME_THRESH = 0.98
                    if name_pred != tname and prob >= RENAME_THRESH and name_pred != 'Unknown':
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
                    # compute emotion for new tracker if available
                    detected_emotion = ''
                    if emotion_model is not None:
                        try:
                            em_in = preprocess_face_for_emotion_from_crop(crop)
                            print(f"[DEBUG] em_in.shape (new) = {getattr(em_in,'shape',None)}")
                            if em_in.shape == (1,48,48,1):
                                em_preds = safe_predict_emotion(em_in)
                                if em_preds is not None:
                                    em_preds = em_preds[0]
                                    top5 = sorted([(i,float(p)) for i,p in enumerate(em_preds)], key=lambda x:-x[1])[:5]
                                    print(f"[DEBUG] em_preds (top5 new) = {top5}")
                                    em_idx = int(np.argmax(em_preds))
                                    detected_emotion = emotion_classes[em_idx] if em_idx < len(emotion_classes) else ''
                                    print(f"[DEBUG] detected_emotion for new tracker: {detected_emotion}")
                            else:
                                print("[DEBUG] emotion input has unexpected shape for new detection; skipping emotion predict")
                        except Exception as e:
                            print("[WARN] emotion predict for new detection failed:", type(e).__name__, e)
                    # create a new tracker only if model is sufficiently confident
                    if prob >= MIN_CONFIDENCE:
                        cx,cy,wc,hc = box_to_center(det['box'])
                        # initial emotion
                        initial_emotion = ''
                        if emotion_model is not None:
                            try:
                                eX = preprocess_face_for_emotion_from_crop(crop)
                                e_preds = safe_predict_emotion(eX)
                                if e_preds is not None:
                                    e_idx = int(np.argmax(e_preds[0]))
                                    initial_emotion = emotion_classes[e_idx] if e_idx < len(emotion_classes) else ''
                                    # create short history
                                    emotion_hist = [initial_emotion]
                                else:
                                    emotion_hist = []
                            except Exception as e:
                                print("[WARN] emotion predict failed on new tracker:", e)
                                emotion_hist = []
                        else:
                            emotion_hist = []

                        trackers[name_pred] = {
                            'box': det['box'],
                            'ttl': TRACKER_TTL_FRAMES,
                            'smoothed': (cx,cy,wc,hc),
                            'last_prob': prob,
                            'emotion': initial_emotion,
                            'emotion_hist': emotion_hist
                        }
                        print(f"[DEBUG] new tracker created: {name_pred} p={prob:.3f} box={det['box']}")

                        pred_buffer[name_pred] = pred_buffer.get(name_pred, 0) + 1
                        if prob >= MIN_CONFIDENCE and pred_buffer.get(name_pred, 0) >= CONFIRM_REQUIRED:
                            log_present(name_pred, detected_emotion)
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
                box = tinfo['box']
                prob = tinfo.get('last_prob', 1.0)
                emotion = tinfo.get('emotion', '')
                # if there's space, draw rectangle and persistent label from tracker (prevents flicker)
                cv2.rectangle(display_frame, (box[0], box[1]), (box[2], box[3]), (0,255,0), 2)
                try:
                    draw_label(display_frame, tname, prob, emotion, box)
                except Exception:
                    cv2.putText(display_frame, f"{tname}", (box[0], box[1]-10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,0), 2)

                # also print debug line
                print(f"[DEBUG] tracker -> name: {tname}, prob: {prob:.3f}, box: {box}, ttl: {tinfo.get('ttl')}, emotion={tinfo.get('emotion','')}, hist_len={len(tinfo.get('emotion_hist',[]))}")


                # confirmation logic (if tracker has been seen consecutively)
                pred_buffer[tname] = pred_buffer.get(tname, 0) + 1
                for other in list(pred_buffer.keys()):
                    if other != tname:
                        pred_buffer[other] = max(0, pred_buffer[other] - 1)
                        if pred_buffer[other] == 0:
                            del pred_buffer[other]
                if prob >= MIN_CONFIDENCE and pred_buffer.get(tname, 0) >= CONFIRM_REQUIRED:
                    log_present(tname, emotion)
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
