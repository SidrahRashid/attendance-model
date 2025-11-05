# test_face_pred.py
import time, json, os, sys
import numpy as np
import cv2
from tensorflow.keras.models import load_model

# make sure project root is on path
THIS = os.path.abspath(__file__)
ROOT = os.path.abspath(os.path.join(os.path.dirname(THIS), '.'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

try:
    from utils import detect_faces, crop_face
except Exception:
    try:
        from utils import detect_faces
        def crop_face(img, box):
            x,y,w,h = box
            return img[y:y+h, x:x+w]
    except Exception:
        print("[ERROR] cannot import detect_faces from utils.py - check utils.py")
        raise SystemExit

MODEL_PATH = os.path.join('models','faceid_model.h5')
LABELS_PATH = os.path.join('models','faceid_labels.json')

print("Loading model:", MODEL_PATH)
m = load_model(MODEL_PATH)
with open(LABELS_PATH,'r') as f:
    name_to_idx = json.load(f)
inv = {int(v):k for k,v in name_to_idx.items()}
print("Labels (name->idx):", name_to_idx)
print("Inv label map (idx->name):", inv)

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("[ERROR] Camera not opened")
    raise SystemExit
print("Camera opened. Warming up for 0.8s...")
time.sleep(0.8)

found = False
for frame_no in range(1,101):
    ret, frame = cap.read()
    if not ret:
        continue
    detections = detect_faces(frame) or []
    print(f"[DEBUG] frame {frame_no} detections: {len(detections)}")
    if len(detections) == 0:
        # show for 0.02s and continue
        cv2.imshow("temp", frame)
        if cv2.waitKey(20) & 0xFF == ord('q'):
            break
        continue
    # use first face
    d = detections[0]
    box = d.get('box') if isinstance(d, dict) else getattr(d, 'box', None)
    if box is None:
        # try (x,y,w,h) fallback
        box = d
    x,y,w,h = box
    x1,y1,x2,y2 = max(0,x-8), max(0,y-8), min(frame.shape[1], x+w+8), min(frame.shape[0], y+h+8)
    crop = frame[y1:y2, x1:x2]
    if crop is None or crop.size==0:
        print("[WARN] empty crop")
        continue

    face_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    face_resized = cv2.resize(face_rgb, (160,160), interpolation=cv2.INTER_LINEAR)
    X = face_resized.astype('float32')/255.0
    X = np.expand_dims(X,0)
    print("Prepared face X shape:", X.shape)

    preds = m.predict(X, verbose=0)[0]
    # print top 5
    top_idx = np.argsort(preds)[::-1][:5]
    print("Top predictions (idx -> name : prob):")
    for ii in top_idx:
        print(f"  {ii} -> {inv.get(int(ii),'?')}: {float(preds[ii]):.6f}")
    found = True
    # show the crop and break
    cv2.imshow("face crop", crop)
    cv2.waitKey(500)
    break

cap.release()
cv2.destroyAllWindows()
if not found:
    print("[RESULT] No faces detected in 100 frames. Try moving into full light and run again.")
else:
    print("[RESULT] Prediction printed above.")
