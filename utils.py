# utils.py
import os
import cv2
import numpy as np

# Paths for OpenCV DNN face detector (Caffe)
DNN_PROTO = os.path.join("models", "face", "deploy.prototxt")
DNN_MODEL = os.path.join("models", "face", "res10_300x300_ssd_iter_140000.caffemodel")

# Haar cascade fallback (bundled with opencv if installed)
HAAR_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

# Try to load DNN face detector once
_face_net = None
_use_dnn = False

def _init_dnn():
    global _face_net, _use_dnn
    if _face_net is not None:
        return
    try:
        if os.path.exists(DNN_PROTO) and os.path.exists(DNN_MODEL):
            _face_net = cv2.dnn.readNetFromCaffe(DNN_PROTO, DNN_MODEL)
            # prefer CPU; if you have GPU build of OpenCV, comment next line to auto use GPU
            _face_net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            _face_net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
            _use_dnn = True
        else:
            _face_net = None
            _use_dnn = False
    except Exception:
        _face_net = None
        _use_dnn = False

# Haar cascade instance
_haar = None
def _init_haar():
    global _haar
    if _haar is not None:
        return
    try:
        if os.path.exists(HAAR_PATH):
            _haar = cv2.CascadeClassifier(HAAR_PATH)
        else:
            _haar = None
    except Exception:
        _haar = None

def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)

def detect_faces(frame, conf_threshold=0.5):
    """
    Detect faces in BGR frame.
    Returns list of dicts: [{'box': (x,y,w,h), 'conf': float}, ...]
    Coordinates are relative to the frame (pixels).
    """
    try:
        h, w = frame.shape[:2]
    except Exception:
        return []

    # try DNN first
    _init_dnn()
    faces = []
    if _use_dnn and _face_net is not None:
        try:
            blob = cv2.dnn.blobFromImage(frame, 1.0, (300,300), (104.0, 177.0, 123.0), swapRB=False, crop=False)
            _face_net.setInput(blob)
            dets = _face_net.forward()
            for i in range(dets.shape[2]):
                conf = float(dets[0,0,i,2])
                if conf < conf_threshold:
                    continue
                x1 = int(dets[0,0,i,3] * w)
                y1 = int(dets[0,0,i,4] * h)
                x2 = int(dets[0,0,i,5] * w)
                y2 = int(dets[0,0,i,6] * h)
                # convert to x,y,w,h
                x = max(0, x1)
                y = max(0, y1)
                ww = min(w, x2) - x
                hh = min(h, y2) - y
                if ww <= 0 or hh <= 0:
                    continue
                faces.append({'box': (x, y, ww, hh), 'conf': conf})
            return faces
        except Exception:
            # fallback to Haar
            pass

    # Haar fallback
    _init_haar()
    if _haar is not None:
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            rects = _haar.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(30,30))
            for (x,y,wc,hc) in rects:
                faces.append({'box': (int(x), int(y), int(wc), int(hc)), 'conf': 1.0})
            return faces
        except Exception:
            return []

    return faces

def crop_face(frame, box, pad=8):
    """
    Safely crop box (x,y,w,h) from BGR frame with optional padding.
    Returns BGR array or None if invalid.
    """
    try:
        x, y, w, h = box
        h_img, w_img = frame.shape[:2]
        x1 = max(0, int(x - pad))
        y1 = max(0, int(y - pad))
        x2 = min(w_img, int(x + w + pad))
        y2 = min(h_img, int(y + h + pad))
        if x2 <= x1 or y2 <= y1:
            return None
        crop = frame[y1:y2, x1:x2].copy()
        if crop.size == 0:
            return None
        return crop
    except Exception:
        return None

# small convenience: draw boxes on a frame
def draw_faces(frame, faces, color=(0,255,0), thickness=2):
    for f in faces:
        x,y,w,h = f.get('box', (0,0,0,0))
        cv2.rectangle(frame, (x,y), (x+w, y+h), color, thickness)
        conf = f.get('conf', None)
        if conf is not None:
            try:
                cv2.putText(frame, f"{conf:.2f}", (x, max(12,y-6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            except Exception:
                pass
    return frame
