import cv2
import numpy as np
from tensorflow.keras.models import load_model
import json

# Load emotion model
emotion_model = load_model("./model/emotion_model.h5")

# Load label map
with open("./model/emotion_labels.json", "r") as f:
    emotion_labels = json.load(f)

def detect_emotion(face_img):
    face_img = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
    face_img = cv2.resize(face_img, (48, 48))
    face_img = face_img.astype("float32") / 255.0
    face_img = np.expand_dims(face_img, axis=0)
    face_img = np.expand_dims(face_img, axis=-1)

    preds = emotion_model.predict(face_img, verbose=0)
    label_idx = np.argmax(preds)
    return list(emotion_labels.keys())[label_idx]
