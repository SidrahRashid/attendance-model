import cv2
import numpy as np
import tensorflow as tf
import json
import time

# Load face detector
face_model_path = "models/face/"
face_net = cv2.dnn.readNetFromCaffe(
    face_model_path + "deploy.prototxt",
    face_model_path + "res10_300x300_ssd_iter_140000.caffemodel"
)

# Load emotion model
emotion_model = tf.keras.models.load_model("models/emotion_model.h5")

# Load labels
with open("models/emotion_labels.json", "r") as f:
    labels = json.load(f)

cap = cv2.VideoCapture(0)

print("Press 'q' to quit. Starting camera...")

frame_skip = 2
count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w = frame.shape[:2]

    # Prepare face detection input
    blob = cv2.dnn.blobFromImage(frame, 1.0, (300, 300), (104, 177, 123))
    face_net.setInput(blob)
    detections = face_net.forward()

    # Process detection every 3 frames only (speed boost)
    for i in range(0, detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence > 0.6:
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            x1, y1, x2, y2 = box.astype(int)

            face = frame[y1:y2, x1:x2]
            if face.size > 0:
                face = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
                face = cv2.resize(face, (48, 48))
                face = face.reshape(1, 48, 48, 1) / 255.0

                # Predict emotion
                if count % frame_skip == 0:  
                    preds = emotion_model.predict(face, verbose=0)
                    emotion = labels[str(np.argmax(preds))]
                count += 1

                # Draw on screen
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 0), 2)
                cv2.putText(frame, emotion, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    cv2.imshow("Emotion Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
