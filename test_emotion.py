# test_emotion.py - fast CPU test using Haar cascade
import cv2
import time
from emotion_recognition import detect_emotion

def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open webcam. Close other apps using camera.")
        return

    face_detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    print("Press 'q' to quit. Starting camera...")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Frame read failed, exiting.")
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60,60))

            for (x, y, w, h) in faces:
                face_img = frame[y:y+h, x:x+w]
                if face_img.size == 0:
                    continue
                # predict emotion
                try:
                    emotion = detect_emotion(face_img)
                except Exception as e:
                    emotion = "err"
                    print("Emotion predict error:", e)
                cv2.putText(frame, str(emotion), (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
                cv2.rectangle(frame, (x, y), (x+w, y+h), (255,255,255), 2)

            cv2.imshow("Emotion Test (Haar)", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            time.sleep(0.01)
    except KeyboardInterrupt:
        print("Interrupted by user")
    finally:
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
