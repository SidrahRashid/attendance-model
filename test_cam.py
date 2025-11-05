# test_cam.py
import cv2
print("Opening camera...")
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)  # try CAP_DSHOW on Windows
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
if not cap.isOpened():
    print("FAILED to open camera. Try different index (0/1) or remove CAP_DSHOW.")
    raise SystemExit
print("Camera opened. Press q to quit.")
while True:
    ret, frame = cap.read()
    if not ret:
        print("Read failed")
        break
    cv2.imshow("raw cam", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()

