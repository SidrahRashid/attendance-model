# scripts/capture_face_images.py
import cv2
import os
import argparse
import time
from utils import detect_faces, crop_face, ensure_dir

def auto_capture(name, out_dir, target_count=200, delay=0.4):
    ensure_dir(out_dir)
    cap = cv2.VideoCapture(0)
    print(f"Starting capture for '{name}'. Press 'q' to quit early.")
    count = len([f for f in os.listdir(out_dir) if f.endswith('.jpg')])
    last_saved = 0.0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            faces = detect_faces(frame)
            # show rectangle for each face
            for d in faces:
                x,y,w,h = d['box']
                cv2.rectangle(frame,(max(0,x),max(0,y)),(x+w,y+h),(0,255,0),2)

            cv2.putText(frame, f"Saved: {count}/{target_count}", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0),2)
            cv2.imshow("Capture - Press 'q' to quit", frame)
            key = cv2.waitKey(1) & 0xFF
            # Automatic timed save when a face is present
            if faces and (time.time() - last_saved) > delay:
                # choose largest face
                faces_sorted = sorted(faces, key=lambda r: r['box'][2]*r['box'][3], reverse=True)
                face = faces_sorted[0]
                crop = crop_face(frame, face['box'], margin=10, target_size=(160,160))
                if crop is not None:
                    out_path = os.path.join(out_dir, f"{name}_{count:04d}.jpg")
                    # crop is normalized float array; convert to uint8 BGR for saving
                    save_img = (crop * 255).astype('uint8')
                    # convert RGB->BGR for cv2.imwrite
                    save_img = cv2.cvtColor(save_img, cv2.COLOR_RGB2BGR)
                    cv2.imwrite(out_path, save_img)
                    count += 1
                    last_saved = time.time()
                    print("Saved", out_path)
            if key == ord('q'):
                break
            if count >= target_count:
                print("Target reached.")
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("Finished. Total saved:", count)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', required=True, help='Student name (no spaces preferred)')
    parser.add_argument('--count', type=int, default=200, help='How many images to capture')
    parser.add_argument('--out', default='../data/faceid', help='Base output folder (relative to scripts/)')
    parser.add_argument('--delay', type=float, default=0.4, help='Seconds between saves when face present')
    args = parser.parse_args()

    student_dir = os.path.join(args.out, args.name)
    auto_capture(args.name, student_dir, target_count=args.count, delay=args.delay)
