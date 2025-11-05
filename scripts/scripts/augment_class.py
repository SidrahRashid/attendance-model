# scripts/augment_class.py
import sys, os, random
import cv2
import numpy as np
from pathlib import Path

def augment_image(img):
    # img: BGR numpy array
    h, w = img.shape[:2]
    out = img.copy()

    # random flip
    if random.random() < 0.5:
        out = cv2.flip(out, 1)

    # random rotation -10..+10 deg
    angle = random.uniform(-12, 12)
    M = cv2.getRotationMatrix2D((w/2,h/2), angle, 1.0)
    out = cv2.warpAffine(out, M, (w,h), borderMode=cv2.BORDER_REPLICATE)

    # random brightness/contrast
    if random.random() < 0.7:
        alpha = random.uniform(0.9, 1.2)  # contrast
        beta = random.uniform(-15, 15)    # brightness
        out = cv2.convertScaleAbs(out, alpha=alpha, beta=beta)

    # random gaussian blur
    if random.random() < 0.2:
        k = random.choice([1,3])
        out = cv2.GaussianBlur(out, (k,k), 0)

    # random noise
    if random.random() < 0.2:
        noise = np.random.randn(h, w, 3) * random.uniform(3,12)
        out = np.clip(out + noise, 0, 255).astype('uint8')

    # center crop / small scale jitter (optional)
    if random.random() < 0.25:
        sx = random.uniform(0.95, 1.05)
        sy = sx
        nh, nw = int(h * sy), int(w * sx)
        out = cv2.resize(out, (nw, nh))
        # center crop/pad to original
        cy = (nh - h)//2 if nh>h else 0
        cx = (nw - w)//2 if nw>w else 0
        out = out[cy:cy+h, cx:cx+w]
        out = cv2.resize(out, (w,h))

    return out

def augment_class(class_folder, target_count=200, prefix=None):
    p = Path(class_folder)
    if not p.exists():
        print("Folder not found:", p)
        return
    imgs = sorted([x for x in p.iterdir() if x.suffix.lower() in ('.jpg','.jpeg','.png')])
    if len(imgs)==0:
        print("No images found in", p)
        return
    current = len(imgs)
    print(f"Found {current} images in {p}. Target={target_count}")
    idx = current
    i = 0
    while idx < target_count:
        src = imgs[i % current]
        img = cv2.imread(str(src))
        aug = augment_image(img)
        idx += 1
        out_name = f"{prefix or p.name}_{idx:04d}.jpg"
        out_path = p / out_name
        cv2.imwrite(str(out_path), aug)
        if idx % 5 == 0:
            print(" -> created", out_name)
        i += 1
    print("Augmentation done. New count:", len(list(p.iterdir())))

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python scripts/augment_class.py <class_folder> <target_count>")
        sys.exit(1)
    class_folder = sys.argv[1]
    target = int(sys.argv[2])
    augment_class(class_folder, target)
