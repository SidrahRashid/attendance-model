# count_images.py
import os, glob

DATA_DIR = "data/faceid"

def main():
    if not os.path.exists(DATA_DIR):
        print("DATA_DIR not found:", DATA_DIR)
        return
    classes = sorted([d for d in os.listdir(DATA_DIR) if os.path.isdir(os.path.join(DATA_DIR, d))])
    print("Class image counts:")
    total = 0
    for c in classes:
        imgs = glob.glob(os.path.join(DATA_DIR, c, "*.jpg")) + glob.glob(os.path.join(DATA_DIR, c, "*.png"))
        n = len(imgs)
        total += n
        print(f"  {c:10s} : {n}")
    print("Total images:", total)

if __name__ == "__main__":
    main()
