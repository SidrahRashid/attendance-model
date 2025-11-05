# inspect_predictions.py
import os, json, glob
import numpy as np
from tensorflow.keras.models import load_model
import cv2

MODEL_PATH = "models/faceid_model.h5"
LABELS_PATH = "models/faceid_labels.json"
DATA_DIR = "data/faceid"   # change if different
SAMPLES_PER_CLASS = 3

def load_labels(path):
    with open(path, "r") as f:
        label_map = json.load(f)
    inv = {int(v): k for k, v in label_map.items()}
    return label_map, inv

def prep_image_for_model(img_path):
    img = cv2.imread(img_path)
    if img is None:
        return None
    # assume training used RGB 160x160 normalized 0..1
    try:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    except:
        pass
    img = cv2.resize(img, (160,160), interpolation=cv2.INTER_LINEAR)
    arr = img.astype("float32") / 255.0
    return np.expand_dims(arr, 0)

def topk(preds, inv, k=3):
    idxs = np.argsort(preds)[::-1][:k]
    return [(inv.get(int(i), str(i)), float(preds[int(i)])) for i in idxs]

def main():
    print("Loading model:", MODEL_PATH)
    model = load_model(MODEL_PATH)
    print("Loading labels:", LABELS_PATH)
    label_map, inv_label_map = load_labels(LABELS_PATH)
    print("Label map (name -> index):")
    for name, idx in label_map.items():
        print("  ", name, "->", idx)
    print("Inv label map (index -> name):")
    for i in sorted(inv_label_map):
        print("  ", i, "->", inv_label_map[i])

    counts = {}
    classes = sorted([d for d in os.listdir(DATA_DIR) if os.path.isdir(os.path.join(DATA_DIR,d))])
    if not classes:
        print("No class folders found under", DATA_DIR)
        return

    for cls in classes:
        folder = os.path.join(DATA_DIR, cls)
        imgs = glob.glob(os.path.join(folder, "*.jpg")) + glob.glob(os.path.join(folder, "*.png"))
        imgs = imgs[:SAMPLES_PER_CLASS]
        if not imgs:
            print("No images for class", cls, "in", folder)
            continue
        print("\n== Samples for class:", cls, "==")
        for p in imgs:
            X = prep_image_for_model(p)
            if X is None:
                print("  cannot read", p); continue
            preds = model.predict(X, verbose=0)[0]
            t3 = topk(preds, inv_label_map, k=3)
            print("  ", os.path.basename(p), "->", t3)
            # increment count for top1
            top1 = t3[0][0]
            counts[top1] = counts.get(top1, 0) + 1

    print("\nAggregate top-1 counts across samples:")
    for name, c in sorted(counts.items(), key=lambda x: -x[1]):
        print("  ", name, c)

if __name__ == "__main__":
    main()
