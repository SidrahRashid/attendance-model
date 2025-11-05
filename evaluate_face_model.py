# evaluate_face_model.py
"""
Evaluate faceid_model.h5 on a labeled folder-structured dataset.
Saves misclassified.csv and prints a confusion summary.
Usage:
  python evaluate_face_model.py "path/to/data/faceid"
"""
import sys, os, json
from pathlib import Path
import numpy as np
from tensorflow.keras.models import load_model
import cv2
from collections import defaultdict, Counter
from datetime import datetime

# -- helper preprocess (same as your running code) --
def preprocess_face_for_faceid_from_crop(crop_bgr):
    face_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    face_resized = cv2.resize(face_rgb, (160,160), interpolation=cv2.INTER_LINEAR)
    arr = face_resized.astype('float32')/255.0
    return np.expand_dims(arr, 0)

def load_labels(labels_path):
    with open(labels_path, 'r') as f:
        d = json.load(f)
    # file stores name->idx. We want idx->name and name->idx both
    name_to_idx = {k:int(v) for k,v in d.items()}
    idx_to_name = {int(v):k for k,v in d.items()}
    return name_to_idx, idx_to_name

def main():
    if len(sys.argv) > 1:
        data_dir = Path(sys.argv[1]).expanduser().resolve()
    else:
        data_dir = Path('data/faceid').resolve()

    if not data_dir.exists():
        print("[ERROR] data_dir not found:", data_dir)
        sys.exit(1)

    model_path = Path('models/faceid_model.h5').resolve()
    labels_path = Path('models/faceid_labels.json').resolve()
    if not model_path.exists() or not labels_path.exists():
        print("[ERROR] model or labels missing. Expected:", model_path, labels_path)
        sys.exit(1)

    print("Loading model:", model_path)
    model = load_model(str(model_path))
    name_to_idx, idx_to_name = load_labels(str(labels_path))
    class_names = sorted(name_to_idx.keys(), key=lambda n: name_to_idx[n])
    n_classes = len(class_names)
    name_list = [idx_to_name[i] for i in range(n_classes)]

    # prepare counters
    counts = Counter()
    correct = Counter()
    conf_mat = np.zeros((n_classes, n_classes), dtype=int)
    misclassified = []

    sample_count = 0
    for cls in sorted([p for p in data_dir.iterdir() if p.is_dir()]):
        cls_name = cls.name
        expected_idx = name_to_idx.get(cls_name)
        if expected_idx is None:
            print("[WARN] folder not in labels json:", cls_name)
            continue
        for f in sorted(cls.iterdir()):
            if not f.is_file():
                continue
            # load crop image
            img = cv2.imread(str(f))
            if img is None:
                print("[WARN] can't read image:", f)
                continue
            # if image is bigger than face crop, we'll center-crop/rescale
            try:
                X = preprocess_face_for_faceid_from_crop(img)
            except Exception as e:
                print("[WARN] preprocess failed for", f, ":", e)
                continue
            if X.shape != (1,160,160,3):
                print("[WARN] unexpected shape", X.shape, "for", f)
                continue

            preds = model.predict(X, verbose=0)[0]
            pred_idx = int(np.argmax(preds))
            pred_name = idx_to_name.get(pred_idx, 'Unknown')
            prob = float(preds[pred_idx])

            counts[cls_name] += 1
            conf_mat[expected_idx, pred_idx] += 1
            sample_count += 1

            if pred_idx == expected_idx:
                correct[cls_name] += 1
            else:
                misclassified.append({
                    'file': str(f),
                    'expected': cls_name,
                    'predicted': pred_name,
                    'pred_idx': pred_idx,
                    'prob': prob
                })

    # Summary
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_csv = Path(f"misclassified_{ts}.csv")
    import csv
    with open(out_csv, 'w', newline='', encoding='utf-8') as wf:
        writer = csv.DictWriter(wf, fieldnames=['file','expected','predicted','prob'])
        writer.writeheader()
        for m in misclassified:
            writer.writerow({'file': m['file'], 'expected': m['expected'], 'predicted': m['predicted'], 'prob': f"{m['prob']:.4f}"})

    print("\n=== Evaluation results ===")
    print(f"Dataset: {data_dir}  Samples evaluated: {sample_count}")
    print("Per-class accuracy:")
    for i, name in enumerate(name_list):
        tot = counts[name]
        ok = correct[name]
        acc = (ok / tot * 100) if tot > 0 else 0.0
        print(f"  {name:12s} : {ok:3d}/{tot:3d}  {acc:5.2f}%")

    print("\nTop confusions (expected -> predicted : count)")
    confs = []
    for i in range(n_classes):
        for j in range(n_classes):
            if i != j and conf_mat[i,j] > 0:
                confs.append((conf_mat[i,j], name_list[i], name_list[j]))
    confs.sort(reverse=True)
    for cnt, exp, pred in confs[:30]:
        print(f"  {exp} -> {pred} : {cnt}")

    print("\nSaved misclassified CSV:", out_csv)
    print("Done.")

if __name__ == "__main__":
    main()
