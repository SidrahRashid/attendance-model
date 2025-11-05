# collect_misclassified.py
import csv, os, shutil, sys
from pathlib import Path

# path to CSV produced by evaluate_face_model.py
CSV = "misclassified_20251103_134932.csv"   # change if different
OUT_DIR = Path("debug_misclassified")
if not Path(CSV).exists():
    print("CSV not found:", CSV)
    sys.exit(1)

OUT_DIR.mkdir(exist_ok=True)
with open(CSV, newline='', encoding='utf-8') as rf:
    reader = csv.DictReader(rf)
    count = 0
    for row in reader:
        src = Path(row['file'])
        expected = row['expected']
        pred = row['predicted']
        sub = OUT_DIR / f"{expected}_as_{pred}"
        sub.mkdir(parents=True, exist_ok=True)
        if src.exists():
            dst = sub / src.name
            shutil.copy2(src, dst)
            count += 1
        else:
            print("Missing file:", src)
print(f"Copied {count} files into {OUT_DIR.resolve()}")
