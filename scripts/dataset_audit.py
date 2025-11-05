# dataset_audit.py
"""
Dataset audit with auto-search for common train/data folders.
Usage:
  - python dataset_audit.py [optional_path]
  - or set env var DATA_DIR and run python dataset_audit.py
If none provided, script will search common folder names under cwd.
"""
from pathlib import Path
import os, sys, traceback
try:
    from PIL import Image
except Exception:
    print("[ERROR] Pillow not installed. Install with: pip install Pillow")
    sys.exit(1)

COMMON_CANDIDATES = [
    "train", "data", "dataset", "data/faceid", "data/face", "faceid", "images", "train_images"
]

def get_data_dir():
    # 1) CLI arg
    if len(sys.argv) > 1:
        return Path(sys.argv[1])
    # 2) env var
    env = os.environ.get("DATA_DIR")
    if env:
        return Path(env)
    # 3) auto-search under cwd
    cwd = Path.cwd()
    print(f"[DEBUG] No DATA_DIR provided; auto-searching under cwd={cwd}")
    for cand in COMMON_CANDIDATES:
        p = (cwd / cand).resolve()
        if p.exists() and p.is_dir():
            print(f"[DEBUG] Auto-found candidate: {p}")
            return p
    # 4) attempt deeper search for folder named 'train' or 'faceid'
    for p in cwd.rglob("*"):
        if p.is_dir() and p.name.lower() in {"train","faceid","data","images","dataset"}:
            print(f"[DEBUG] Auto-found deeper candidate: {p}")
            return p
    # fallback to default 'train' path
    return cwd / "train"

def is_image_file(p: Path):
    if not p.is_file():
        return False
    try:
        with Image.open(p) as im:
            im.verify()
        return True
    except Exception:
        return False

def main():
    DATA_DIR = get_data_dir()
    print(f"[DEBUG] Using DATA_DIR = {DATA_DIR}")
    DATA_DIR = Path(DATA_DIR).expanduser().resolve()
    if not DATA_DIR.exists() or not DATA_DIR.is_dir():
        print(f"[ERROR] DATA_DIR not found: {DATA_DIR}")
        print("Provide path as first arg or set env DATA_DIR, or place training folders under 'train' or 'data'.")
        sys.exit(1)

    class_dirs = sorted([p for p in DATA_DIR.iterdir() if p.is_dir()])
    if not class_dirs:
        print(f"[WARN] No subfolders in {DATA_DIR}. Expect folders named per class (Alice, Bob...).")
        sys.exit(1)

    total_files = 0
    total_images = 0
    corrupted = []
    small_images = []
    per_class_summary = []

    for cd in class_dirs:
        files = sorted([f for f in cd.iterdir() if f.is_file()])
        n_files = len(files)
        total_files += n_files
        valid_count = 0
        bad_files = []
        sample_ok = []
        for f in files:
            ok = is_image_file(f)
            if ok:
                valid_count += 1
                if len(sample_ok) < 5:
                    sample_ok.append(f.name)
                try:
                    with Image.open(f) as im:
                        w,h = im.size
                    if w < 40 or h < 40:
                        small_images.append((str(f), w, h))
                except Exception:
                    pass
            else:
                bad_files.append(f)
                corrupted.append(str(f))

        total_images += valid_count
        per_class_summary.append({
            'class': cd.name,
            'files': n_files,
            'valid_images': valid_count,
            'corrupt_examples': [bf.name for bf in bad_files[:5]],
            'sample_ok': sample_ok
        })

    print("\n=== Per-class summary ===")
    for s in per_class_summary:
        print(f"Class: {s['class']}: files={s['files']}, valid_images={s['valid_images']}")
        if s['corrupt_examples']:
            print(f"   Corrupted (examples): {s['corrupt_examples']}")
        if s['sample_ok']:
            print(f"   Sample OK files: {s['sample_ok']}")

    print("\n=== Overall summary ===")
    print(f"Total class folders: {len(per_class_summary)}")
    print(f"Total files found: {total_files}")
    print(f"Total valid images: {total_images}")
    if corrupted:
        print(f"Corrupted/unreadable images: {len(corrupted)} (first 10):")
        for c in corrupted[:10]:
            print("  ", c)
    else:
        print("No corrupted/unreadable images detected.")

    if small_images:
        print(f"\nSmall images (<40px): {len(small_images)} (first 10):")
        for si in small_images[:10]:
            print("  ", si)

    print("\nDone.")

if __name__ == "__main__":
    try:
        main()
    except Exception:
        print("[ERROR] Unhandled exception:")
        traceback.print_exc()
        sys.exit(1)
