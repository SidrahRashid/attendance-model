# scripts/check_data.py
import os

base = 'data/faceid'
if not os.path.exists(base):
    print('MISSING:', base)
else:
    found = False
    for d in sorted(os.listdir(base)):
        p = os.path.join(base, d)
        if os.path.isdir(p):
            files = [f for f in os.listdir(p) if f.lower().endswith(('.jpg','.png','.jpeg'))]
            print(f"{d}: {len(files)} images -> {p}")
            found = True
    if not found:
        print("No student subfolders found under", base)
