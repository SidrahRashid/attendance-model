# single_check.py
import sys, json, cv2, numpy as np
from tensorflow.keras.models import load_model

MODEL="models/faceid_model.h5"
LABELS="models/faceid_labels.json"

img = sys.argv[1] if len(sys.argv)>1 else None
if not img:
    print("Usage: python single_check.py path/to/image.jpg"); raise SystemExit

m = load_model(MODEL)
with open(LABELS,'r') as f:
    label_map = json.load(f)
inv = {int(v): k for k,v in label_map.items()}

a = cv2.imread(img)
a = cv2.cvtColor(a, cv2.COLOR_BGR2RGB)
a = cv2.resize(a, (160,160))
X = a.astype('float32')/255.0
X = X[np.newaxis,...]
preds = m.predict(X, verbose=0)[0]
# print top 5
idxs = preds.argsort()[::-1][:5]
for i in idxs:
    print(inv.get(int(i),str(i)), preds[int(i)])
