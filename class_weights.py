import json
import random
import numpy as np
from PIL import Image
from dataset import make_splits

train_patches, _, _ = make_splits("landcover_ai", "landcover_ai/output")
random.Random(0).shuffle(train_patches)
sample = train_patches[:2000]         

counts = np.zeros(5, dtype=np.int64)
for name in sample:
    mask = np.array(Image.open(f"landcover_ai/output/{name}_m.png").convert("L"))
    counts += np.bincount(mask.flatten(), minlength=5)   # pixels per class in this mask

freq = counts / counts.sum()           # fraction of all pixels that are each class
weights = 1 / np.sqrt(freq)            # rarer class = bigger weight but gently
weights = weights / weights.mean()     # rescale so the average weight is 1

print("pixel fractions:", freq.round(4))
print("weights:", weights.round(3))
with open("outputs/class_weights.json", "w") as f:
    json.dump({"freq": freq.tolist(), "weights": weights.tolist()}, f)