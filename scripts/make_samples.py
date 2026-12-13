"""Create the bundled sample leaves in data/samples (image + ground-truth mask + index.json)."""
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "backend"))
from olaleaf.synth import generate  # noqa: E402

OUT = os.path.join(ROOT, "data", "samples")
SPECS = [(11, "light"), (12, "light"), (21, "medium"), (22, "medium"), (31, "heavy"), (32, "heavy")]

os.makedirs(OUT, exist_ok=True)
index = []
for seed, sev in SPECS:
    L = generate(seed, sev)
    sid = f"leaf-{sev}-{seed}"
    cv2.imwrite(os.path.join(OUT, f"{sid}.png"), cv2.cvtColor(L.image, cv2.COLOR_RGB2BGR))
    cv2.imwrite(os.path.join(OUT, f"{sid}_gt.png"), np.where(L.gt, 0, 255).astype(np.uint8))
    meta = {k: v for k, v in L.meta.items() if not isinstance(v, np.ndarray)}
    index.append({"id": sid, "title": f"{sev.title()} damage · #{seed}", "severity": sev,
                  "image": f"{sid}.png", "gt": f"{sid}_gt.png", "meta": meta})
    print(sid)
with open(os.path.join(OUT, "index.json"), "w", encoding="utf-8") as f:
    json.dump(index, f, indent=2)
