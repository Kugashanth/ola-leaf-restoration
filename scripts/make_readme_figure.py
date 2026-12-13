"""docs/figures/pipeline_stages.png - key stages on one heavily damaged sample leaf."""
import os, sys
import cv2, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "backend"))
from olaleaf import pipeline  # noqa: E402

img = cv2.cvtColor(cv2.imread(os.path.join(ROOT, "data/samples/leaf-heavy-31.png")), cv2.COLOR_BGR2RGB)
gt = cv2.imread(os.path.join(ROOT, "data/samples/leaf-heavy-31_gt.png"), 0) < 128
r = pipeline.run(img, {}, gt)
st = {s.key: s for s in r.stages}
keys = ["original", "deskew", "normalized", "defibre", "damage", "binary", "layout", "reading"]
fig, axs = plt.subplots(len(keys), 1, figsize=(12, 1.75 * len(keys)))
for i, (ax, k) in enumerate(zip(axs, keys)):
    im = st[k].image
    ax.imshow(im, cmap="gray" if im.ndim == 2 else None); ax.axis("off")
    ax.set_title(f"{i + 1}. {st[k].title}  —  {st[k].lecture}", fontsize=9, loc="left")
fig.suptitle(f"OlaLeaf pipeline on a heavily damaged leaf  (F-measure {r.metrics['F-measure']}%)", fontsize=11)
plt.tight_layout(); fig.savefig(os.path.join(ROOT, "docs/figures/pipeline_stages.png"), dpi=110)
print(r.metrics["F-measure"])
