"""Build notebooks/OlaLeaf_Restoration.ipynb (run with --execute to also run it)."""
import os
import sys

import nbformat as nbf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md("""
# OlaLeaf — Restoration of Sri Lankan Palm-Leaf (Ola) Manuscripts
**DS5107 Image Processing · Individual Project** — T. Kugashanth (22CDS0446), Department of Data Science, SUSL

Sri Lanka has thousands of *puskola* (palm-leaf) manuscripts. Over centuries they **fade, stain, crack and curl**.
This notebook builds a complete image-processing pipeline that makes the text readable again and segments it into
lines, words and glyphs.

| # | Stage | Lecture topic | Beyond the lectures |
|---|---|---|---|
| 1 | Leaf detection & deskew | Thresholding, morphology, connectivity | min-area rectangle, projection skew |
| 2 | Illumination & stain removal | Image arithmetic, closing | flat-field (Retinex-style) correction |
| 3 | Fibre removal | Fourier transform, notch filters | **automatic** vein-frequency detection |
| 4 | Denoise & contrast | Smoothing, power law, histogram equalisation | NL-means, CLAHE |
| 5 | Crack & hole repair | Opening, hole filling, restoration | inpainting (Telea) |
| 6 | Binarisation | Otsu / global threshold | Niblack, Sauvola, Wolf |
| 7 | Layout analysis | Connected components | projection profiles + autocorrelation |
""")
code("""
import sys, os, json, numpy as np, cv2, matplotlib.pyplot as plt
sys.path.insert(0, os.path.abspath('../backend'))
from olaleaf import synth, geometry, enhance, fourier, damage, binarize as B, layout, metrics, pipeline
plt.rcParams.update({'figure.dpi': 85, 'axes.titlesize': 10})
def show(images, titles, cols=1, size=(14, 2.6)):
    rows = int(np.ceil(len(images) / cols))
    fig, axs = plt.subplots(rows, cols, figsize=(size[0], size[1] * rows))
    for ax, im, t in zip(np.ravel(axs), images, titles):
        ax.imshow(im, cmap='gray' if im.ndim == 2 else None); ax.set_title(t); ax.axis('off')
    for ax in np.ravel(axs)[len(images):]: ax.axis('off')
    plt.tight_layout(); plt.show()
""")

md("""
## 1 · Data: synthetic leaves with ground truth
Real manuscripts have no "correct" answer image, so accuracy cannot be measured on them. We therefore **generate** realistic
damaged leaves where the true text mask is known (*ground truth*). The generator renders Sinhala text and adds every kind of
damage seen on real leaves: fibre streaks, periodic veins, faded ink, stains, cracks, binding holes, uneven light, camera noise,
blur, skew and JPEG compression.
""")
code("""
leaves = {s: synth.generate(21, s) for s in ['light', 'medium', 'heavy']}
show([L.image for L in leaves.values()] + [~leaves['medium'].gt], ['light', 'medium', 'heavy', 'ground truth (medium)'])
L = leaves['medium']
{k: v for k, v in L.meta.items() if not isinstance(v, np.ndarray)}
""")

md("""
## 2 · Leaf detection and deskew  *(L3, L5, L8)*
* **Feature:** the leaf is yellow-brown (high HSV **saturation**); the background is grey.
* **Otsu threshold** on saturation separates them; an **opening** removes specks.
* The largest **8-connected component** is the leaf. **Hole filling** closes gaps, except small round **binding holes**.
* The **minimum-area rectangle** around the leaf gives the skew angle; we rotate and crop.
""")
code("""
crop, leaf, geom, overlay = geometry.straighten(L.image)
print(f'estimated skew {geom.angle:+.2f}°   true skew {-L.meta["skew_deg"]:+.2f}°')
show([overlay, crop, leaf.astype(np.uint8) * 255], ['detected leaf', 'deskewed & cropped', 'leaf mask'])
""")

md("""
## 3 · Illumination and stain correction  *(L5 arithmetic, L8 closing)*
Ink is **dark and thin**; light, shadows and stains change **slowly**. A **closing** with a disc larger than the stroke width
removes the ink and leaves only the background **B**. Dividing, **N = I / B × 255**, flattens the leaf (*flat-field correction*).
""")
code("""
gray = enhance.fill_outside(enhance.to_gray(crop), leaf)
norm, bg = enhance.normalize_illumination(gray, 21); norm[~leaf] = 255
show([gray, bg, norm], ['grey  I', 'background  B = closing(I)', 'normalised  N = I / B'])
gt = geom.apply(L.gt)
for name, im in [('grey', gray), ('normalised', norm)]:
    print(f'{name:11s} ink/leaf separability = {enhance.text_contrast(im, gt, leaf):.2f}')
""")

md("""
## 4 · Fourier analysis of the leaf veins  *(L7–L8)*
Palm leaves have parallel veins. After deskewing they repeat every few pixels **vertically**, so the average of each row
oscillates. The 1-D DFT of this row profile shows a sharp peak at the vein frequency. In the 2-D spectrum
**log(1 + |F(u,v)|)** this appears as two bright dots on the vertical axis. **Gaussian notch-reject filters** remove them:

$H(u,v)=\\prod_k \\left[1-e^{-D_k^2(u,v)/2D_0^2}\\right]\\left[1-e^{-D_{-k}^2(u,v)/2D_0^2}\\right]$
""")
code("""
v = fourier.vein_frequency(norm)
print(f'detected vein period {v[1]:.2f}px (true {L.meta["fibre_period_px"]} px), peak strength {v[2]:.1f}x median')
defib, H, peaks = fourier.remove_fibres(norm, 'band')
prof = np.median(norm.astype(float), axis=1)
fig, ax = plt.subplots(1, 3, figsize=(14, 3))
ax[0].plot(prof); ax[0].set_title('row-median profile'); ax[0].set_xlabel('row')
mag = np.abs(np.fft.rfft((prof - np.convolve(prof, np.ones(19)/19, 'same')) * np.hanning(len(prof))))
ax[1].plot(np.fft.rfftfreq(len(prof))[1:], mag[1:]); ax[1].axvline(1/v[1], c='r', ls='--'); ax[1].set_title('1-D spectrum (red = vein frequency)')
ax[2].imshow(H[H.shape[0]//2-60:H.shape[0]//2+60, H.shape[1]//2-60:H.shape[1]//2+60], cmap='gray'); ax[2].set_title('notch filter H(u,v) (centre)')
plt.tight_layout(); plt.show()
show([fourier.spectrum(norm), fourier.spectrum(defib)], ['spectrum before', 'spectrum after'], cols=2, size=(14, 2.5))
show([norm[:, 400:900], defib[:, 400:900]], ['before (zoom)', 'fibres removed (zoom)'], cols=2, size=(14, 3))
""")

md("""
### Lecture refresher: ideal vs Butterworth vs Gaussian low-pass
The ideal filter causes **ringing** (sharp cut-off → sinc ripples); Butterworth and Gaussian do not.
""")
code("""
fig, ax = plt.subplots(1, 4, figsize=(14, 2.6))
ax[0].imshow(norm[:, 300:800], cmap='gray'); ax[0].set_title('input')
for a, kind in zip(ax[1:], ['ideal', 'butterworth', 'gaussian']):
    a.imshow(fourier.apply_filter(norm, fourier.lowpass(norm.shape, 25, kind))[:, 300:800], cmap='gray'); a.set_title(f'{kind} LPF, D0=25')
for a in ax: a.axis('off')
plt.tight_layout(); plt.show()
""")

md("""
## 5 · Denoising and contrast  *(L5, L6, L7)*
* **Non-local means** averages patches that *look alike*, so noise falls but stroke edges stay sharp.
* **Power law** $s = r^{\\gamma}$ with γ = 1.3 darkens faded ink.
* **Histogram equalisation** $s_k = 255\\sum_{j\\le k} n_j/n$ and **CLAHE** (equalise small tiles, clip the histogram) are compared.
""")
code("""
den = enhance.denoise(defib, 'nlmeans', 7)
gam = enhance.gamma(den, 1.3)
he = enhance.equalize(den); cl = enhance.clahe(den, 2.0)
show([den[:, 300:900], gam[:, 300:900], he[:, 300:900], cl[:, 300:900]], ['NL-means', 'gamma 1.3', 'global equalisation', 'CLAHE clip 2'], cols=2, size=(14, 2.4))
fig, ax = plt.subplots(1, 2, figsize=(14, 2.6))
for im, lab in [(gray, 'original'), (gam, 'gamma'), (he, 'equalised')]:
    ax[0].plot(np.bincount(im[leaf], minlength=256), label=lab)
    ax[1].plot(np.cumsum(np.bincount(im[leaf], minlength=256)) / leaf.sum(), label=lab)
ax[0].set_title('histogram'); ax[1].set_title('cumulative distribution (CDF)'); ax[0].legend(); plt.show()
for n, im in [('gamma', gam), ('equalised', he), ('CLAHE', cl)]:
    print(f'{n:10s} separability {enhance.text_contrast(im, gt, leaf):.2f}')
""")

md("""
## 6 · Crack and hole detection, inpainting  *(L8, L9)*
* **Binding holes** = regions enclosed by the leaf but not part of it (**hole filling**).
* **Cracks** = long, thin, dark lines along the fibres. An **opening with a 1×41 horizontal line** keeps only long straight
  dark runs; short curved Sinhala strokes disappear. Components that are > 100 px long and 8× wider than tall are cracks.
* Crack pixels are filled by **Telea inpainting** (fast-marching from the crack border inward).
""")
code("""
holes = damage.detect_holes(leaf)
cracks = damage.detect_cracks(norm, leaf)
true = geom.apply(L.meta['crack_mask'])
print('crack IoU vs ground truth:', round(metrics.iou(cracks, cv2.dilate(true.astype(np.uint8), np.ones((5,5))) > 0), 3))
inp = damage.inpaint(gam, cracks)
vis = cv2.cvtColor(gam, cv2.COLOR_GRAY2RGB); vis[cracks] = (230, 50, 50); vis[holes] = (40, 120, 230)
show([vis, inp], ['red = cracks, blue = binding holes', 'after inpainting'])
""")

md("""
## 7 · Binarisation  *(L6, L10 + beyond)*
| Method | Threshold | Idea |
|---|---|---|
| Otsu | one *T* maximising $\\sigma_B^2 = \\omega_0\\omega_1(\\mu_0-\\mu_1)^2$ | global |
| Iterative | $T = (\\mu_1+\\mu_2)/2$ repeated | global |
| Niblack | $T = m + k s$ | local |
| Sauvola | $T = m\\,[1 + k(s/R - 1)]$ | local, robust on bright background |
| Wolf | $T = (1-k)m + kM + k\\frac{s}{S_{max}}(m-M)$ | local, normalised contrast |

*m*, *s* = local mean and standard deviation in a window (computed with box filters / integral images).
""")
code("""
inner = cv2.erode(leaf.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
res, ims, tit = {}, [], []
for m in B.METHODS:
    b_raw = layout.clean_binary(B.binarize(gray, m, 31, None, inner))
    b = layout.clean_binary(B.binarize(inp, m, 31, None, inner))
    res[m] = (metrics.f_measure(b_raw, gt)[0], metrics.f_measure(b, gt)[0])
    ims.append(~b[:, 250:950]); tit.append(f'{m}: F = {res[m][1]:.1f}%')
show(ims, tit, cols=2, size=(14, 2.0))
print('F-measure  raw grey -> OlaLeaf');
for m, (a, b) in res.items(): print(f'  {m:10s} {a:5.1f}  ->  {b:5.1f}')
""")

md("""
### Exam-style worked example: Otsu on a tiny histogram
""")
code("""
tiny = np.array([[52, 55, 61, 200], [58, 60, 198, 205], [57, 190, 210, 201], [185, 195, 207, 199]], np.uint8)
t = B.otsu_threshold(tiny)
print(tiny); print('Otsu threshold =', t, '   OpenCV =', int(cv2.threshold(tiny, 0, 255, cv2.THRESH_OTSU)[0]))
print((tiny > t).astype(int))
""")

md("""
## 8 · Layout analysis — lines, words, glyphs  *(L3, L10)*
* **Horizontal projection profile** = ink pixels per row; peaks = text lines.
* The **line pitch** is estimated from the profile's **autocorrelation**; peaks closer than 0.6 × pitch are merged.
* Words = gaps in the **vertical projection** of each line. Glyphs = **8-connected components**.
""")

code("""
r = pipeline.run(L.image, {}, L.gt)
lay = r.layout
print(f"lines {lay['n_lines']} (true {L.meta['lines']}), words {lay['n_words']}, glyphs {lay['n_glyphs']}")
fig, ax = plt.subplots(1, 2, figsize=(14, 3), gridspec_kw={'width_ratios': [1, 5]})
ax[0].plot(lay['profile'], np.arange(len(lay['profile']))); ax[0].invert_yaxis(); ax[0].set_title('projection profile')
ax[1].imshow(layout.draw_layout(np.where(r.binary, 0, 255).astype(np.uint8), lay)); ax[1].axis('off'); ax[1].set_title('lines (colour), words (dark), glyphs (thin)')
plt.tight_layout(); plt.show()
""")

md("## 9 · Final outputs")
code("""
st = {s.key: s.image for s in r.stages}
show([st['deskew'], st['colour'], st['reading']], ['input (deskewed)', 'enhanced colour view', 'restored reading view'])
{k: v for k, v in r.metrics.items()}
""")

md("""
## 10 · Benchmark (from `scripts/benchmark.py`)
Each damage level has several generated leaves. Metrics follow the DIBCO competitions: **F-measure** (higher better),
**PSNR** (higher better), **DRD** (lower better).
""")
code("""
bench = json.load(open('../backend/app/static_data/benchmark.json'))
import pandas as pd
rows = []
for m, d in bench['methods'].items():
    for s in bench['severities']:
        rows.append({'method': m, 'damage': s, 'F raw': d[s]['raw']['F-measure'], 'F OlaLeaf': d[s]['pipeline']['F-measure'],
                     'gain': round(d[s]['pipeline']['F-measure'] - d[s]['raw']['F-measure'], 1), 'DRD OlaLeaf': d[s]['pipeline']['DRD']})
df = pd.DataFrame(rows); display(df.pivot(index='method', columns='damage', values=['F raw', 'F OlaLeaf']).round(1))
display(pd.DataFrame(bench['ablation']).T.round(1)); bench['checks']
""")
code("""
from IPython.display import Image, display
for f in ['benchmark_methods.png', 'ablation.png', 'stage_contrast.png']:
    display(Image(filename=f'../docs/figures/{f}', width=900))
""")

md("""
## 11 · Findings
1. **Pre-processing matters most for global thresholds.** Otsu jumps from ≈34 % to ≈75 % F-measure on medium damage
   because illumination correction removes the stains and shadows that break a single threshold.
2. **Sauvola + OlaLeaf** is the best combination overall, and the gain grows with damage (heavy: ≈63 % → ≈73 %).
3. **Illumination correction** and **crack inpainting** are the most valuable stages (largest drops in the ablation study).
4. **CLAHE looks better to the eye but hurts local binarisation**: it raises the global ink/leaf separability, yet lowers the
   F-measure by ≈7 points because it also amplifies the fine fibre texture inside each Sauvola window. It is therefore used
   only for the colour view.
5. Fourier vein removal raises ink/leaf separability at every damage level, but its effect on F-measure is small
   because local thresholds already ignore much of the fine texture.

**Limitations & future work:** synthetic data cannot capture every real artefact (insect holes, curled leaves, ink bleed);
future work: a real annotated Sinhala ola-leaf set, OCR of the segmented glyphs, and a small U-Net trained on the synthetic leaves.
""")

nb["cells"] = C
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = os.path.join(ROOT, "notebooks", "OlaLeaf_Restoration.ipynb")
nbf.write(nb, out)
print("wrote", out)
if "--execute" in sys.argv:
    from nbconvert.preprocessors import ExecutePreprocessor
    ep = ExecutePreprocessor(timeout=600, kernel_name="python3")
    ep.preprocess(nb, {"metadata": {"path": os.path.join(ROOT, "notebooks")}})
    nbf.write(nb, out)
    print("executed")
