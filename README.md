# 🪷 OlaLeaf: Restoring Sri Lankan Palm-Leaf Manuscripts

> Full-stack image-processing system that makes faded, stained and cracked **ola-leaf (පුස්කොළ) manuscripts** readable again and splits them into lines, words and glyphs.
>
> **DS5107 Image Processing: Individual Project** · T. Kugashanth (22CDS0446) · Department of Data Science, Faculty of Computing, Sabaragamuwa University of Sri Lanka

![Restore page](docs/screenshots/restore.png)

---

## Why this project?

Sri Lanka holds thousands of palm-leaf manuscripts on medicine, astrology, history and Buddhism. Letters were **scratched into the leaf with a stylus and rubbed with soot and oil**. Over centuries the leaves pick up damage:

| Damage | What it does to the image |
|---|---|
| Faded ink | very low contrast strokes |
| Fibres & veins | periodic texture that hides thin strokes |
| Stains, shadows, uneven light | a single threshold fails |
| Cracks along the fibres | long dark lines that look like ink |
| Binding holes, burnt edges | false "ink" blobs |
| Camera skew, noise, JPEG | tilted lines, speckle, block artefacts |

OlaLeaf tackles each of these with an operation from the **DS5107 lectures**, plus several **beyond-syllabus** methods.

## Pipeline

![Pipeline stages](docs/figures/pipeline_stages.png)

| # | Stage | Lecture topics | Beyond the lectures |
|---|---|---|---|
| 1 | Leaf detection & deskew | Otsu threshold, opening, hole filling, connectivity | HSV-saturation feature, minimum-area rectangle, projection-profile skew |
| 2 | Grey conversion | Pixels, colour models | |
| 3 | Illumination & stain removal | Image arithmetic, morphological closing | Flat-field (Retinex-style) correction `N = I / B × 255` |
| 4 | Fibre removal | 2-D DFT, log spectrum, notch & band-reject filters | **Automatic** vein-frequency detection from the 1-D row-profile spectrum |
| 5 | Denoising | Mean / median / Gaussian smoothing | Non-local means, bilateral filter |
| 6 | Contrast | Power law, histogram equalisation | CLAHE (in LAB for the colour view) |
| 7 | Crack & hole repair | Opening with a line structuring element, restoration | Elongation filter, Telea / Navier-Stokes inpainting |
| 8 | Binarisation | Global (Otsu, iterative) thresholding | Local Niblack, **Sauvola**, Wolf, adaptive mean (from scratch with integral images) |
| 9 | Clean-up | Connected-component filtering | |
| 10 | Layout analysis | Connected components, segmentation | Projection profiles + autocorrelation line-pitch estimation, word gaps |
| 11 | Outputs | | Enhanced colour view, clean "reading view" facsimile |

## Synthetic leaves with ground truth

A real manuscript has no "correct answer" image, so accuracy can't be measured on it. `olaleaf/synth.py` therefore **generates realistic damaged leaves with a pixel-exact text mask**. It renders Sinhala text (starting with the traditional *namo tassa* homage) and adds fibres, veins, faded ink, stains, cracks, binding holes, burnt edges, uneven light, skew, blur, noise and JPEG compression at three damage levels. The same pipeline also runs unchanged on **real photos you upload**.

## Results (24 synthetic leaves, DIBCO metrics)

![Benchmark](docs/figures/benchmark_methods.png)

| Method | Light F raw → OlaLeaf | Medium F raw → OlaLeaf | Heavy F raw → OlaLeaf |
|---|---|---|---|
| Otsu | 63.7 → **87.3** | 34.3 → **74.8** | 25.9 → **68.6** |
| Sauvola | 88.0 → 85.4 | 78.0 → **78.4** | 62.9 → **73.2** |
| Wolf | 86.1 → 85.2 | 73.4 → **75.2** | 38.2 → **40.2** |

| Check | Result |
|---|---|
| Skew estimation error | **0.12°** |
| Crack detection IoU | **0.76** |
| Vein detection rate / period error | **92 %** / 0.55 px |
| Text-line count accuracy | **100 %** |
| Runtime per leaf (CPU) | **≈0.5 s** |

**Main findings**
1. Pre-processing turns Otsu from unusable (34 %) to good (75 %) on medium damage, because illumination correction removes the stains and shadows that break a single global threshold.
2. **Sauvola + OlaLeaf** is the best overall, and the gain grows with damage (heavy: 63 % → 73 %). On lightly damaged leaves the raw image is already easy and pre-processing makes little difference.
3. The ablation study shows **illumination correction** and **crack inpainting** matter most.
4. **CLAHE looks nicer but lowers F-measure by ≈7 points**, because it also amplifies fibre texture. It is used only for the colour view.

![Ablation](docs/figures/ablation.png)

## Tech stack

```
┌────────────── React 18 + Vite ──────────────┐        ┌──────────── FastAPI ─────────────┐
│ Restore · Compare · Benchmark · How it works│ ─────► │ /api/process  /api/compare       │
│ before/after slider, stage explorer,        │  JSON  │ /api/generate /api/samples       │
│ histogram, projection profile (SVG charts)  │ ◄───── │ /api/benchmark /api/params       │
└─────────────────────────────────────────────┘        └──────────┬───────────────────────┘
                                                                  │
                                              olaleaf package: NumPy · OpenCV · SciPy · Pillow
```

## Run it

**Option 1: Docker (one command)**
```bash
docker compose up --build
# open http://localhost:8000
```

**Option 2: local development**
```bash
# backend
cd backend
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
uvicorn app.main:app --reload                          # http://localhost:8000/docs

# frontend (new terminal)
cd frontend
npm install
npm run dev                                            # http://localhost:5173
```
> Sinhala text rendering for the synthetic generator needs a Sinhala-capable font. FreeSerif and Noto Sans Sinhala are found automatically. On Windows, set `OLA_FONT=C:\Windows\Fonts\Nirmala.ttf`.

**Scripts**
```bash
python scripts/make_samples.py            # regenerate data/samples
python scripts/benchmark.py --n 8         # benchmark → backend/app/static_data/benchmark.json + docs/figures
python scripts/build_notebook.py --execute
cd backend && pytest -q                   # 24 tests
```

## Repository layout

```
backend/
  olaleaf/            image-processing library
    synth.py          synthetic damaged leaves + ground truth
    geometry.py       leaf detection, deskew, crop
    enhance.py        illumination, denoise, gamma, CLAHE, equalisation
    fourier.py        spectrum, low/high-pass, automatic notch filtering
    damage.py         crack & hole detection, inpainting
    binarize.py       Otsu, iterative, Niblack, Sauvola, Wolf, adaptive
    layout.py         clean-up, line/word/glyph segmentation
    metrics.py        F-measure, PSNR, DRD, NRM, IoU
    pipeline.py       configurable end-to-end pipeline
  app/main.py         FastAPI REST API (+ serves the built front-end)
  tests/              pytest suite
frontend/             React + Vite single-page app
notebooks/            OlaLeaf_Restoration.ipynb (executed, step-by-step explanation)
scripts/              samples, benchmark, notebook, README figure
data/samples/         6 sample leaves with ground-truth masks
docs/                 figures and screenshots
```

## API

| Method | Endpoint | Body | Returns |
|---|---|---|---|
| GET | `/api/health` | | status |
| GET | `/api/samples` | | list of sample leaves |
| POST | `/api/generate` | `severity`, `seed?` | new synthetic leaf |
| POST | `/api/process` | `file` **or** `sample_id`, `params` (JSON) | all stage images, metrics, layout, timings |
| POST | `/api/compare` | same as above | 6 binarisation methods × (raw, enhanced) |
| GET | `/api/benchmark` | | benchmark results |

Interactive docs: `http://localhost:8000/docs`.

## Limitations & future work
- Synthetic leaves can't capture every real artefact (insect holes, curling, ink bleed-through). Next step: a small annotated set of real Sinhala ola leaves.
- OCR of the segmented Sinhala glyphs (e.g. Tesseract `sin` model, or a CNN trained on the synthetic glyphs).
- A lightweight U-Net trained on the synthetic leaves, compared with the classical pipeline.

## References
- R. C. Gonzalez & R. E. Woods, *Digital Image Processing*, Pearson.
- W. Burger & M. J. Burge, *Principles of Digital Image Processing*, 2013.
- N. Otsu, "A threshold selection method from gray-level histograms," *IEEE Trans. SMC*, 1979.
- W. Niblack, *An Introduction to Digital Image Processing*, 1986.
- J. Sauvola & M. Pietikäinen, "Adaptive document image binarization," *Pattern Recognition*, 2000.
- C. Wolf, J.-M. Jolion & F. Chassaing, "Text localization, enhancement and binarization in multimedia documents," ICPR 2002.
- A. Telea, "An image inpainting technique based on the fast marching method," *J. Graphics Tools*, 2004.
- H. Lu, A. C. Kot & Y. Q. Shi, "Distance-reciprocal distortion measure for binary document images," *IEEE SPL*, 2004.
- I. Pratikakis et al., DIBCO document image binarization contests (evaluation protocol).
- K. Zuiderveld, "Contrast Limited Adaptive Histogram Equalization," *Graphics Gems IV*, 1994.

## License
MIT. See [LICENSE](LICENSE).
