"""The full OlaLeaf restoration pipeline.

  photo ─► 1 Leaf detection & deskew ─► 2 Grey channel ─► 3 FFT fibre removal
        ─► 4 Illumination / stain correction ─► 5 Denoise ─► 6 Contrast (CLAHE / gamma)
        ─► 7 Crack & hole inpainting ─► 8 Binarisation ─► 9 Morphological clean-up
        ─► 10 Line / word / glyph segmentation ─► 11 Restored reading view
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

import cv2
import numpy as np

from . import binarize as B
from . import damage, enhance, fourier, geometry, layout, metrics


@dataclass
class Params:
    max_side: int = 1800          # resize very large photos for speed
    channel: str = "gray"         # gray | L | red | green | blue | min
    fibre_mode: str = "band"      # none | auto | band
    illumination: bool = True     # flat-field correction on/off
    bg_size: int = 21             # background-estimation disc (must be > stroke width)
    denoise: str = "nlmeans"      # none | gaussian | median | bilateral | nlmeans
    denoise_strength: int = 7
    clahe_clip: float = 0.0       # 0 = off (CLAHE also boosts fibre noise)
    gamma: float = 1.3
    inpaint: str = "telea"        # none | telea | ns
    detect_cracks: bool = True
    method: str = "sauvola"       # otsu | iterative | niblack | sauvola | wolf | adaptive
    window: int = 31
    k: float | None = 0.2
    min_area: int = 12

    @classmethod
    def from_dict(cls, d: dict | None):
        d = d or {}
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**known)


@dataclass
class Stage:
    key: str
    title: str
    lecture: str
    description: str
    image: np.ndarray
    extra: dict = field(default_factory=dict)


@dataclass
class Result:
    stages: list
    binary: np.ndarray
    enhanced: np.ndarray
    leaf: np.ndarray
    geometry: geometry.Geometry
    layout: dict
    timings: dict
    info: dict
    metrics: dict = field(default_factory=dict)


def _resize(rgb, max_side):
    h, w = rgb.shape[:2]
    s = max_side / max(h, w)
    if s < 1:
        rgb = cv2.resize(rgb, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return rgb, min(s, 1.0)


def reading_view(binary: np.ndarray, leaf: np.ndarray, colour=(222, 196, 140), ink=(48, 30, 20)):
    """Digitally restored leaf: clean palm colour with crisp ink, ready to read or print."""
    h, w = binary.shape
    a = cv2.GaussianBlur(binary.astype(np.float32), (0, 0), 0.6)[..., None]
    paper = np.empty((h, w, 3), np.float32); paper[:] = colour
    out = paper * (1 - a) + np.array(ink, np.float32) * a
    out[~leaf] = (30, 30, 34)
    return out.astype(np.uint8)


def run(rgb: np.ndarray, params: Params | dict | None = None, gt: np.ndarray | None = None) -> Result:
    P = params if isinstance(params, Params) else Params.from_dict(params)
    T, stages = {}, []
    tic = time.perf_counter()

    def lap(name):
        nonlocal tic
        now = time.perf_counter(); T[name] = round((now - tic) * 1000, 1); tic = now

    if rgb.ndim == 2:
        rgb = cv2.cvtColor(rgb, cv2.COLOR_GRAY2RGB)
    rgb, scale = _resize(rgb, P.max_side)
    if gt is not None and scale < 1:
        gt = cv2.resize(gt.astype(np.uint8), (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    stages.append(Stage("original", "Original photo", "L1-L2 Image acquisition",
                        "The input photograph of the ola leaf.", rgb))

    # 1 geometry
    crop, leaf, geom, overlay = geometry.straighten(rgb)
    gt_c = geom.apply(gt, nearest=True) if gt is not None else None
    lap("geometry")
    stages.append(Stage("detect", "Leaf detection", "L5 Thresholding · L8 Morphology · L3 Connectivity",
                        f"Otsu threshold + closing finds the leaf; the minimum-area rectangle gives the skew "
                        f"({geom.angle:+.2f}°).", overlay))
    stages.append(Stage("deskew", "Deskewed & cropped", "Geometric transform (beyond lecture)",
                        "The leaf is rotated to horizontal and cropped, so text lines become rows.", crop))

    # 2 grey
    gray = enhance.to_gray(crop, P.channel)
    gray_f = enhance.fill_outside(gray, leaf)
    lap("gray")
    stages.append(Stage("gray", "Grey-level image", "L2 Pixels · L5 Point processing",
                        f"Single channel ('{P.channel}') used for analysis; background filled with the leaf median.",
                        gray_f))

    # 3 illumination / stain correction
    if P.illumination:
        norm, bg = enhance.normalize_illumination(gray_f, P.bg_size)
    else:
        norm, bg = gray_f.copy(), enhance.estimate_background(gray_f, P.bg_size)
    norm[~leaf] = 255
    lap("illumination")
    stages.append(Stage("background", "Estimated background", "L8 Morphological closing",
                        "Closing with a disc bigger than the strokes removes ink; what is left is light, "
                        "shadow and stains.", bg))
    stages.append(Stage("normalized", "Illumination & stains removed", "L5 Image arithmetic (division)",
                        "Flat-field correction N = I / B × 255 makes the leaf uniformly bright.", norm))

    # 4 Fourier fibre removal
    spec_before = fourier.spectrum(norm)
    defib, H, peaks = fourier.remove_fibres(norm, P.fibre_mode)
    defib[~leaf] = 255
    spec_after = fourier.spectrum(defib)
    lap("fourier")
    stages.append(Stage("spectrum", "Fourier spectrum (before | after)", "L7-8 Frequency domain · L5 log transform",
                        f"log(1+|F|) of the leaf. {len(peaks)} periodic fibre peaks detected and removed.",
                        np.hstack([spec_before, np.full((spec_before.shape[0], 6), 255, np.uint8), spec_after]),
                        {"peaks": peaks}))
    stages.append(Stage("defibre", "Fibre texture removed", "L8 Notch / band-reject filtering",
                        "Gaussian notch-reject (and vertical-axis band-reject) filters delete the repeating "
                        "vein pattern while text survives.", defib))

    # 5 denoise + 6 contrast
    den = enhance.denoise(defib, P.denoise, P.denoise_strength)
    lap("denoise")
    stages.append(Stage("denoised", "Noise reduced", "L7 Smoothing filters (+ bilateral / NL-means)",
                        f"'{P.denoise}' filter removes camera noise but keeps stroke edges.", den))
    con = enhance.gamma(den, P.gamma) if P.gamma != 1 else den
    con = enhance.clahe(con, P.clahe_clip)
    con[~leaf] = 255
    lap("contrast")
    stages.append(Stage("contrast", "Contrast enhanced", "L5 Power law · L6 Histogram equalisation (CLAHE)",
                        f"Gamma {P.gamma} darkens faded ink; CLAHE (clip {P.clahe_clip}) equalises contrast "
                        f"tile by tile.", con,
                        {"hist_before": np.bincount(gray[leaf], minlength=256).tolist(),
                         "hist_after": np.bincount(con[leaf], minlength=256).tolist()}))

    # 7 damage
    holes = damage.detect_holes(leaf)
    cracks = damage.detect_cracks(norm, leaf) if P.detect_cracks else np.zeros_like(leaf)
    dmg = cracks
    restored = damage.inpaint(con, dmg, P.inpaint)
    vis = cv2.cvtColor(con, cv2.COLOR_GRAY2RGB)
    vis[cracks] = (230, 50, 50); vis[holes] = (40, 120, 230)
    lap("damage")
    stages.append(Stage("damage", "Damage map", "L8 Opening with line SE · hole filling",
                        f"Red = cracks (long thin dark runs), blue = binding holes "
                        f"({int(holes.any() and cv2.connectedComponents(holes.astype(np.uint8))[0] - 1)} found).",
                        vis))
    stages.append(Stage("inpainted", "Cracks inpainted", "L9 Restoration (+ Telea inpainting)",
                        "Crack pixels are filled from their surroundings so they are not mistaken for ink.",
                        restored))

    # 8 binarise + 9 clean
    inner = cv2.erode(leaf.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0   # skip burnt edges
    work_leaf = inner          # cracks are already inpainted (not masked out) so crossing text survives
    raw = B.binarize(restored, P.method, P.window, P.k, work_leaf)
    binary = layout.clean_binary(raw, P.min_area)
    lap("binarize")
    stages.append(Stage("binary", f"Binarised ({P.method})", "L10 Segmentation · thresholding",
                        f"Local '{P.method}' threshold, window {P.window}px, then small/large components "
                        f"removed (L8 morphology).", np.where(binary, 0, 255).astype(np.uint8)))

    # 10 layout
    lay = layout.analyse(binary)
    lay_img = layout.draw_layout(np.where(binary, 0, 255).astype(np.uint8), lay)
    lap("layout")
    stages.append(Stage("layout", "Lines, words & glyphs", "L3 Connected components · projection profiles",
                        f"{lay['n_lines']} text lines, {lay['n_words']} words, {lay['n_glyphs']} glyph components.",
                        lay_img))

    # 11 output views
    colour = enhance.color_restore(crop, leaf, P.bg_size)
    lap("colour")
    stages.append(Stage("colour", "Enhanced colour view", "L6 CLAHE in LAB colour space",
                        "Authentic-looking leaf with shadows and stains removed.", colour))
    reading = reading_view(binary, leaf)
    stages.append(Stage("reading", "Restored reading view", "Final output",
                        "Clean digital facsimile: crisp ink on uniform palm-leaf colour.", reading))

    info = dict(skew_deg=round(geom.angle, 2), leaf_found=geom.leaf_found, scale=round(scale, 3),
                crop_size=list(crop.shape[:2]), fibre_peaks=len(peaks),
                crack_px=int(cracks.sum()), hole_px=int(holes.sum()), params=asdict(P))
    res = Result(stages, binary, restored, leaf, geom, lay, T, info)

    if gt_c is not None:
        res.metrics = evaluate(res, gt_c, gray_f, norm, defib, con, restored, leaf)
    return res


def evaluate(res: Result, gt, gray, norm, defib, con, restored, leaf):
    """Compare against ground truth: binarisation quality + how each stage improves contrast."""
    m = metrics.binary_report(res.binary, gt)
    m["stage_contrast"] = {
        "gray": round(enhance.text_contrast(gray, gt, leaf), 3),
        "normalized": round(enhance.text_contrast(norm, gt, leaf), 3),
        "defibre": round(enhance.text_contrast(defib, gt, leaf), 3),
        "contrast": round(enhance.text_contrast(con, gt, leaf), 3),
        "inpainted": round(enhance.text_contrast(restored, gt, leaf), 3),
    }
    return m
