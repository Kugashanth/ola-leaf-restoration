"""Synthetic ola-leaf (palm-leaf manuscript) generator.

Real degraded manuscripts have no "perfect" answer to compare against, so we also build
synthetic leaves where we KNOW the true text mask (ground truth). Every degradation that
appears on real puskola manuscripts is simulated:

    leaf colour + fibre streaks + periodic veins   -> texture that hides the text
    faded ink                                      -> low contrast strokes
    stains, burnt edges, uneven lighting           -> non-uniform background
    cracks along the fibres, binding holes         -> structural damage
    camera noise, blur, skew, JPEG compression     -> acquisition artefacts
"""
from __future__ import annotations

import os
import random
from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_CANDIDATES = [
    os.environ.get("OLA_FONT", ""),
    "/usr/share/fonts/truetype/freefont/FreeSerifBold.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSerif.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansSinhala-Regular.ttf",
    "/usr/share/fonts/truetype/noto/NotoSerifSinhala-Regular.ttf",
    "C:/Windows/Fonts/iskpota.ttf",
    "C:/Windows/Fonts/Nirmala.ttf",
    "/System/Library/Fonts/Supplemental/Sinhala Sangam MN.ttc",
]

# Words for the synthetic text. The opening line is the traditional Pali homage that
# begins many ola-leaf manuscripts.
HOMAGE = "නමෝ තස්ස භගවතෝ අරහතෝ සම්මා සම්බුද්ධස්ස"
WORDS = ("ශ්‍රී ලංකාව බුදු දහම ධර්මය පොත ලිපිය ගම රජ කවිය සිංහල ඉතිහාසය පුස්කොළ ගුරු "
         "ශිෂ්‍ය මහා විහාරය නුවර සඳ හිරු මල ගස වතුර ගඟ කඳු පන්සල සීලය මෛත්‍රිය කරුණාව "
         "ප්‍රඥාව සතුට ජීවිතය ලෝකය සත්‍යය ආයුබෝවන් වෙදකම ඖෂධ ගොවිතැන කුඹුර වැසි").split()

SEVERITY = {
    "light":  dict(fade=0.25, stains=2, cracks=1, noise=3.0, light=0.20, blur=0.4, jpeg=90),
    "medium": dict(fade=0.45, stains=4, cracks=3, noise=6.0, light=0.35, blur=0.8, jpeg=75),
    "heavy":  dict(fade=0.65, stains=7, cracks=5, noise=9.0, light=0.50, blur=1.1, jpeg=60),
}


@dataclass
class SynthLeaf:
    image: np.ndarray          # degraded RGB photo (uint8)
    gt: np.ndarray             # ground-truth text mask, True = ink (bool)
    clean: np.ndarray          # same leaf without damage/noise (RGB uint8)
    meta: dict = field(default_factory=dict)


def find_font() -> str:
    for p in FONT_CANDIDATES:
        if p and os.path.exists(p):
            return p
    raise FileNotFoundError("No Sinhala-capable font found. Set OLA_FONT to a .ttf path.")


def _smooth_field(h, w, scale, rng):
    """Low-frequency random field in [0, 1] (used for fading, lighting, colour variation)."""
    small = rng.random((max(2, h // scale), max(2, w // scale)))
    f = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    f = cv2.GaussianBlur(f, (0, 0), scale / 2)
    return (f - f.min()) / (f.max() - f.min() + 1e-9)


def _leaf_mask(h, w, holes):
    """Long leaf with rounded ends and two round binding holes."""
    m = np.zeros((h, w), np.uint8)
    r = h // 2
    cv2.rectangle(m, (r, 0), (w - r, h - 1), 255, -1)
    cv2.ellipse(m, (r, r), (r, r), 0, 90, 270, 255, -1)
    cv2.ellipse(m, (w - r, r), (r, r), 0, -90, 90, 255, -1)
    for (cx, cy, rad) in holes:
        cv2.circle(m, (cx, cy), rad, 0, -1, lineType=cv2.LINE_AA)
    return m


def _render_text(h, w, holes, font_path, size, rng, n_lines):
    """Render Sinhala text lines into a mask, flowing around the binding holes."""
    img = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype(font_path, size)
    margin_x = int(h * 0.55)
    top, bottom = int(h * 0.14), int(h * 0.86)
    pitch = (bottom - top) / n_lines
    gap = holes[0][2] + 28
    segments, x = [], margin_x
    for (cx, _, _) in sorted(holes):
        segments.append((x, cx - gap)); x = cx + gap
    segments.append((x, w - margin_x))
    words = list(WORDS)
    for li in range(n_lines):
        y = top + li * pitch + (pitch - size) * 0.35
        for si, (x0, x1) in enumerate(segments):
            cursor = x0
            seq = HOMAGE.split() if (li == 0 and si == 0) else []
            while True:
                word = seq.pop(0) if seq else rng.choice(words)
                tw = draw.textlength(word + " ", font=font)
                if cursor + tw > x1:
                    break
                draw.text((cursor, y + rng.uniform(-1.5, 1.5)), word, fill=255, font=font)
                cursor += tw
    return np.array(img)


def _crack_paths(h, w, leaf, n, rng):
    """Cracks run along the fibres (mostly horizontal) as thin dark random walks."""
    crack = np.zeros((h, w), np.uint8)
    ys, xs = np.nonzero(leaf)
    for _ in range(n):
        y = float(rng.integers(int(h * 0.1), int(h * 0.9)))
        length = int(w * rng.uniform(0.25, 0.7))
        x0 = int(rng.integers(int(h * 0.3), max(int(h * 0.31), w - length - int(h * 0.3))))
        pts, slope = [], rng.uniform(-0.03, 0.03)
        for x in range(x0, x0 + length, 6):
            y += slope * 6 + rng.normal(0, 0.6)
            pts.append((x, int(np.clip(y, 2, h - 3))))
        cv2.polylines(crack, [np.array(pts, np.int32)], False, 255,
                      int(rng.integers(1, 3)), lineType=cv2.LINE_AA)
    return cv2.bitwise_and(crack, leaf)


def generate(seed: int = 0, severity: str = "medium", width: int = 1600, height: int = 230,
             n_lines: int = 4, font_size: int = 30, skew: float | None = None) -> SynthLeaf:
    """Generate one degraded ola leaf with its ground truth."""
    rng = np.random.default_rng(seed)
    pyr = random.Random(seed)
    p = SEVERITY[severity]
    h, w = height, width

    holes = [(int(w * 0.3), h // 2, 13), (int(w * 0.7), h // 2, 13)]
    leaf = _leaf_mask(h, w, holes)

    # ---- 1. leaf material: base colour + colour drift + fibre streaks + periodic veins ----
    base = np.array([206, 172, 108], np.float64)
    drift = (_smooth_field(h, w, 120, rng) - 0.5) * 24
    streak = rng.normal(0, 1, (h, w))
    streak = cv2.blur(streak, (81, 1)) * 9 * 5                      # long horizontal fibres
    period = rng.uniform(6.5, 8.5)
    yy = np.arange(h)[:, None]
    veins = 10 * np.sin(2 * np.pi * yy / period + _smooth_field(h, w, 300, rng) * 0.4)
    tone = drift + streak + veins
    leaf_rgb = base[None, None, :] + tone[..., None] * np.array([1.0, 0.95, 0.8])

    # darker, slightly burnt edges
    dist = cv2.distanceTransform((leaf > 0).astype(np.uint8), cv2.DIST_L2, 5)
    edge = np.clip(1 - dist / 14, 0, 1)[..., None]
    leaf_rgb = leaf_rgb * (1 - 0.35 * edge)

    # ---- 2. ink: incised text filled with soot/oil ----
    txt = _render_text(h, w, holes, find_font(), font_size, pyr, n_lines)
    txt = cv2.bitwise_and(txt, leaf)
    gt_leaf = txt > 110
    ink = np.array([45, 32, 22], np.float64)
    a = (txt / 255.0)[..., None]
    clean_leaf = leaf_rgb * (1 - a) + ink * a

    # faded ink: alpha reduced by a smooth random field
    fade = 1 - p["fade"] * _smooth_field(h, w, 90, rng)
    a_f = a * fade[..., None]
    deg = leaf_rgb * (1 - a_f) + ink * a_f

    # ---- 3. stains ----
    stain = np.zeros((h, w), np.float64)
    for _ in range(p["stains"]):
        cx, cy = rng.integers(0, w), rng.integers(0, h)
        ax_, ay_ = int(rng.integers(30, 130)), int(rng.integers(20, 90))
        blob = np.zeros((h, w), np.uint8)
        cv2.ellipse(blob, (int(cx), int(cy)), (ax_, ay_), float(rng.uniform(0, 180)), 0, 360, 255, -1)
        stain = np.maximum(stain, cv2.GaussianBlur(blob.astype(np.float64) / 255, (0, 0), 15)
                           * rng.uniform(0.25, 0.55))
    deg = deg * (1 - stain[..., None] * np.array([0.55, 0.62, 0.75]))

    # ---- 4. cracks ----
    crack = _crack_paths(h, w, leaf, p["cracks"], rng)
    ca = (crack / 255.0)[..., None]
    deg = deg * (1 - 0.85 * ca) + 0.85 * np.array([80, 60, 42]) * ca
    gt_leaf &= crack < 128

    # ---- 5. place on dark cloth background, uneven lighting ----
    pad_y, pad_x = 70, 80
    H, W = h + 2 * pad_y, w + 2 * pad_x
    cloth = 38 + 10 * _smooth_field(H, W, 40, rng) + rng.normal(0, 3, (H, W))
    canvas = np.repeat(cloth[..., None], 3, axis=2) * np.array([0.9, 0.85, 0.95])
    clean_c, gt_c, crack_c = canvas.copy(), np.zeros((H, W), bool), np.zeros((H, W), np.uint8)
    region = (slice(pad_y, pad_y + h), slice(pad_x, pad_x + w))
    lm = (leaf > 0)[..., None]
    canvas[region] = np.where(lm, deg, canvas[region])
    clean_c[region] = np.where(lm, clean_leaf, clean_c[region])
    gt_c[region] = gt_leaf
    crack_c[region] = crack
    leaf_c = np.zeros((H, W), np.uint8); leaf_c[region] = leaf

    gx = np.linspace(-1, 1, W)[None, :]; gy = np.linspace(-1, 1, H)[:, None]
    theta = rng.uniform(0, 2 * np.pi)
    lighting = 1 - p["light"] * (0.5 + 0.5 * (np.cos(theta) * gx + np.sin(theta) * gy)) \
                 - 0.15 * (gx ** 2 + gy ** 2)
    canvas *= lighting[..., None]

    # ---- 6. camera: skew, blur, noise, JPEG ----
    angle = float(rng.uniform(-4, 4)) if skew is None else float(skew)
    M = cv2.getRotationMatrix2D((W / 2, H / 2), angle, 1.0)
    rot = lambda im, inter: cv2.warpAffine(im, M, (W, H), flags=inter, borderMode=cv2.BORDER_REFLECT)
    canvas = rot(canvas.astype(np.float32), cv2.INTER_LINEAR)
    clean_c = rot(clean_c.astype(np.float32), cv2.INTER_LINEAR)
    # masks: rotate as float with the SAME interpolation as the photo, then threshold at 0.5
    # (INTER_NEAREST uses a different rounding and shifts masks by up to 1 px)
    rmask = lambda m: rot(m.astype(np.float32), cv2.INTER_LINEAR) > 0.5
    gt_c, crack_c, leaf_c = rmask(gt_c), rmask(crack_c > 0), rmask(leaf_c > 0)

    canvas = cv2.GaussianBlur(canvas, (0, 0), p["blur"])
    canvas = canvas + rng.normal(0, p["noise"], canvas.shape)
    img = np.clip(canvas, 0, 255).astype(np.uint8)
    ok, enc = cv2.imencode(".jpg", img[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, p["jpeg"]])
    img = cv2.imdecode(enc, cv2.IMREAD_COLOR)[..., ::-1].copy()

    meta = dict(seed=seed, severity=severity, skew_deg=round(angle, 2), fibre_period_px=round(period, 2),
                lines=n_lines, holes=len(holes), cracks=p["cracks"], stains=p["stains"],
                crack_mask=crack_c, leaf_mask=leaf_c)
    return SynthLeaf(img, gt_c, np.clip(clean_c, 0, 255).astype(np.uint8), meta)
