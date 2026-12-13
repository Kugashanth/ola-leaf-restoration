"""Stages 2-5 - grey conversion, illumination/stain removal, denoising and contrast.

Lecture links: point processing & power-law (L5), histograms / equalisation (L6),
spatial smoothing filters (L7). Beyond lecture: background estimation by morphological
closing (a Retinex-style flat-field correction), CLAHE, bilateral and non-local means.
"""
from __future__ import annotations

import cv2
import numpy as np


def to_gray(rgb: np.ndarray, channel: str = "gray") -> np.ndarray:
    """Pick the grey representation that gives the best ink/leaf contrast."""
    if rgb.ndim == 2:
        return rgb
    if channel == "gray":
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if channel == "L":
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[..., 0]
    if channel == "min":                       # darkest channel per pixel
        return rgb.min(axis=2)
    idx = {"red": 0, "green": 1, "blue": 2}[channel]
    return rgb[..., idx].copy()


def fill_outside(gray: np.ndarray, leaf: np.ndarray) -> np.ndarray:
    """Replace pixels outside the leaf (background, binding holes) with the leaf median,
    so later filters are not disturbed by the dark background."""
    out = gray.copy()
    if leaf is not None and (~leaf).any():
        out[~leaf] = int(np.median(gray[leaf]))
    return out


def estimate_background(gray: np.ndarray, size: int = 21) -> np.ndarray:
    """Background = closing with a disc larger than the strokes (dark ink disappears),
    then a median blur to smooth it."""
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, se)
    return cv2.medianBlur(bg, 2 * (size // 2) + 1)


def normalize_illumination(gray: np.ndarray, size: int = 21):
    """Flat-field correction  N = I / B * 255. Removes shadows, uneven light and stains
    because these change slowly while the ink changes quickly."""
    bg = estimate_background(gray, size).astype(np.float64)
    norm = gray.astype(np.float64) / np.maximum(bg, 1) * 255.0
    return np.clip(norm, 0, 255).astype(np.uint8), bg.astype(np.uint8)


def denoise(gray: np.ndarray, method: str = "bilateral", strength: int = 7) -> np.ndarray:
    if method == "none":
        return gray
    if method == "gaussian":
        return cv2.GaussianBlur(gray, (0, 0), max(strength / 7, 0.3))
    if method == "median":
        return cv2.medianBlur(gray, 3 if strength < 8 else 5)
    if method == "bilateral":
        return cv2.bilateralFilter(gray, 5, strength * 6, 5)
    if method == "nlmeans":
        return cv2.fastNlMeansDenoising(gray, None, h=strength, templateWindowSize=7, searchWindowSize=21)
    raise ValueError(method)


def gamma(gray: np.ndarray, g: float) -> np.ndarray:
    lut = np.clip(255 * (np.arange(256) / 255.0) ** g, 0, 255).astype(np.uint8)
    return cv2.LUT(gray, lut)


def clahe(gray: np.ndarray, clip: float = 2.0, tiles: int = 8) -> np.ndarray:
    if clip <= 0:
        return gray
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=(tiles, max(2, tiles // 4))).apply(gray)


def equalize(gray: np.ndarray) -> np.ndarray:
    """Global histogram equalisation written from scratch: s_k = 255 * CDF(r_k)."""
    hist = np.bincount(gray.ravel(), minlength=256)
    cdf = np.cumsum(hist) / gray.size
    return cv2.LUT(gray, np.round(255 * cdf).astype(np.uint8))


def color_restore(rgb: np.ndarray, leaf: np.ndarray, size: int = 21, clip: float = 1.5) -> np.ndarray:
    """Cleaned *colour* view: flat-field each channel, re-apply the average leaf colour,
    then CLAHE on the L channel. Keeps the authentic look but removes stains/shadows."""
    out = np.empty_like(rgb)
    for c in range(3):
        ch = fill_outside(rgb[..., c], leaf)
        n, _ = normalize_illumination(ch, size)
        tgt = float(np.median(rgb[..., c][leaf])) if leaf.any() else 200.0
        out[..., c] = np.clip(n.astype(np.float64) / 255 * max(tgt, 150), 0, 255).astype(np.uint8)
    lab = cv2.cvtColor(out, cv2.COLOR_RGB2LAB)
    lab[..., 0] = clahe(lab[..., 0], clip)
    out = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    out[~leaf] = (30, 30, 34)
    return out


def text_contrast(gray: np.ndarray, gt: np.ndarray, leaf: np.ndarray | None = None) -> float:
    """Fisher-style contrast between ink and leaf pixels: |mu_bg - mu_ink| / sqrt(var_bg + var_ink).
    Higher = text easier to separate. Used to score enhancement stages against ground truth."""
    region = leaf if leaf is not None else np.ones_like(gt, bool)
    ink = gray[gt & region].astype(np.float64)
    bg = gray[~gt & region].astype(np.float64)
    if ink.size == 0 or bg.size == 0:
        return 0.0
    return float(abs(bg.mean() - ink.mean()) / np.sqrt(bg.var() + ink.var() + 1e-9))
