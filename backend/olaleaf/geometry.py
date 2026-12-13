"""Stage 1 - find the leaf, straighten it (deskew) and crop it.

Lecture links: thresholding (L5), morphology - closing / hole filling (L8-9),
connected components & pixel connectivity (L3). Beyond lecture: minimum-area
rectangle and projection-profile skew estimation.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Geometry:
    angle: float                 # rotation applied to straighten the leaf (degrees)
    M: np.ndarray                # 2x3 affine matrix used for the rotation
    box: tuple                   # crop box (x, y, w, h) in the rotated image
    out_shape: tuple             # (H, W) of the rotated full image
    leaf_found: bool

    def apply(self, img, nearest=False, border=0):
        """Apply the same rotate + crop to another image (e.g. a ground-truth mask)."""
        H, W = self.out_shape
        x, y, w, h = self.box
        if img.dtype == bool or nearest:
            # masks: linear interpolation on float + threshold 0.5 keeps them aligned with the photo
            m = cv2.warpAffine(img.astype(np.float32), self.M, (W, H), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=0)[y:y + h, x:x + w] > 0.5
            return m if img.dtype == bool else m.astype(img.dtype)
        rot = cv2.warpAffine(img, self.M, (W, H), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=border)
        return rot[y:y + h, x:x + w]


def fill_holes(mask: np.ndarray) -> np.ndarray:
    """Morphological hole filling: flood the background from the border, everything not
    reached is a hole (Gonzalez & Woods, region filling)."""
    m = (mask > 0).astype(np.uint8) * 255
    h, w = m.shape
    flood = np.pad(m, 1, constant_values=0).copy()
    ff_mask = np.zeros((h + 4, w + 4), np.uint8)
    cv2.floodFill(flood, ff_mask, (0, 0), 255)
    holes = cv2.bitwise_not(flood[1:-1, 1:-1])
    return (m | holes) > 0


def _leaf_feature(rgb):
    """Palm leaves are yellow-brown (saturated); cloth, tables and paper behind them are grey or
    white (unsaturated). So the HSV saturation channel separates leaf from background well,
    even where stains make the leaf dark. Falls back to grey level if saturation is flat."""
    s = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[..., 1]
    s = cv2.GaussianBlur(s, (9, 9), 0)
    t, _ = cv2.threshold(s, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    hi, lo = s[s > t], s[s <= t]
    if hi.size and lo.size and hi.mean() - lo.mean() > 35:
        return s
    return cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (9, 9), 0)


def detect_leaf(rgb: np.ndarray):
    """Return (leaf_mask, found). Leaf = largest region after Otsu on the saturation channel,
    with interior gaps filled EXCEPT small round binding holes."""
    feat = _leaf_feature(rgb)
    _, bw = cv2.threshold(feat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    if n <= 1:
        return np.ones(feat.shape, bool), False
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    leaf = lab == k
    frac = leaf.mean()
    if frac < 0.03 or frac > 0.93:          # no visible background: leaf fills the photo
        return np.ones(feat.shape, bool), False
    # fill every interior gap except round holes (binding holes) -> circularity test
    gaps = fill_holes(leaf) & ~leaf
    m, glab, gst, _ = cv2.connectedComponentsWithStats(gaps.astype(np.uint8), connectivity=8)
    for i in range(1, m):
        comp = (glab == i).astype(np.uint8)
        area = gst[i, cv2.CC_STAT_AREA]
        cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        per = cv2.arcLength(cnts[0], True) if cnts else 1
        circ = 4 * np.pi * area / max(per * per, 1)
        is_binding_hole = circ > 0.6 and 60 <= area <= 0.01 * leaf.sum()
        if not is_binding_hole:
            leaf |= comp > 0
    return leaf, True


def projection_skew(binary_text: np.ndarray, search=5.0, step=0.25) -> float:
    """Skew estimate (beyond lecture): rotate the text mask by small angles and keep the angle
    whose horizontal projection profile has the largest variance (sharpest text lines)."""
    small = cv2.resize(binary_text.astype(np.uint8) * 255, None, fx=0.5, fy=0.5,
                       interpolation=cv2.INTER_AREA)
    h, w = small.shape
    best, best_a = -1, 0.0
    for a in np.arange(-search, search + 1e-9, step):
        M = cv2.getRotationMatrix2D((w / 2, h / 2), a, 1)
        r = cv2.warpAffine(small, M, (w, h))
        v = np.var(r.sum(axis=1).astype(np.float64))
        if v > best:
            best, best_a = v, a
    return float(best_a)


def straighten(rgb: np.ndarray, pad: int = 6):
    """Detect, deskew and crop the leaf. Returns (crop_rgb, crop_leaf_mask, Geometry, overlay)."""
    leaf, found = detect_leaf(rgb)
    H, W = leaf.shape
    overlay = rgb.copy()
    if found:
        cnts, _ = cv2.findContours(leaf.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = max(cnts, key=cv2.contourArea)
        (cx, cy), (rw, rh), a = cv2.minAreaRect(c)
        if rw < rh:
            a -= 90
        if a < -45:
            a += 180
        if a > 45:
            a -= 180
        angle = float(a)
        cv2.drawContours(overlay, [c], -1, (60, 220, 90), 3)
        box = cv2.boxPoints(((cx, cy), (rw, rh), a if rw >= rh else a + 90)).astype(np.int32)
        cv2.polylines(overlay, [box], True, (230, 60, 60), 2)
    else:
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        dark = cv2.adaptiveThreshold(gray, 1, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 15)
        angle = -projection_skew(dark)
    M = cv2.getRotationMatrix2D((W / 2, H / 2), angle, 1.0)
    rot_mask = cv2.warpAffine(leaf.astype(np.uint8), M, (W, H), flags=cv2.INTER_NEAREST)
    ys, xs = np.nonzero(rot_mask)
    x0, x1 = max(0, xs.min() - pad), min(W, xs.max() + pad + 1)
    y0, y1 = max(0, ys.min() - pad), min(H, ys.max() + pad + 1)
    geom = Geometry(angle, M, (int(x0), int(y0), int(x1 - x0), int(y1 - y0)), (H, W), found)
    crop = geom.apply(rgb)
    crop_mask = geom.apply(leaf)
    return crop, crop_mask, geom, overlay
