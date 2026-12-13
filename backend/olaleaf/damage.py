"""Stage 6 - detect physical damage (binding holes, cracks) and inpaint it.

Lecture links: hole filling, opening with a line structuring element, connected-component
analysis (L8-9), image restoration (L9). Beyond lecture: shape-based crack filtering and
PDE/fast-marching inpainting (Telea 2004, Navier-Stokes).
"""
from __future__ import annotations

import cv2
import numpy as np

from .geometry import fill_holes


def detect_holes(leaf: np.ndarray, min_area: int = 60) -> np.ndarray:
    """Binding holes = regions enclosed by the leaf but not part of it (hole filling)."""
    holes = fill_holes(leaf) & ~leaf
    n, lab, st, _ = cv2.connectedComponentsWithStats(holes.astype(np.uint8), connectivity=8)
    keep = np.zeros_like(holes)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] >= min_area:
            keep |= lab == i
    return keep


def detect_cracks(norm: np.ndarray, leaf: np.ndarray, dark_offset: int = 30,
                  min_len: int = 100, line_len: int = 41) -> np.ndarray:
    """Cracks are LONG, THIN, dark lines that follow the fibres (roughly horizontal).
    Text strokes are dark too but short and curved, so:
      1. dark pixels      : darker than (leaf median - dark_offset) on the corrected image
      2. opening with a 1 x line_len horizontal line -> keeps only long straight runs
      3. keep components much wider than tall (elongation > 8) and longer than min_len
    The burnt leaf border is excluded by eroding the leaf mask first."""
    inner = cv2.erode(leaf.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    thr = np.median(norm[inner]) - dark_offset if inner.any() else 180
    dark = ((norm < thr) & inner).astype(np.uint8)
    dark = cv2.dilate(dark, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3)))  # bridge 1-px wobble
    runs = cv2.morphologyEx(dark, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (line_len, 1)))
    runs = cv2.morphologyEx(runs, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 1)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(runs, connectivity=8)
    crack = np.zeros(norm.shape, bool)
    for i in range(1, n):
        w, h = st[i, cv2.CC_STAT_WIDTH], st[i, cv2.CC_STAT_HEIGHT]
        if w >= min_len and w / max(h, 1) > 8:
            crack |= lab == i
    return cv2.dilate(crack.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0


def inpaint(gray: np.ndarray, mask: np.ndarray, method: str = "telea", radius: int = 3) -> np.ndarray:
    if not mask.any() or method == "none":
        return gray
    flag = cv2.INPAINT_TELEA if method == "telea" else cv2.INPAINT_NS
    return cv2.inpaint(gray, mask.astype(np.uint8) * 255, radius, flag)
