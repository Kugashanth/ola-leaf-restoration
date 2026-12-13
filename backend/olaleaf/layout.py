"""Stages 8-9 - morphological clean-up, then text-line / word / glyph segmentation.

Lecture links: opening/closing, connected components (L3, L8-9), segmentation (L10).
Beyond lecture: projection profiles with autocorrelation-based line-pitch estimation.
"""
from __future__ import annotations

import cv2
import numpy as np


def clean_binary(binary: np.ndarray, min_area: int = 12, max_area_frac: float = 0.02,
                 close: int = 0) -> np.ndarray:
    """Remove specks (too small) and blobs (too large to be a glyph), optional closing."""
    b = binary.astype(np.uint8)
    if close > 1:
        b = cv2.morphologyEx(b, cv2.MORPH_CLOSE, np.ones((close, close), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(b, connectivity=8)
    max_area = max_area_frac * b.size
    areas = st[:, cv2.CC_STAT_AREA]
    good = (areas >= min_area) & (areas <= max_area)
    good[0] = False
    return good[lab]


def line_pitch(profile: np.ndarray) -> int:
    """Estimate the distance between text lines: the first strong peak of the profile's
    autocorrelation after it first drops below zero."""
    p = profile - profile.mean()
    ac = np.correlate(p, p, mode="full")[len(p) - 1:]
    ac /= ac[0] + 1e-9
    neg = np.nonzero(ac < 0)[0]
    start = int(neg[0]) if neg.size else 10
    end = max(start + 2, len(ac) // 2)
    return int(max(10, start + np.argmax(ac[start:end])))


def segment_lines(binary: np.ndarray):
    """Return list of (y0, y1) text-line bands using the horizontal projection profile."""
    prof = binary.sum(axis=1).astype(np.float64)
    if prof.max() == 0:
        return [], prof
    smooth = np.convolve(prof, np.ones(7) / 7, mode="same")
    pitch = line_pitch(smooth)
    # peaks = local maxima at least 0.6*pitch apart and above 25% of the max
    order = np.argsort(-smooth)
    peaks = []
    for y in order:
        if smooth[y] < 0.25 * smooth.max():
            break
        if all(abs(y - q) >= 0.6 * pitch for q in peaks):
            peaks.append(int(y))
    peaks.sort()
    bands = []
    for i, pk in enumerate(peaks):
        top = int(np.argmin(smooth[peaks[i - 1]:pk]) + peaks[i - 1]) if i > 0 else max(0, pk - pitch // 2)
        bot = int(np.argmin(smooth[pk:peaks[i + 1]]) + pk) if i + 1 < len(peaks) else min(len(prof), pk + pitch // 2)
        bands.append((top, bot))
    return bands, smooth


def segment_words(binary_line: np.ndarray, gap: int | None = None):
    """Split a line into words using gaps in the vertical projection profile."""
    col = binary_line.sum(axis=0) > 0
    xs = np.nonzero(col)[0]
    if xs.size == 0:
        return []
    if gap is None:
        gap = max(8, binary_line.shape[0] // 3)
    words, start, prev = [], xs[0], xs[0]
    for x in xs[1:]:
        if x - prev > gap:
            words.append((int(start), int(prev + 1)))
            start = x
        prev = x
    words.append((int(start), int(prev + 1)))
    return words


def analyse(binary: np.ndarray):
    """Lines -> words -> glyphs (connected components). Returns dict + overlay drawing data."""
    bands, profile = segment_lines(binary)
    lines = []
    for (y0, y1) in bands:
        sub = binary[y0:y1]
        words = segment_words(sub)
        n, lab, st, _ = cv2.connectedComponentsWithStats(sub.astype(np.uint8), connectivity=8)
        glyphs = [(int(st[i, 0]), int(st[i, 1] + y0), int(st[i, 2]), int(st[i, 3]))
                  for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= 15]
        lines.append(dict(y0=int(y0), y1=int(y1),
                          words=[(int(a), int(y0), int(b - a), int(y1 - y0)) for a, b in words],
                          glyphs=glyphs))
    return dict(lines=lines, n_lines=len(lines),
                n_words=sum(len(l["words"]) for l in lines),
                n_glyphs=sum(len(l["glyphs"]) for l in lines),
                profile=profile.round(1).tolist())


PALETTE = [(230, 76, 60), (52, 152, 219), (46, 204, 113), (155, 89, 182), (241, 196, 15), (26, 188, 156)]


def draw_layout(base_gray_or_rgb: np.ndarray, layout: dict) -> np.ndarray:
    img = base_gray_or_rgb
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    out = img.copy()
    tint = img.copy()
    for i, ln in enumerate(layout["lines"]):
        c = PALETTE[i % len(PALETTE)]
        cv2.rectangle(tint, (0, ln["y0"]), (img.shape[1] - 1, ln["y1"]), c, -1)
    out = cv2.addWeighted(tint, 0.18, out, 0.82, 0)
    for i, ln in enumerate(layout["lines"]):
        c = PALETTE[i % len(PALETTE)]
        for (x, y, w, h) in ln["glyphs"]:
            cv2.rectangle(out, (x, y), (x + w, y + h), c, 1)
        for (x, y, w, h) in ln["words"]:
            cv2.rectangle(out, (x - 2, y + 1), (x + w + 2, y + h - 2), (40, 40, 40), 1)
        cv2.putText(out, f"L{i + 1}", (4, ln["y0"] + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 2)
    return out
