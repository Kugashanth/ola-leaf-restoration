"""Stage 3 - remove the periodic fibre/vein texture in the frequency domain.

Palm leaves have parallel veins. After straightening, the veins repeat every few pixels
vertically, which shows up as bright isolated PEAKS in the Fourier spectrum. Text is not
periodic at that frequency, so we can delete the peaks with notch filters and keep the text.

Lecture links: 2-D DFT, spectrum display with log transform, ideal/Butterworth/Gaussian
filters (L7-8, L5 dynamic-range compression). Beyond lecture: AUTOMATIC peak detection and
Gaussian notch-reject filter design.
"""
from __future__ import annotations

import numpy as np


def spectrum(gray: np.ndarray) -> np.ndarray:
    """Centred log-magnitude spectrum  s = log(1 + |F(u,v)|), scaled to 0..255."""
    F = np.fft.fftshift(np.fft.fft2(gray.astype(np.float64) - gray.mean()))
    s = np.log1p(np.abs(F))
    return (s / (s.max() + 1e-9) * 255).astype(np.uint8)


def _distance_grid(shape):
    h, w = shape
    v = np.arange(h) - h // 2
    u = np.arange(w) - w // 2
    return np.sqrt(u[None, :] ** 2 + v[:, None] ** 2), u, v


def lowpass(shape, d0, kind="gaussian", n=2):
    """Ideal / Butterworth / Gaussian low-pass transfer functions H(u,v)."""
    D, _, _ = _distance_grid(shape)
    if kind == "ideal":
        return (D <= d0).astype(np.float64)
    if kind == "butterworth":
        return 1 / (1 + (D / d0) ** (2 * n))
    return np.exp(-(D ** 2) / (2 * d0 ** 2))


def highpass(shape, d0, kind="gaussian", n=2):
    return 1 - lowpass(shape, d0, kind, n)


def apply_filter(gray: np.ndarray, H: np.ndarray) -> np.ndarray:
    """g = IDFT( H * DFT(f) )."""
    F = np.fft.fftshift(np.fft.fft2(gray.astype(np.float64)))
    g = np.real(np.fft.ifft2(np.fft.ifftshift(F * H)))
    return np.clip(g, 0, 255).astype(np.uint8)


def find_peaks(gray: np.ndarray, r_min_frac: float = 0.06, z: float = 7.0, max_peaks: int = 8):
    """Detect isolated bright spectrum peaks (periodic patterns).
    Residual = log|F| - local median of log|F|; keep points with residual > mean + z*std
    outside a protected low-frequency disc (that disc holds the text shape and lighting)."""
    import cv2
    h, w = gray.shape
    F = np.fft.fftshift(np.fft.fft2(gray.astype(np.float64) - gray.mean()))
    L = np.log1p(np.abs(F)).astype(np.float32)
    local = cv2.medianBlur(L, 5)
    local = cv2.blur(local, (15, 15))
    R = L - local
    D, u, v = _distance_grid((h, w))
    r_min = r_min_frac * min(h, w)
    R[D < r_min] = 0
    R[:, : 2] = 0; R[:2, :] = 0
    thr = R[D >= r_min].mean() + z * R[D >= r_min].std()
    cand = np.argwhere(R > thr)
    # strongest first, suppress neighbours (non-maximum suppression)
    cand = sorted(cand.tolist(), key=lambda p: -R[p[0], p[1]])
    peaks = []
    for (py, px) in cand:
        if all((py - qy) ** 2 + (px - qx) ** 2 > 36 for qy, qx in peaks):
            peaks.append((py, px))
        if len(peaks) >= max_peaks:
            break
    return [(int(py - h // 2), int(px - w // 2)) for py, px in peaks]  # (dv, du) offsets


def notch_reject(shape, peaks, d0: float = 3.0):
    """Product of Gaussian notch-reject filters centred on each peak and its mirror."""
    h, w = shape
    v = (np.arange(h) - h // 2)[:, None]
    u = (np.arange(w) - w // 2)[None, :]
    H = np.ones(shape)
    for dv, du in peaks:
        for s in (1, -1):
            D2 = (v - s * dv) ** 2 + (u - s * du) ** 2
            H *= 1 - np.exp(-D2 / (2 * d0 ** 2))
    return H


def vein_band_reject(shape, width_u: float = 2.0, r_min: float = 12.0):
    """Reject the vertical frequency axis (u ~ 0) outside the low-frequency disc. Horizontal
    fibre streaks put their energy exactly there."""
    D, u, v = _distance_grid(shape)
    band = np.exp(-(u[None, :] ** 2) / (2 * width_u ** 2)) * np.ones((shape[0], 1))
    keep = 1 - band * (D > r_min)
    return keep


def vein_frequency(gray: np.ndarray, min_period: float = 4.0, max_period: float = 12.0, ratio: float = 6.0):
    """1-D detector for the leaf veins. After deskewing the veins are horizontal, so the
    average of every row forms a signal that oscillates with the vein period. Its 1-D DFT
    has a clear peak. Returns (v0, period_px, strength) or None. v0 is in 2-D DFT units."""
    h = gray.shape[0]
    # row MEDIAN (not mean) so ink and cracks, which cover few pixels of a row, are ignored
    prof = np.median(gray.astype(np.float64), axis=1)
    k = 9
    trend = np.convolve(np.pad(prof, k, mode="edge"), np.ones(2 * k + 1) / (2 * k + 1), mode="same")[k:-k]
    sig = (prof - trend) * np.hanning(h)
    mag = np.abs(np.fft.rfft(sig))
    freqs = np.fft.rfftfreq(h)
    band = (freqs >= 1 / max_period) & (freqs <= 1 / min_period)
    if not band.any():
        return None
    idx = np.nonzero(band)[0]
    i = idx[np.argmax(mag[idx])]
    strength = mag[i] / (np.median(mag[idx]) + 1e-9)
    if strength < ratio:
        return None
    return int(round(freqs[i] * h)), float(1 / freqs[i]), float(strength)


def remove_fibres(gray: np.ndarray, mode: str = "auto", d0: float = 3.0, strength: float = 0.8):
    """Remove periodic fibre texture. Returns (filtered, H, peaks).
    mode 'auto' : vein-frequency notches (+ any other isolated 2-D peaks)
    mode 'band' : 'auto' + partial band-reject of the vertical frequency axis (fibre streaks)
    mode 'none' : do nothing"""
    if mode == "none":
        return gray, np.ones(gray.shape), []
    peaks = find_peaks(gray)
    vein = vein_frequency(gray)
    if vein:
        v0 = vein[0]
        for m in (1, 2):                       # fundamental + 2nd harmonic
            if m * v0 < gray.shape[0] // 2:
                peaks.append((m * v0, 0))
    H = np.ones(gray.shape)
    if peaks:
        h, w = gray.shape
        v = (np.arange(h) - h // 2)[:, None]
        u = (np.arange(w) - w // 2)[None, :]
        for dv, du in peaks:
            for sg in (1, -1):                 # elongated notch: narrow in v, wider in u
                D2 = ((v - sg * dv) / 1.5) ** 2 + ((u - sg * du) / (2 * d0)) ** 2
                H *= 1 - np.exp(-D2 / 2)
    if mode == "band":
        r_min = 0.08 * min(gray.shape)
        H = H * (1 - strength * (1 - vein_band_reject(gray.shape, 1.5, r_min)))
    F = np.fft.fftshift(np.fft.fft2(gray.astype(np.float64)))
    g = np.real(np.fft.ifft2(np.fft.ifftshift(F * H)))
    return np.clip(g, 0, 255).astype(np.uint8), H, peaks
