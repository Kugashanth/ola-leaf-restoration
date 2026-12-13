"""Stage 7 - binarisation: separate ink (True) from leaf (False).

All methods are written from scratch with integral-image style box filters.
Global : Otsu (L6/L10), iterative global threshold (Gonzalez & Woods).
Local  : Niblack (1986), Sauvola (2000), Wolf (2002), adaptive mean - beyond lecture,
         they handle uneven contrast that a single global threshold cannot.
"""
from __future__ import annotations

import cv2
import numpy as np


def otsu_threshold(gray: np.ndarray, mask: np.ndarray | None = None) -> int:
    """Otsu: choose t maximising the between-class variance  w0*w1*(mu0-mu1)^2."""
    vals = gray[mask] if mask is not None else gray.ravel()
    hist = np.bincount(vals.ravel(), minlength=256).astype(np.float64)
    p = hist / max(hist.sum(), 1)
    omega = np.cumsum(p)
    mu = np.cumsum(p * np.arange(256))
    mu_t = mu[-1]
    denom = omega * (1 - omega)
    sigma_b = np.where(denom > 0, (mu_t * omega - mu) ** 2 / np.maximum(denom, 1e-12), 0)
    return int(np.argmax(sigma_b))


def iterative_threshold(gray: np.ndarray, mask=None, eps: float = 0.5) -> int:
    """Basic global thresholding: T = (mean(G1) + mean(G2)) / 2 until T stops changing."""
    vals = (gray[mask] if mask is not None else gray.ravel()).astype(np.float64)
    T = vals.mean()
    while True:
        g1, g2 = vals[vals > T], vals[vals <= T]
        newT = 0.5 * ((g1.mean() if g1.size else T) + (g2.mean() if g2.size else T))
        if abs(newT - T) < eps:
            return int(round(newT))
        T = newT


def _local_stats(gray: np.ndarray, window: int):
    f = gray.astype(np.float64)
    m = cv2.boxFilter(f, -1, (window, window), borderType=cv2.BORDER_REFLECT)
    m2 = cv2.boxFilter(f * f, -1, (window, window), borderType=cv2.BORDER_REFLECT)
    s = np.sqrt(np.maximum(m2 - m * m, 0))
    return f, m, s


def niblack(gray, window=25, k=-0.2):
    """T(x,y) = m + k*s"""
    f, m, s = _local_stats(gray, window)
    return f <= m + k * s


def sauvola(gray, window=25, k=0.2, R=128.0):
    """T(x,y) = m * (1 + k * (s/R - 1))"""
    f, m, s = _local_stats(gray, window)
    return f <= m * (1 + k * (s / R - 1))


def wolf(gray, window=25, k=0.5):
    """T = (1-k)m + k*M + k*(s/Smax)*(m - M), M = min grey, Smax = max local std."""
    f, m, s = _local_stats(gray, window)
    M, smax = f.min(), max(s.max(), 1e-6)
    return f <= (1 - k) * m + k * M + k * (s / smax) * (m - M)


def adaptive_mean(gray, window=25, C=10):
    f, m, _ = _local_stats(gray, window)
    return f <= m - C


METHODS = ["otsu", "iterative", "niblack", "sauvola", "wolf", "adaptive"]


def binarize(gray: np.ndarray, method: str = "sauvola", window: int = 25, k: float | None = None,
             leaf: np.ndarray | None = None) -> np.ndarray:
    window = int(window) | 1
    if method == "otsu":
        out = gray <= otsu_threshold(gray, leaf)
    elif method == "iterative":
        out = gray <= iterative_threshold(gray, leaf)
    elif method == "niblack":
        out = niblack(gray, window, -0.2 if k is None else k)
    elif method == "sauvola":
        out = sauvola(gray, window, 0.2 if k is None else k)
    elif method == "wolf":
        out = wolf(gray, window, 0.5 if k is None else k)
    elif method == "adaptive":
        out = adaptive_mean(gray, window, 10 if k is None else k)
    else:
        raise ValueError(method)
    if leaf is not None:
        out &= leaf
    return out
