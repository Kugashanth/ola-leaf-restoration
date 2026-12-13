"""Evaluation metrics (standard DIBCO document-binarisation measures + image quality)."""
from __future__ import annotations

import numpy as np
from scipy.signal import convolve2d


def confusion(pred: np.ndarray, gt: np.ndarray):
    tp = np.sum(pred & gt); fp = np.sum(pred & ~gt); fn = np.sum(~pred & gt); tn = np.sum(~pred & ~gt)
    return int(tp), int(fp), int(fn), int(tn)


def f_measure(pred, gt):
    """F = 2PR / (P + R) with ink as the positive class (in %)."""
    tp, fp, fn, _ = confusion(pred, gt)
    p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1)
    return 100 * 2 * p * r / max(p + r, 1e-12), 100 * p, 100 * r


def psnr_binary(pred, gt):
    """DIBCO PSNR with C = 1 (images in {0, 1})."""
    mse = np.mean(pred != gt)
    return float("inf") if mse == 0 else float(10 * np.log10(1 / mse))


def nrm(pred, gt):
    """Negative Rate Metric (lower is better)."""
    tp, fp, fn, tn = confusion(pred, gt)
    return 0.5 * (fn / max(fn + tp, 1) + fp / max(fp + tn, 1))


def drd(pred, gt, n=2, block=8):
    """Distance Reciprocal Distortion (Lu et al. 2004) - lower is better. Flipped pixels near
    many correct-class pixels are punished more, matching human perception."""
    size = 2 * n + 1
    ii, jj = np.mgrid[-n:n + 1, -n:n + 1]
    W = np.zeros((size, size))
    nz = (ii != 0) | (jj != 0)
    W[nz] = 1 / np.sqrt(ii[nz] ** 2 + jj[nz] ** 2)
    W /= W.sum()
    g = gt.astype(np.float64)
    flipped = pred != gt
    if not flipped.any():
        return 0.0
    # DRD_k = sum_W |GT - B_k|; B_k = pred value at flipped pixel
    conv_g = convolve2d(g, W, mode="same", boundary="symm")       # weighted sum of GT
    pv = pred.astype(np.float64)
    drd_map = np.where(pv == 1, 1 - conv_g, conv_g)               # |gt - 1| or |gt - 0|
    total = drd_map[flipped].sum()
    h, w = gt.shape
    hb, wb = h // block * block, w // block * block
    blocks = gt[:hb, :wb].reshape(hb // block, block, wb // block, block).mean(axis=(1, 3))
    nubn = np.sum((blocks > 0) & (blocks < 1))
    return float(total / max(nubn, 1))


def iou(a, b):
    inter = np.sum(a & b); union = np.sum(a | b)
    return float(inter / union) if union else 1.0


def binary_report(pred, gt):
    f, p, r = f_measure(pred, gt)
    return {"F-measure": round(f, 2), "Precision": round(p, 2), "Recall": round(r, 2),
            "PSNR": round(psnr_binary(pred, gt), 2), "DRD": round(drd(pred, gt), 2),
            "NRM": round(nrm(pred, gt), 4)}
