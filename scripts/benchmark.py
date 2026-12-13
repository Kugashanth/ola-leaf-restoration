"""Benchmark the OlaLeaf pipeline on synthetic leaves with known ground truth.

    python scripts/benchmark.py --n 10        (10 leaves per severity level)

Writes backend/app/static_data/benchmark.json (used by the web app) and figures in docs/figures/.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "backend"))

import cv2  # noqa: E402
from olaleaf import binarize as B, damage, enhance, geometry, metrics, pipeline  # noqa: E402
from olaleaf.synth import generate  # noqa: E402

SEV = ["light", "medium", "heavy"]
ABLATIONS = {
    "Full pipeline": {},
    "– deskew/crop only (no enhancement)": "raw",
    "– no illumination correction": {"illumination": False},
    "– no FFT fibre removal": {"fibre_mode": "none"},
    "– no denoising": {"denoise": "none"},
    "– no gamma": {"gamma": 1.0},
    "+ CLAHE (clip 2)": {"clahe_clip": 2.0},
    "– no crack inpainting": {"detect_cracks": False},
}


def raw_binarize(L, method):
    crop, leaf, g, _ = geometry.straighten(L.image)
    gt = g.apply(L.gt)
    gray = enhance.fill_outside(enhance.to_gray(crop), leaf)
    inner = cv2.erode(leaf.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    b = B.binarize(gray, method, 31, None, inner)
    return b, gt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seed0", type=int, default=1000)
    args = ap.parse_args()

    leaves = {s: [generate(args.seed0 + i, s) for i in range(args.n)] for s in SEV}
    out = {"n_per_severity": args.n, "severities": SEV}

    # 1. binarisation methods: raw grey vs full pipeline
    meth = {}
    for m in B.METHODS:
        meth[m] = {}
        for s in SEV:
            raw, full = [], []
            for L in leaves[s]:
                b, gt = raw_binarize(L, m)
                raw.append(metrics.binary_report(b, gt))
                r = pipeline.run(L.image, {"method": m, "k": None}, L.gt)
                full.append({k: v for k, v in r.metrics.items() if k != "stage_contrast"})
            avg = lambda rows: {k: round(float(np.mean([x[k] for x in rows])), 3) for k in rows[0]}
            meth[m][s] = {"raw": avg(raw), "pipeline": avg(full)}
        print("method", m, {s: meth[m][s]["pipeline"]["F-measure"] for s in SEV})
    out["methods"] = meth

    # 2. ablation study
    abl = {}
    for name, cfg in ABLATIONS.items():
        abl[name] = {}
        for s in SEV:
            f = []
            for L in leaves[s]:
                if cfg == "raw":
                    b, gt = raw_binarize(L, "sauvola")
                    f.append(metrics.f_measure(b, gt)[0])
                else:
                    f.append(pipeline.run(L.image, cfg, L.gt).metrics["F-measure"])
            abl[name][s] = round(float(np.mean(f)), 2)
        print("ablation", name, abl[name])
    out["ablation"] = abl

    # 3. stage contrast, geometry, cracks, fibres, layout, timing
    stage, skew_err, crack_iou, period_err, lines_ok, times = {}, [], [], [], [], []
    from olaleaf import fourier
    for s in SEV:
        rows = []
        for L in leaves[s]:
            t = time.perf_counter()
            r = pipeline.run(L.image, {}, L.gt)
            times.append(time.perf_counter() - t)
            rows.append(r.metrics["stage_contrast"])
            skew_err.append(abs(r.info["skew_deg"] + L.meta["skew_deg"]))
            cm = r.geometry.apply(L.meta["crack_mask"])
            cmd = cv2.dilate(cm.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            stg = {st.key: st for st in r.stages}
            crop, leaf, g, _ = geometry.straighten(L.image)
            norm, _ = enhance.normalize_illumination(enhance.fill_outside(enhance.to_gray(crop), leaf))
            norm[~leaf] = 255
            crack_iou.append(metrics.iou(damage.detect_cracks(norm, leaf), cmd))
            v = fourier.vein_frequency(norm)
            period_err.append(abs(v[1] - L.meta["fibre_period_px"]) if v else None)
            lines_ok.append(r.layout["n_lines"] == L.meta["lines"])
        stage[s] = {k: round(float(np.mean([x[k] for x in rows])), 3) for k in rows[0]}
    pe = [p for p in period_err if p is not None]
    out["stage_contrast"] = stage
    out["checks"] = {
        "skew_error_deg_mean": round(float(np.mean(skew_err)), 3),
        "crack_iou_mean": round(float(np.mean(crack_iou)), 3),
        "vein_detect_rate": round(len(pe) / len(period_err), 3),
        "vein_period_error_px": round(float(np.mean(pe)), 3) if pe else None,
        "line_count_accuracy": round(float(np.mean(lines_ok)), 3),
        "runtime_s_mean": round(float(np.mean(times)), 3),
    }
    print(out["checks"])

    dst = os.path.join(ROOT, "backend", "app", "static_data")
    os.makedirs(dst, exist_ok=True)
    with open(os.path.join(dst, "benchmark.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    make_figures(out)


def make_figures(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig_dir = os.path.join(ROOT, "docs", "figures"); os.makedirs(fig_dir, exist_ok=True)
    cols = ["#3d7ea6", "#c98b2b", "#8c4a2f"]

    # methods
    ms = list(out["methods"])
    fig, ax = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for i, mode in enumerate(["raw", "pipeline"]):
        for j, s in enumerate(SEV):
            ax[i].bar(np.arange(len(ms)) + (j - 1) * 0.27, [out["methods"][m][s][mode]["F-measure"] for m in ms],
                      0.27, label=s, color=cols[j])
        ax[i].set_xticks(range(len(ms)), ms); ax[i].set_title("Raw grey image" if mode == "raw" else "After OlaLeaf pre-processing")
        ax[i].grid(axis="y", alpha=.3)
    ax[0].set_ylabel("F-measure (%)"); ax[1].legend(title="Damage", loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3); ax[0].set_ylim(0, 100)
    fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "benchmark_methods.png"), dpi=150); plt.close(fig)

    # ablation
    names = list(out["ablation"])
    vals = [np.mean(list(out["ablation"][n].values())) for n in names]
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.barh(names[::-1], vals[::-1], color=["#8c4a2f" if n == "Full pipeline" else "#c9a877" for n in names[::-1]])
    for y, v in enumerate(vals[::-1]):
        ax.text(v + .3, y, f"{v:.1f}", va="center")
    ax.set_xlabel("Mean F-measure (%)"); ax.set_title("Ablation: removing one stage at a time")
    ax.set_xlim(0, 100); fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "ablation.png"), dpi=150); plt.close(fig)

    # stage contrast
    keys = list(out["stage_contrast"]["light"])
    fig, ax = plt.subplots(figsize=(8, 4))
    for j, s in enumerate(SEV):
        ax.plot(keys, [out["stage_contrast"][s][k] for k in keys], "o-", color=cols[j], label=s)
    ax.set_ylabel("Ink / leaf separability (Fisher ratio)"); ax.set_title("Text contrast after each stage")
    ax.grid(alpha=.3); ax.legend(); fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "stage_contrast.png"), dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
