"""OlaLeaf REST API (FastAPI).

Endpoints
  GET  /api/health                 service status
  GET  /api/samples                list bundled sample leaves (with ground truth)
  GET  /api/samples/{id}.png       sample image
  POST /api/generate               make a new synthetic damaged leaf
  POST /api/process                run the full pipeline on an upload or a sample
  POST /api/compare                run every binarisation method side by side
  GET  /api/benchmark              pre-computed benchmark results
  GET  /api/params                 default pipeline parameters + allowed values
The built React front-end (frontend/dist) is served at "/".
"""
from __future__ import annotations

import base64
import io
import json
import os
import time
import uuid
from dataclasses import asdict
from typing import Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from olaleaf import binarize as B
from olaleaf import enhance, geometry, layout, metrics, pipeline
from olaleaf.synth import generate

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
SAMPLES = os.path.join(ROOT, "data", "samples")
DIST = os.environ.get("OLALEAF_DIST", os.path.join(ROOT, "frontend", "dist"))
MAX_UPLOAD = 15 * 1024 * 1024

app = FastAPI(title="OlaLeaf – Palm-Leaf Manuscript Restoration API", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

_generated: dict[str, tuple] = {}   # id -> (image, gt), small in-memory cache


# ---------------------------------------------------------------- helpers
def encode(img: np.ndarray, fmt: str | None = None, max_w: int = 1800) -> str:
    """numpy image -> data URL. Grey/binary as PNG, colour as JPEG."""
    if img.shape[1] > max_w:
        s = max_w / img.shape[1]
        img = cv2.resize(img, (max_w, int(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
    if fmt is None:
        fmt = "png" if img.ndim == 2 else "jpg"
    bgr = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    params = [cv2.IMWRITE_JPEG_QUALITY, 88] if fmt == "jpg" else [cv2.IMWRITE_PNG_COMPRESSION, 3]
    ok, buf = cv2.imencode("." + fmt, bgr, params)
    mime = "image/png" if fmt == "png" else "image/jpeg"
    return f"data:{mime};base64," + base64.b64encode(buf).decode()


def decode_upload(data: bytes) -> np.ndarray:
    arr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if arr is None:
        raise HTTPException(400, "Could not read the image. Use JPG, PNG, BMP or TIFF.")
    return cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)


def sample_index():
    path = os.path.join(SAMPLES, "index.json")
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_sample(sid: str):
    if sid in _generated:
        return _generated[sid]
    for s in sample_index():
        if s["id"] == sid:
            img = cv2.cvtColor(cv2.imread(os.path.join(SAMPLES, s["image"])), cv2.COLOR_BGR2RGB)
            gt = None
            if s.get("gt"):
                gt = cv2.imread(os.path.join(SAMPLES, s["gt"]), cv2.IMREAD_GRAYSCALE) < 128
            return img, gt
    raise HTTPException(404, f"Unknown sample '{sid}'")


async def get_input(file: Optional[UploadFile], sample_id: Optional[str]):
    if file is not None:
        data = await file.read()
        if len(data) > MAX_UPLOAD:
            raise HTTPException(413, "Image larger than 15 MB")
        return decode_upload(data), None, file.filename
    if sample_id:
        img, gt = load_sample(sample_id)
        return img, gt, sample_id
    raise HTTPException(400, "Send an image file or a sample_id")


def parse_params(params: Optional[str]) -> pipeline.Params:
    try:
        d = json.loads(params) if params else {}
    except json.JSONDecodeError:
        raise HTTPException(400, "params must be JSON")
    P = pipeline.Params.from_dict(d)
    if P.method not in B.METHODS:
        raise HTTPException(400, f"method must be one of {B.METHODS}")
    P.window = int(np.clip(P.window, 7, 151)) | 1
    P.bg_size = int(np.clip(P.bg_size, 5, 101))
    return P


# ---------------------------------------------------------------- routes
@app.get("/api/health")
def health():
    return {"status": "ok", "service": "olaleaf", "version": app.version}


@app.get("/api/params")
def params():
    return {"defaults": asdict(pipeline.Params()),
            "choices": {"method": B.METHODS, "denoise": ["none", "gaussian", "median", "bilateral", "nlmeans"],
                        "fibre_mode": ["none", "auto", "band"], "inpaint": ["none", "telea", "ns"],
                        "channel": ["gray", "L", "red", "green", "blue", "min"]}}


@app.get("/api/samples")
def samples():
    return [{**s, "url": f"/api/samples/{s['id']}.png"} for s in sample_index()]


@app.get("/api/samples/{sid}.png")
def sample_image(sid: str):
    for s in sample_index():
        if s["id"] == sid:
            return FileResponse(os.path.join(SAMPLES, s["image"]), media_type="image/png")
    if sid in _generated:
        ok, buf = cv2.imencode(".png", cv2.cvtColor(_generated[sid][0], cv2.COLOR_RGB2BGR))
        from fastapi.responses import Response
        return Response(buf.tobytes(), media_type="image/png")
    raise HTTPException(404)


@app.post("/api/generate")
def make_leaf(severity: str = Form("medium"), seed: Optional[int] = Form(None)):
    if severity not in ("light", "medium", "heavy"):
        raise HTTPException(400, "severity must be light, medium or heavy")
    seed = int(seed) if seed is not None else int(np.random.default_rng().integers(1, 10 ** 6))
    L = generate(seed, severity)
    sid = f"gen-{severity}-{seed}-{uuid.uuid4().hex[:4]}"
    if len(_generated) > 40:
        _generated.pop(next(iter(_generated)))
    _generated[sid] = (L.image, L.gt)
    meta = {k: v for k, v in L.meta.items() if not isinstance(v, np.ndarray)}
    return {"id": sid, "title": f"Synthetic leaf ({severity}, seed {seed})", "severity": severity,
            "url": f"/api/samples/{sid}.png", "image": encode(L.image), "meta": meta, "has_gt": True}


@app.post("/api/process")
async def process(file: Optional[UploadFile] = File(None), sample_id: Optional[str] = Form(None),
                  params: Optional[str] = Form(None)):
    img, gt, name = await get_input(file, sample_id)
    P = parse_params(params)
    t0 = time.perf_counter()
    r = pipeline.run(img, P, gt)
    total = round((time.perf_counter() - t0) * 1000, 1)
    stages = []
    for st in r.stages:
        extra = {k: v for k, v in st.extra.items()}
        stages.append({"key": st.key, "title": st.title, "lecture": st.lecture,
                       "description": st.description, "image": encode(st.image), "extra": extra})
    lay = {k: v for k, v in r.layout.items() if k != "profile"}
    return JSONResponse({
        "name": name, "stages": stages, "timings_ms": r.timings, "total_ms": total,
        "info": r.info, "metrics": r.metrics, "has_gt": gt is not None,
        "layout": {"n_lines": lay["n_lines"], "n_words": lay["n_words"], "n_glyphs": lay["n_glyphs"],
                   "lines": [{"y0": l["y0"], "y1": l["y1"], "words": len(l["words"]),
                              "glyphs": len(l["glyphs"])} for l in lay["lines"]],
                   "profile": r.layout["profile"]},
    })


@app.post("/api/compare")
async def compare(file: Optional[UploadFile] = File(None), sample_id: Optional[str] = Form(None),
                  params: Optional[str] = Form(None)):
    """Run each binarisation method on the same pre-processed image (and on the raw image)."""
    img, gt, name = await get_input(file, sample_id)
    P = parse_params(params)
    base = pipeline.run(img, P, gt)
    gt_c = base.geometry.apply(gt) if gt is not None else None
    inner = cv2.erode(base.leaf.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    raw_gray = next(s.image for s in base.stages if s.key == "gray")
    out = []
    for m in B.METHODS:
        row = {"method": m}
        for label, src in (("raw", raw_gray), ("pipeline", base.enhanced)):
            b = layout.clean_binary(B.binarize(src, m, P.window, None, inner), P.min_area)
            row[label] = {"image": encode(np.where(b, 0, 255).astype(np.uint8)),
                          "metrics": metrics.binary_report(b, gt_c) if gt_c is not None else None}
        out.append(row)
    return {"name": name, "has_gt": gt is not None, "results": out}


@app.get("/api/benchmark")
def benchmark():
    path = os.path.join(HERE, "static_data", "benchmark.json")
    if not os.path.exists(path):
        raise HTTPException(404, "Run scripts/benchmark.py first")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------- front-end
if os.path.isdir(DIST):
    app.mount("/assets", StaticFiles(directory=os.path.join(DIST, "assets")), name="assets")

    @app.get("/{full_path:path}")
    def spa(full_path: str):
        target = os.path.join(DIST, full_path)
        if full_path and os.path.isfile(target):
            return FileResponse(target)
        return FileResponse(os.path.join(DIST, "index.html"))
