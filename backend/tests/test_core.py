import numpy as np
import pytest

from olaleaf import binarize as B
from olaleaf import damage, enhance, fourier, geometry, layout, metrics, pipeline
from olaleaf.synth import generate


@pytest.fixture(scope="module")
def leaf():
    return generate(7, "medium")


def test_synth_shapes(leaf):
    assert leaf.image.dtype == np.uint8 and leaf.image.ndim == 3
    assert leaf.gt.shape == leaf.image.shape[:2]
    assert 0.005 < leaf.gt.mean() < 0.1


def test_otsu_bimodal():
    img = np.concatenate([np.full(500, 40), np.full(500, 200)]).astype(np.uint8).reshape(20, 50)
    t = B.otsu_threshold(img)
    assert 40 <= t < 200


def test_otsu_matches_opencv_and_iterative_separates():
    rng = np.random.default_rng(0)
    img = np.clip(np.concatenate([rng.normal(60, 10, 3000), rng.normal(180, 10, 3000)]), 0, 255)
    img = img.astype(np.uint8).reshape(60, 100)
    import cv2
    assert B.otsu_threshold(img) == int(cv2.threshold(img, 0, 255, cv2.THRESH_OTSU)[0])
    for t in (B.otsu_threshold(img), B.iterative_threshold(img)):
        assert 85 <= t <= 155        # both fall in the gap between the two classes


@pytest.mark.parametrize("m", B.METHODS)
def test_methods_return_bool(m, leaf):
    g = enhance.to_gray(leaf.image)
    out = B.binarize(g, m, 25)
    assert out.dtype == bool and out.shape == g.shape


def test_deskew_recovers_angle():
    L = generate(3, "light", skew=3.0)
    _, _, geom, _ = geometry.straighten(L.image)
    assert abs(geom.angle + 3.0) < 0.6


def test_fill_holes():
    m = np.zeros((20, 20), bool); m[2:18, 2:18] = True; m[8:12, 8:12] = False
    assert geometry.fill_holes(m)[10, 10]


def test_vein_period_detected():
    L = generate(5, "light")
    crop, leafm, g, _ = geometry.straighten(L.image)
    norm, _ = enhance.normalize_illumination(enhance.fill_outside(enhance.to_gray(crop), leafm))
    v = fourier.vein_frequency(norm)
    assert v is not None and abs(v[1] - L.meta["fibre_period_px"]) < 0.6


def test_lowpass_highpass_complement():
    H = fourier.lowpass((32, 32), 5, "butterworth")
    assert np.allclose(H + fourier.highpass((32, 32), 5, "butterworth"), 1)


def test_metrics_perfect():
    gt = np.zeros((40, 40), bool); gt[10:20, 10:30] = True
    r = metrics.binary_report(gt, gt)
    assert r["F-measure"] == 100 and r["DRD"] == 0


def test_drd_positive():
    gt = np.zeros((40, 40), bool); gt[10:20, 10:30] = True
    pred = gt.copy(); pred[25, 25] = True
    assert metrics.drd(pred, gt) > 0


def test_equalize_spreads_histogram():
    img = np.random.default_rng(1).integers(100, 140, (50, 50)).astype(np.uint8)
    eq = enhance.equalize(img)
    assert eq.max() - eq.min() > 200


def test_line_segmentation_counts():
    b = np.zeros((200, 400), bool)
    for y in (30, 80, 130):
        for x in range(20, 380, 30):
            b[y:y + 20, x:x + 15] = True
    lay = layout.analyse(b)
    assert lay["n_lines"] == 3


def test_pipeline_end_to_end(leaf):
    r = pipeline.run(leaf.image, {}, leaf.gt)
    assert r.metrics["F-measure"] > 60
    assert r.layout["n_lines"] == leaf.meta["lines"]
    keys = [s.key for s in r.stages]
    for k in ("original", "deskew", "spectrum", "binary", "layout", "reading"):
        assert k in keys


def test_crack_detection(leaf):
    crop, leafm, g, _ = geometry.straighten(leaf.image)
    norm, _ = enhance.normalize_illumination(enhance.fill_outside(enhance.to_gray(crop), leafm))
    norm[~leafm] = 255
    det = damage.detect_cracks(norm, leafm)
    cm = g.apply(leaf.meta["crack_mask"])
    assert (det & cm).sum() / max(cm.sum(), 1) > 0.5
