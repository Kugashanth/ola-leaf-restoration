import io
import json

import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health():
    assert client.get("/api/health").json()["status"] == "ok"


def test_samples_and_process():
    samples = client.get("/api/samples").json()
    assert len(samples) >= 1
    r = client.post("/api/process", data={"sample_id": samples[0]["id"], "params": json.dumps({"method": "otsu"})})
    assert r.status_code == 200
    body = r.json()
    assert body["has_gt"] and body["metrics"]["F-measure"] > 0
    assert body["stages"][0]["image"].startswith("data:image")


def test_upload():
    img = np.full((120, 400, 3), (200, 170, 110), np.uint8)
    cv2.putText(img, "TEST", (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 2, (40, 30, 20), 4)
    ok, buf = cv2.imencode(".png", img)
    r = client.post("/api/process", files={"file": ("x.png", io.BytesIO(buf.tobytes()), "image/png")})
    assert r.status_code == 200 and not r.json()["has_gt"]


def test_bad_method():
    s = client.get("/api/samples").json()[0]["id"]
    r = client.post("/api/process", data={"sample_id": s, "params": json.dumps({"method": "magic"})})
    assert r.status_code == 400


def test_generate_and_compare():
    g = client.post("/api/generate", data={"severity": "light", "seed": "5"}).json()
    r = client.post("/api/compare", data={"sample_id": g["id"]})
    assert r.status_code == 200 and len(r.json()["results"]) == 6
