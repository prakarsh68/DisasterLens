"""M5 API tests: every endpoint via TestClient on tiny untrained resnet18 checkpoints (CPU)."""

import io

import pytest
import yaml
from PIL import Image

pytest.importorskip("fastapi")
pytest.importorskip("pytorch_grad_cam")
from fastapi.testclient import TestClient

from disasterlens.api.main import create_app
from disasterlens.api.schemas import PredictionResult
from tests.test_pipeline import _decode_png, _img, _pipeline_cfg

KEYS = ["image_id", "informative", "humanitarian", "severity", "priority", "needs_review", "gradcam"]


def _png(color=(120, 30, 200), size=(80, 60), fmt="PNG") -> bytes:
    buf = io.BytesIO()
    _img(color, size).save(buf, format=fmt)
    return buf.getvalue()


def _client(tmp_path, inf_bias=(3.0, -3.0), api: dict | None = None) -> TestClient:
    cfg_path = _pipeline_cfg(tmp_path, list(inf_bias))
    if api:
        cfg = yaml.safe_load(cfg_path.read_text())
        cfg["api"] = api
        cfg_path.write_text(yaml.safe_dump(cfg))
    return TestClient(create_app(cfg_path))


@pytest.fixture
def client(tmp_path):
    with _client(tmp_path, api={"max_file_mb": 0.05, "max_batch_files": 3,
                                "cors_origins": ["http://localhost:8501"]}) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["device"] == "cpu"
    assert set(body["models"]) == {"model1", "model2a", "model2b"}


def test_predict_contract_with_gradcam(client):
    r = client.post("/predict", files={"file": ("flood_01.png", _png(), "image/png")})
    assert r.status_code == 200
    body = r.json()
    assert list(body) == KEYS
    PredictionResult.model_validate(body)
    assert body["image_id"] == "flood_01" and body["informative"]["label"] == "informative"
    assert 0 <= body["priority"] <= 100 and "score" in body["severity"]
    assert _decode_png(body["gradcam"]["humanitarian"]).size == (80, 60)
    assert _decode_png(body["gradcam"]["severity"]).size == (80, 60)
    r = client.post("/predict?gradcam=false", files={"file": ("a.jpg", _png(fmt="JPEG"), "image/jpeg")})
    assert r.status_code == 200 and r.json()["gradcam"] is None


def test_predict_not_informative_nulls(tmp_path):
    with _client(tmp_path, inf_bias=(-3.0, 3.0)) as c:
        body = c.post("/predict", files={"file": ("x.png", _png(), "image/png")}).json()
    assert body["informative"]["label"] == "not_informative"
    assert body["humanitarian"] is None and body["severity"] is None and body["gradcam"] is None
    assert body["priority"] == 0


def test_predict_rejects_non_image_and_large_file(client):
    r = client.post("/predict", files={"file": ("notes.txt", b"hello, not an image", "text/plain")})
    assert r.status_code == 415 and "notes.txt" in r.json()["detail"]
    big = _png(size=(600, 600), fmt="BMP")  # ~1 MB > 0.05 MB limit
    r = client.post("/predict", files={"file": ("big.bmp", big, "image/bmp")})
    assert r.status_code == 413 and "MB" in r.json()["detail"]


def test_batch_sorted_with_summary(client):
    files = [("files", (f"img{i}.png", _png((40 * i, 80, 200 - 40 * i)), "image/png")) for i in range(3)]
    r = client.post("/predict/batch", files=files)
    assert r.status_code == 200
    body = r.json()
    pr = [x["priority"] for x in body["results"]]
    assert pr == sorted(pr, reverse=True)
    assert {x["image_id"] for x in body["results"]} == {"img0", "img1", "img2"}
    assert all(x["gradcam"] is None for x in body["results"])  # off by default
    s = body["summary"]
    assert s["total"] == 3 and s["informative"] + s["not_informative"] == 3
    assert sum(s["by_category"].values()) == s["informative"]

    r = client.post("/predict/batch?gradcam=true", files=files[:1])
    assert r.json()["results"][0]["gradcam"]["humanitarian"]


def test_batch_limits(client):
    files = [("files", (f"i{i}.png", _png(), "image/png")) for i in range(4)]
    r = client.post("/predict/batch", files=files)
    assert r.status_code == 413 and "at most 3" in r.json()["detail"]
    bad = [("files", ("ok.png", _png(), "image/png")), ("files", ("bad.png", b"\x89PNG broken", "image/png"))]
    r = client.post("/predict/batch", files=bad)
    assert r.status_code == 415 and "bad.png" in r.json()["detail"]


def test_config_priority(client):
    r = client.get("/config/priority")
    assert r.status_code == 200
    body = r.json()
    assert body["category_weight"]["affected_people"] == 1.0
    assert set(body["review"]) == {"min_p_informative", "min_conf_2a", "min_conf_2b"}
    assert body["informative_threshold"] == 0.5


def test_cors_allows_streamlit(client):
    r = client.options("/health", headers={"Origin": "http://localhost:8501",
                                           "Access-Control-Request-Method": "GET"})
    assert r.headers.get("access-control-allow-origin") == "http://localhost:8501"
    r = client.options("/health", headers={"Origin": "http://evil.example",
                                           "Access-Control-Request-Method": "GET"})
    assert "access-control-allow-origin" not in r.headers


def test_transparent_png_is_accepted(client):
    buf = io.BytesIO()
    Image.new("RGBA", (50, 40), (10, 200, 10, 0)).save(buf, format="PNG")
    r = client.post("/predict", files={"file": ("t.png", buf.getvalue(), "image/png")})
    assert r.status_code == 200
