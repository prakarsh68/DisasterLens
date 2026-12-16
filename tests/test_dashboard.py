"""M6 tests: dashboard client (against the real API app with tiny models), view helpers, face blur
and the Streamlit page's API-down state. CPU only, no real data."""

import hashlib
import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

pytest.importorskip("fastapi")
pytest.importorskip("pytorch_grad_cam")
from fastapi.testclient import TestClient

from disasterlens.api.main import create_app
from disasterlens.dashboard.client import ApiClient, ApiError, merge_summaries, unique_names
from disasterlens.dashboard.views import (
    band_range,
    blur_boxes,
    data_uri,
    detect_faces,
    ensure_face_model,
    filter_results,
    funnel,
    group_by_band,
    priority_band,
    results_frame,
    scale_boxes,
    thumbnail_bytes,
    visible_rows,
)
from tests.test_pipeline import _pipeline_cfg

FACE_CFG = {"detector": "haar", "cascade": "haarcascade_frontalface_default.xml", "scale_factor": 1.1,
            "min_neighbors": 5, "min_size_frac": 0.03, "pad_frac": 0.15, "blur_radius_frac": 0.25}


def _png(color=(120, 30, 200), size=(80, 60)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


class _Adapter:
    """requests.Session look-alike that forwards to a FastAPI TestClient."""

    def __init__(self, tc: TestClient) -> None:
        self.tc = tc

    def request(self, method, url, timeout=None, params=None, files=None):
        path = url.split("://", 1)[-1].split("/", 1)[-1]
        if isinstance(files, dict):
            files = list(files.items())
        files = [(k, (n, d, "application/octet-stream")) for k, (n, d) in files] if files else None
        return self.tc.request(method, "/" + path, params=params, files=files)


@pytest.fixture
def api(tmp_path):
    with TestClient(create_app(_pipeline_cfg(tmp_path, [3.0, -3.0]))) as tc:
        yield ApiClient("http://testserver", session=_Adapter(tc))


def test_client_endpoints_and_chunking(api):
    assert api.health()["status"] == "ok"
    assert "category_weight" in api.priority_config()
    one = api.predict("a.png", _png(), gradcam=True)
    assert one["image_id"] == "a" and one["gradcam"]["humanitarian"]
    files = [(n, _png((30 * i, 90, 120))) for i, n in enumerate(unique_names(["x.png"] * 5))]
    out = api.predict_batch(files, chunk=2)  # 3 API calls, merged
    assert len(out["results"]) == 5 and out["summary"]["total"] == 5
    assert sorted(r["image_id"] for r in out["results"]) == ["x", "x__2", "x__3", "x__4", "x__5"]
    pr = [r["priority"] for r in out["results"]]
    assert pr == sorted(pr, reverse=True)


def test_client_errors(api):
    with pytest.raises(ApiError, match="415"):
        api.predict("notes.txt", b"not an image")
    with pytest.raises(ApiError, match="cannot reach"):
        ApiClient("http://127.0.0.1:9", {"health": 0.5}).health()


def test_merge_summaries():
    s = merge_summaries([
        {"total": 2, "informative": 1, "not_informative": 1, "needs_review": 0,
         "by_category": {"affected_people": 1}, "by_severity": {}},
        {"total": 3, "informative": 3, "not_informative": 0, "needs_review": 2,
         "by_category": {"affected_people": 1, "infrastructure_damage": 2},
         "by_severity": {"severe_damage": 2}}])
    assert s == {"total": 5, "informative": 4, "not_informative": 1, "needs_review": 2,
                 "by_category": {"affected_people": 2, "infrastructure_damage": 2},
                 "by_severity": {"severe_damage": 2}}


def _r(iid, cat=None, sev=None, priority=0, review=False):
    hum = {"label": cat, "confidence": 0.8, "probs": {cat: 0.8}} if cat else None
    sv = {"label": sev, "confidence": 0.7, "probs": {sev: 0.7}, "score": 0.9} if sev else None
    return {"image_id": iid, "informative": {"label": "informative" if cat else "not_informative",
                                             "confidence": 0.9},
            "humanitarian": hum, "severity": sv, "priority": priority, "needs_review": review,
            "gradcam": None}


RESULTS = [_r("a", "affected_people", "mild_damage", 80, True),
           _r("b", "infrastructure_damage", "severe_damage", 70),
           _r("c", "infrastructure_damage", "little_or_no_damage", 30),
           _r("d")]


def test_filter_results():
    ids = lambda rs: [r["image_id"] for r in rs]
    assert ids(filter_results(RESULTS)) == ["a", "b", "c", "d"]
    assert ids(filter_results(RESULTS, show_non_informative=False)) == ["a", "b", "c"]
    assert ids(filter_results(RESULTS, categories=["infrastructure_damage"])) == ["b", "c", "d"]
    # severity filter only restricts severity categories ("a" is affected_people -> passes)
    assert ids(filter_results(RESULTS, severities=["severe_damage"])) == ["a", "b", "d"]
    assert ids(filter_results(RESULTS, min_priority=50)) == ["a", "b"]


def test_funnel_and_frame():
    f = funnel(RESULTS, ["infrastructure_damage"])
    assert f == {"uploaded": 4, "informative": 3, "severe": 1, "needs_review": 1}
    df = results_frame(RESULTS)
    assert list(df["image_id"]) == ["a", "b", "c", "d"] and pd.isna(df.loc[3, "category"])
    assert {"priority", "severity_score", "p_affected_people"} <= set(df.columns)


def test_blur_and_thumbnail():
    rng = np.random.default_rng(0)
    img = Image.fromarray(rng.integers(0, 255, (100, 200, 3), dtype=np.uint8))
    out = blur_boxes(img, [(50, 20, 40, 40)], FACE_CFG)
    a, b = np.asarray(img).astype(int), np.asarray(out).astype(int)
    assert np.abs(a[25:55, 55:85] - b[25:55, 55:85]).mean() > 20  # inside the box: changed
    assert (a[:, 150:] == b[:, 150:]).all()                        # far outside: untouched
    assert scale_boxes([(10, 20, 30, 40)], (200, 100), (100, 50)) == [(5, 10, 15, 20)]
    t = Image.open(io.BytesIO(thumbnail_bytes(_png(size=(800, 400)), 320, True, FACE_CFG)))
    assert t.size == (320, 160)
    jpg = thumbnail_bytes(_png(size=(800, 400)), 320, False, FACE_CFG, "JPEG", 80)
    assert jpg[:3] == b"\xff\xd8\xff" and Image.open(io.BytesIO(jpg)).size == (320, 160)
    assert data_uri(b"ab", "image/jpeg") == "data:image/jpeg;base64,YWI="


def test_streamlit_page_shows_api_down(monkeypatch):
    from streamlit.testing.v1 import AppTest

    root = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(root)  # the page loads configs/dashboard.yaml relative to the project root
    monkeypatch.setenv("API_URL", "http://127.0.0.1:9")
    at = AppTest.from_file(str(root / "app" / "streamlit_app.py"), default_timeout=60).run()
    assert not at.exception
    assert any("not reachable" in e.value for e in at.error)
    assert any("uvicorn" in c.value for c in at.code)


def test_ensure_face_model_download_and_checksum(tmp_path):
    src = tmp_path / "src.onnx"
    src.write_bytes(b"fake model bytes")
    good = hashlib.sha256(b"fake model bytes").hexdigest()
    cfg = {"model_path": str(tmp_path / "m" / "face.onnx"), "model_url": src.as_uri(),
           "model_sha256": good}
    path = ensure_face_model(cfg)
    assert path.read_bytes() == b"fake model bytes"
    assert ensure_face_model(cfg) == path  # already there: no download
    with pytest.raises(RuntimeError, match="SHA-256"):
        ensure_face_model({**cfg, "model_sha256": "0" * 64})
    assert not path.exists()  # a file that fails the check is deleted


def test_detect_faces_unknown_detector():
    with pytest.raises(ValueError, match="detector"):
        detect_faces(Image.new("RGB", (40, 40)), {"detector": "magic"})


YUNET = Path("models/face/face_detection_yunet_2023mar.onnx")


@pytest.mark.skipif(not YUNET.exists(), reason="YuNet model not downloaded (dashboard fetches it)")
def test_yunet_no_faces_on_flat_image():
    cfg = {"detector": "yunet", "model_path": str(YUNET), "model_url": "unused",
           "score_threshold": 0.6, "nms_threshold": 0.3, "max_input_px": 640}
    assert detect_faces(Image.new("RGB", (900, 500), (90, 140, 60)), cfg) == []


def test_visible_rows_paging():
    assert visible_rows(23, None, 10) == 10      # first page
    assert visible_rows(23, 20, 10) == 20        # after one "Show more"
    assert visible_rows(23, 30, 10) == 23        # never past the end
    assert visible_rows(4, None, 10) == 4 and visible_rows(0, None, 10) == 0


BANDS = [{"min": 70, "label": "Critical"}, {"min": 40, "label": "High"}, {"min": 0, "label": "Routine"}]


def test_priority_bands():
    assert [priority_band(p, BANDS) for p in (100, 70, 69.9, 40, 39, 0)] == [0, 0, 1, 1, 2, 2]
    assert priority_band(-5, BANDS) == 2  # below every min: the last band
    rows = [{"id": i, "priority": p} for i, p in enumerate([95, 30, 72, 10, 50])]
    groups = group_by_band(rows, BANDS)
    assert [(i, [r["id"] for r in g]) for i, g in groups] == [(0, [0, 2]), (1, [4]), (2, [1, 3])]
    assert group_by_band(rows[:1], BANDS) == [(0, rows[:1])]  # empty bands are left out
    assert [band_range(BANDS, i) for i in range(3)] == [(70, 100), (40, 69), (0, 39)]
