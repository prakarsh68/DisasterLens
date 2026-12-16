"""In-process dashboard backend: same interface and shapes as ApiClient, errors as ApiError. No real models."""

import io
from pathlib import Path

import pytest
from PIL import Image

from disasterlens.dashboard.client import ApiError
from disasterlens.dashboard.local import LocalClient, checkpoint_paths, missing_files
from disasterlens.utils.config import load_yaml

ROOT = Path(__file__).resolve().parents[1]


def _png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (32, 24), (10, 120, 90)).save(buf, format="PNG")
    return buf.getvalue()


class FakePredictor:
    def __init__(self, config_path, device=None):
        self.device, self.threshold = "cpu", 0.49
        self.priority_cfg = {"category_weight": {"a": 1.0}}
        self.calls = []

    def model_names(self):
        return {"model1": "m1", "model2a": "m2a", "model2b": "m2b"}

    def predict(self, img, image_id, with_gradcam=True):
        self.calls.append(("one", image_id, with_gradcam))
        return {"image_id": image_id, "priority": 50, "gradcam": {"humanitarian": "x"} if with_gradcam else None}

    def predict_batch(self, images, image_ids, with_gradcam=False):
        self.calls.append(("batch", list(image_ids), with_gradcam))
        res = [{"image_id": i, "priority": p} for i, p in zip(image_ids, [10, 90, 40], strict=False)]
        return {"results": res, "summary": {"total": len(res)}}


@pytest.fixture
def client(tmp_path):
    cfg = tmp_path / "pipeline.yaml"
    cfg.write_text("api: {max_file_mb: 1}\n", encoding="utf-8")
    return LocalClient(cfg, predictor_factory=FakePredictor)


def test_local_client_matches_api_shapes(client):
    assert client.health() == {"status": "ok", "device": "cpu",
                               "models": {"model1": "m1", "model2a": "m2a", "model2b": "m2b"}}
    assert client.priority_config() == {"category_weight": {"a": 1.0}, "informative_threshold": 0.49}
    one = client.predict("dir/photo.jpg", _png())
    assert one["image_id"] == "photo" and one["gradcam"]
    out = client.predict_batch([("a.png", _png()), ("b.png", _png()), ("c.png", _png())])
    assert [r["image_id"] for r in out["results"]] == ["b", "c", "a"]  # sorted by priority like the API
    assert client.predictor.calls[-1] == ("batch", ["a", "b", "c"], False)  # no Grad-CAM in batches


def test_local_client_errors_are_api_errors(client, tmp_path):
    with pytest.raises(ApiError, match="not a readable image"):
        client.predict("bad.jpg", b"not an image")
    with pytest.raises(ApiError, match="larger than 1 MB"):
        client.predict("big.png", b"0" * (2 * 2**20))

    def broken(*a, **k):
        raise FileNotFoundError("best.pt")
    with pytest.raises(ApiError, match="could not load the models"):
        LocalClient(tmp_path / "pipeline.yaml", predictor_factory=broken)


def test_missing_files_and_checkpoint_paths(tmp_path):
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "a.pt").write_bytes(b"x")
    assert missing_files(tmp_path, ["models/a.pt", "models/b.pt"]) == ["models/b.pt"]
    cfg = {"model1": "m1.pt", "model2a": "m2a.pt", "model2b": None, "other": "x"}
    assert checkpoint_paths(cfg) == ["m1.pt", "m2a.pt"]


def test_model_repo_is_configured_once():
    dash = load_yaml(ROOT / "configs" / "dashboard.yaml")
    deploy = load_yaml(ROOT / "configs" / "deploy.yaml")
    assert dash["backend"] in ("api", "local")
    assert dash["local_backend"]["models_repo"] == deploy["models_repo"]
    pipeline = load_yaml(ROOT / dash["local_backend"]["pipeline_config"])
    assert len(checkpoint_paths(pipeline)) == 3
    reqs = (ROOT / "cloud" / "requirements.txt").read_text(encoding="utf-8")
    assert "+cpu" in reqs and "huggingface_hub" in reqs and "download.pytorch.org/whl/cpu" in reqs
