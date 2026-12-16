"""FastAPI backend for the DisasterLens triage pipeline (M5).

    uvicorn disasterlens.api.main:app --reload --port 8000

The pipeline config comes from the env var DISASTERLENS_PIPELINE (default configs/pipeline.yaml;
DISASTERLENS_DEVICE=cpu forces CPU);
its `api` block sets the upload limits and CORS origins. The Predictor is created once at startup.
Endpoints: GET /health, POST /predict, POST /predict/batch, GET /config/priority.
"""

from __future__ import annotations

import os
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError

from disasterlens.api.schemas import (
    BatchResponse,
    ErrorResponse,
    HealthResponse,
    PredictionResult,
    PriorityConfigResponse,
)
from disasterlens.pipeline.predict import Predictor, load_image
from disasterlens.utils.config import load_yaml

ENV_VAR = "DISASTERLENS_PIPELINE"
DEVICE_ENV_VAR = "DISASTERLENS_DEVICE"  # optional override: cpu | cuda | auto
DEFAULT_CONFIG = "configs/pipeline.yaml"
DEFAULT_API = {"max_file_mb": 10, "max_batch_files": 50, "cors_origins": ["http://localhost:8501"]}
ERRORS = {413: {"model": ErrorResponse}, 415: {"model": ErrorResponse},
          503: {"model": ErrorResponse}}


def api_settings(config_path: str | Path) -> dict:
    """The `api` block of the pipeline config, with defaults for missing keys (or a missing file;
    startup then fails with the real error when the Predictor loads)."""
    path = Path(config_path)
    return {**DEFAULT_API, **((load_yaml(path).get("api") or {}) if path.exists() else {})}


def read_upload(upload: UploadFile, max_bytes: int) -> bytes:
    """Read an upload, refusing files larger than `max_bytes` (413) without reading them whole."""
    data = upload.file.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise HTTPException(413, f"{upload.filename or 'file'}: larger than "
                                 f"{max_bytes / 2**20:g} MB")
    return data


def decode_image(upload: UploadFile, data: bytes) -> Image.Image:
    """Decode upload bytes as an image; anything PIL cannot open is a 415."""
    try:
        return load_image(data)
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError) as e:
        raise HTTPException(415, f"{upload.filename or 'file'}: not a supported image "
                                 f"({type(e).__name__})") from e


def image_id_for(upload: UploadFile, index: int = 0) -> str:
    """Result id: the uploaded file name without extension (fallback image_<index>)."""
    return Path(upload.filename).stem if upload.filename else f"image_{index}"


def create_app(config_path: str | Path | None = None, predictor: Predictor | None = None) -> FastAPI:
    """Build the app. `predictor` (tests) skips loading models from the config at startup."""
    config_path = Path(config_path or os.environ.get(ENV_VAR, DEFAULT_CONFIG))
    settings = api_settings(config_path)
    max_bytes = int(float(settings["max_file_mb"]) * 2**20)
    max_files = int(settings["max_batch_files"])
    lock = threading.Lock()  # one inference at a time: Grad-CAM registers hooks on shared models

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.predictor = predictor or Predictor(config_path, os.environ.get(DEVICE_ENV_VAR))
        yield

    app = FastAPI(title="DisasterLens API", version="0.5.0", lifespan=lifespan,
                  description="Triage of disaster images: informative filter, humanitarian "
                              "category, damage severity, priority score and Grad-CAM.")
    app.add_middleware(CORSMiddleware, allow_origins=list(settings["cors_origins"]),
                       allow_methods=["GET", "POST"], allow_headers=["*"])

    def get_predictor(request: Request) -> Predictor:
        pred = getattr(request.app.state, "predictor", None)
        if pred is None:
            raise HTTPException(503, "models not loaded")
        return pred

    @app.get("/health", response_model=HealthResponse, responses=ERRORS)
    def health(request: Request) -> dict:
        """Service status, device and loaded model run names."""
        pred = get_predictor(request)
        return {"status": "ok", "device": str(pred.device), "models": pred.model_names()}

    @app.post("/predict", response_model=PredictionResult, responses=ERRORS)
    def predict(request: Request, file: Annotated[UploadFile, File()],
                gradcam: Annotated[bool, Query(description="include Grad-CAM overlays")] = True
                ) -> dict:
        """Triage one image (multipart field `file`)."""
        pred = get_predictor(request)
        img = decode_image(file, read_upload(file, max_bytes))
        with lock:
            return pred.predict(img, image_id_for(file), with_gradcam=gradcam)

    @app.post("/predict/batch", response_model=BatchResponse, responses=ERRORS)
    def predict_batch(request: Request, files: Annotated[list[UploadFile], File()],
                      gradcam: Annotated[bool, Query(description="include Grad-CAM overlays")] = False
                      ) -> dict:
        """Triage up to `max_batch_files` images (multipart field `files`), sorted by priority."""
        pred = get_predictor(request)
        if len(files) > max_files:
            raise HTTPException(413, f"{len(files)} files; at most {max_files} per batch")
        images = [decode_image(f, read_upload(f, max_bytes)) for f in files]
        ids = [image_id_for(f, i) for i, f in enumerate(files)]
        with lock:
            return pred.predict_batch(images, ids, with_gradcam=gradcam)

    @app.get("/config/priority", response_model=PriorityConfigResponse, responses=ERRORS)
    def priority_config(request: Request) -> dict:
        """Priority weights and review thresholds currently in use."""
        pred = get_predictor(request)
        return {**pred.priority_cfg, "informative_threshold": pred.threshold}

    return app


app = create_app()
