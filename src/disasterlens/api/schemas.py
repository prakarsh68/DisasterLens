"""Pydantic models mirroring the pipeline output contract (docs/PROJECT_SPEC.md, M4/M5).

Field order matches the contract, so JSON responses keep the documented key order.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class InformativeResult(BaseModel):
    """Model 1 decision; confidence is the probability of the returned label."""

    label: str
    confidence: float = Field(ge=0, le=1)


class HeadResult(BaseModel):
    """Top label of a stage-2 model with its full probability distribution."""

    label: str
    confidence: float = Field(ge=0, le=1)
    probs: dict[str, float]


class SeverityResult(HeadResult):
    """Model 2B result plus the expected severity score (0 = no damage, 1 = severe)."""

    score: float = Field(ge=0, le=1)


class GradCamResult(BaseModel):
    """Base64-encoded PNG overlays for the predicted class of each stage-2 model."""

    humanitarian: str | None = None
    severity: str | None = None


class PredictionResult(BaseModel):
    """One image's triage result. Stage-2 fields are null when the image is not informative."""

    image_id: str
    informative: InformativeResult
    humanitarian: HeadResult | None
    severity: SeverityResult | None
    priority: int = Field(ge=0, le=100)
    needs_review: bool
    gradcam: GradCamResult | None


class BatchSummary(BaseModel):
    """Counts over a batch; `by_severity` covers only images whose category uses severity."""

    total: int
    informative: int
    not_informative: int
    by_category: dict[str, int]
    by_severity: dict[str, int]
    needs_review: int


class BatchResponse(BaseModel):
    """Batch results sorted by priority (highest first) plus a summary."""

    results: list[PredictionResult]
    summary: BatchSummary


class HealthResponse(BaseModel):
    """Service status, inference device and the run name of each loaded model."""

    status: str
    device: str
    models: dict[str, str | None]


class ReviewThresholds(BaseModel):
    """An image needs human review if any of these checks fails."""

    min_p_informative: float
    min_conf_2a: float
    min_conf_2b: float


class PriorityConfigResponse(BaseModel):
    """Priority weights and review thresholds currently in use."""

    category_weight: dict[str, float]
    severity_value: dict[str, float]
    severity_floor: float
    severity_categories: list[str]
    review: ReviewThresholds
    informative_threshold: float


class ErrorResponse(BaseModel):
    """JSON error body."""

    detail: str
