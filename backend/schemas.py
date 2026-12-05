"""Strict Pydantic v2 response models for the NeuroSight-T2 REST contract (PROJECT_MEMORY §4A-B)."""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class HealthResponse(_Strict):
    status: Literal["ok"] = "ok"
    model_loaded: bool
    backbone: Optional[str] = Field(default=None, description="Backbone from preprocessing_config.json")
    device: str


class ClassProbabilities(_Strict):
    CN: float = Field(ge=0.0, le=1.0)
    MCI: float = Field(ge=0.0, le=1.0)
    AD: float = Field(ge=0.0, le=1.0)


class PredictResponse(_Strict):
    predicted_class: Literal["CN", "MCI", "AD"]
    confidence: float = Field(ge=0.0, le=1.0)
    probabilities: ClassProbabilities
    slice_index_used: int = Field(ge=0)
    total_slices: int = Field(ge=1)
    original_slice_b64: str
    heatmap_only_b64: str
    gradcam_overlay_b64: str
    inference_ms: float = Field(ge=0.0)
    model_version: str


class ErrorResponse(_Strict):
    detail: str