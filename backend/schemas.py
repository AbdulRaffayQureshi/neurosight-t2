"""Strict Pydantic v2 response models for the NeuroSight-T2 REST contract (PROJECT_MEMORY §4A-B)."""
from __future__ import annotations

from typing import Any, ClassVar, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field, model_serializer


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class HealthResponse(_Strict):
    status: Literal["ok"] = "ok"
    model_loaded: bool
    backbone: Optional[str] = Field(
        default=None,
        description="Backbone from preprocessing_config.json, or the ensemble name (e.g. ensemble_resnet50_densenet121).",
    )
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

    # --- optional, ensemble-only extensions. Single-backbone responses omit these keys entirely, so the
    # --- wire format of resnet18/resnet50/densenet121 serving is byte-for-byte unchanged.
    serving_mode: Optional[Literal["single", "ensemble"]] = None
    ensemble_members: Optional[List[str]] = Field(default=None, description="Member backbones, manifest order.")
    member_probabilities: Optional[Dict[str, ClassProbabilities]] = Field(
        default=None, description="Per-member softmax; `probabilities` is their mean (soft vote)."
    )
    heatmap_source: Optional[Literal["single_model", "member_mean"]] = Field(
        default=None, description="`member_mean` = Grad-CAM averaged across ensemble members."
    )

    OMIT_WHEN_NONE: ClassVar[Tuple[str, ...]] = (
        "serving_mode",
        "ensemble_members",
        "member_probabilities",
        "heatmap_source",
    )

    @model_serializer(mode="wrap")
    def _omit_unset_extensions(self, handler: Any) -> Any:
        data = handler(self)
        if isinstance(data, dict):
            for key in self.OMIT_WHEN_NONE:
                if data.get(key) is None:
                    data.pop(key, None)
        return data


class ErrorResponse(_Strict):
    detail: str