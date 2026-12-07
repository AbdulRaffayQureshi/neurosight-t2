"""InferenceService: single-load model(s) + Grad-CAM engine with a thread-safe predict path.

Serving mode is selected by MODEL_WEIGHTS_PATH (no new env key):
  * `*.pt`   -> single backbone (resnet18 / resnet50 / densenet121); checkpoint backbone must equal
                preprocessing_config.json `model_backbone` (use `preprocessing_config.<backbone>.json` when hot-swapping).
  * `*.json` -> soft-voting ensemble described by `ensemble_manifest.json`; `model_backbone` of the preprocessing config
                must be one of the members.
A missing weights/manifest file degrades gracefully (model_loaded=False); every other problem fails fast at load().
"""
from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol, Tuple

import numpy as np
import torch
from torch import nn

from backend.schemas import ClassProbabilities, PredictResponse
from shared.gradcam_utils import (
    EnsembleGradCamEngine,
    GradCamEngine,
    ensemble_name,
    ensemble_probabilities,
    load_checkpoint,
    load_ensemble,
    predict_probabilities,
    rgb_to_base64_png,
)
from shared.preprocessing import PreprocessConfig, preprocess

logger = logging.getLogger("neurosight.inference")

CLASS_LABELS = ("CN", "MCI", "AD")


class ModelNotLoadedError(RuntimeError):
    """Raised by predict() when no checkpoint is loaded (mapped to HTTP 503)."""


class _CamEngine(Protocol):
    def __call__(
        self, tensor: torch.Tensor, display_rgb: np.ndarray, target_class: int
    ) -> Tuple[np.ndarray, np.ndarray]: ...

    def close(self) -> None: ...


def _probs_model(p: np.ndarray) -> ClassProbabilities:
    return ClassProbabilities(CN=float(p[0]), MCI=float(p[1]), AD=float(p[2]))


class InferenceService:
    def __init__(
        self,
        preprocess_config_path: Path,
        model_weights_path: Path,
        device: Optional[str] = None,
    ) -> None:
        self._config_path = Path(preprocess_config_path)
        self._weights_path = Path(model_weights_path)
        self._device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self._lock = threading.Lock()
        self._cfg: Optional[PreprocessConfig] = None
        self._model: Optional[nn.Module] = None  # single model, or the first ensemble member
        self._engine: Optional[_CamEngine] = None
        self._meta: Dict[str, Any] = {}
        self._members: List[Tuple[str, nn.Module]] = []  # [(backbone, model)]; len > 1 only in ensemble mode
        self._ensemble: Optional[str] = None  # ensemble name when serving the ensemble

    # ------------------------------------------------------------------ state
    @property
    def model_loaded(self) -> bool:
        return self._model is not None and self._engine is not None and self._cfg is not None

    @property
    def serving_mode(self) -> str:
        return "ensemble" if self._ensemble is not None else "single"

    @property
    def member_names(self) -> List[str]:
        return [name for name, _ in self._members]

    @property
    def backbone(self) -> Optional[str]:
        if self._ensemble is not None:
            return self._ensemble
        return self._cfg.model_backbone if self._cfg is not None else None

    @property
    def device_name(self) -> str:
        return self._device.type

    @property
    def model_version(self) -> str:
        meta_version = self._meta.get("model_version")
        if isinstance(meta_version, str) and meta_version:
            return meta_version
        return f"{self.backbone}-t2-v1"

    # -------------------------------------------------------------- lifecycle
    def _is_ensemble_path(self) -> bool:
        return self._weights_path.suffix.lower() == ".json"

    def load(self) -> None:
        """Startup recipe. Config errors / CheckpointError propagate (fail-fast).
        A missing weights/manifest file degrades gracefully to model_loaded=False."""
        self.close()
        cfg = PreprocessConfig.from_json(self._config_path)
        self._cfg = cfg

        if not self._weights_path.is_file():
            logger.warning(
                "Model weights not found at %s; starting in degraded mode (model_loaded=False).",
                self._weights_path,
            )
            return

        if self._is_ensemble_path():
            self._load_ensemble(cfg)
        else:
            self._load_single(cfg)

    def _load_single(self, cfg: PreprocessConfig) -> None:
        model, meta = load_checkpoint(self._weights_path, self._device)
        if meta["model_backbone"] != cfg.model_backbone:
            raise RuntimeError(
                f"Backbone mismatch: checkpoint={meta['model_backbone']!r} "
                f"preprocessing_config={cfg.model_backbone!r}"
            )
        engine = GradCamEngine(model)
        self._members = [(str(meta["model_backbone"]), model)]
        self._model = model
        self._meta = dict(meta)
        self._engine = engine
        logger.info("Loaded %s on %s from %s", cfg.model_backbone, self._device, self._weights_path)

    def _load_ensemble(self, cfg: PreprocessConfig) -> None:
        members, manifest = load_ensemble(self._weights_path, self._device)
        names = [n for n, _ in members]
        if cfg.model_backbone not in names:
            raise RuntimeError(
                f"Backbone mismatch: preprocessing_config={cfg.model_backbone!r} is not an ensemble member {names}"
            )
        engine = EnsembleGradCamEngine([m for _, m in members])
        self._members = members
        self._model = members[0][1]
        self._meta = {"model_version": manifest.get("model_version"), "members": manifest["members"]}
        self._engine = engine
        self._ensemble = ensemble_name(names)
        logger.info("Loaded soft-voting ensemble %s on %s from %s", self._ensemble, self._device, self._weights_path)

    def close(self) -> None:
        with self._lock:
            if self._engine is not None:
                try:
                    self._engine.close()
                finally:
                    self._engine = None
            self._model = None
            self._members = []
            self._ensemble = None

    # ---------------------------------------------------------------- predict
    def predict(self, data: bytes, filename: str, slice_index: Optional[int]) -> PredictResponse:
        if not self.model_loaded:
            raise ModelNotLoadedError(
                "Model weights are not loaded. Train the model (Kaggle) and place the "
                "checkpoint at MODEL_WEIGHTS_PATH, then restart the service."
            )
        assert self._cfg is not None and self._model is not None and self._engine is not None

        t0 = time.perf_counter()
        # Preprocessing is stateless: run outside the lock so concurrent requests overlap here.
        sample = preprocess(data, filename=filename, config=self._cfg, slice_index=slice_index)

        # Forward passes + Grad-CAM backward share model/hook state: serialize.
        with self._lock:
            if self._model is None or self._engine is None:
                raise ModelNotLoadedError("Model was unloaded during request.")
            members = self._members or [("", self._model)]
            member_probs: List[np.ndarray] = [predict_probabilities(m, sample.tensor) for _, m in members]
            probs: np.ndarray = (
                ensemble_probabilities(member_probs) if len(member_probs) > 1 else member_probs[0]
            )
            class_id = int(probs.argmax())
            heatmap, overlay = self._engine(sample.tensor, sample.display_rgb, class_id)
            is_ensemble = self._ensemble is not None
            names = [n for n, _ in members]

        original_b64 = rgb_to_base64_png(sample.display_rgb)
        heatmap_b64 = rgb_to_base64_png(heatmap)
        overlay_b64 = rgb_to_base64_png(overlay)
        inference_ms = (time.perf_counter() - t0) * 1000.0

        extras: Dict[str, Any] = {}
        if is_ensemble:
            extras = {
                "serving_mode": "ensemble",
                "ensemble_members": names,
                "member_probabilities": {n: _probs_model(p) for n, p in zip(names, member_probs)},
                "heatmap_source": "member_mean",
            }

        return PredictResponse(
            predicted_class=CLASS_LABELS[class_id],  # type: ignore[arg-type]
            confidence=float(probs[class_id]),
            probabilities=_probs_model(probs),
            slice_index_used=int(sample.slice_index_used),
            total_slices=int(sample.total_slices),
            original_slice_b64=original_b64,
            heatmap_only_b64=heatmap_b64,
            gradcam_overlay_b64=overlay_b64,
            inference_ms=round(inference_ms, 1),
            model_version=self.model_version,
            **extras,
        )