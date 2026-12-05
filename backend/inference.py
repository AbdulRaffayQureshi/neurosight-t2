"""InferenceService: single-load model + Grad-CAM engine with a thread-safe predict path."""
from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
from torch import nn

from backend.schemas import ClassProbabilities, PredictResponse
from shared.gradcam_utils import (
    GradCamEngine,
    load_checkpoint,
    predict_probabilities,
    rgb_to_base64_png,
)
from shared.preprocessing import PreprocessConfig, preprocess

logger = logging.getLogger("neurosight.inference")

CLASS_LABELS = ("CN", "MCI", "AD")


class ModelNotLoadedError(RuntimeError):
    """Raised by predict() when no checkpoint is loaded (mapped to HTTP 503)."""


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
        self._model: Optional[nn.Module] = None
        self._engine: Optional[GradCamEngine] = None
        self._meta: Dict[str, Any] = {}

    # ------------------------------------------------------------------ state
    @property
    def model_loaded(self) -> bool:
        return self._model is not None and self._engine is not None and self._cfg is not None

    @property
    def backbone(self) -> Optional[str]:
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
    def load(self) -> None:
        """Startup recipe. Config errors / CheckpointError propagate (fail-fast).
        A missing weights file degrades gracefully to model_loaded=False."""
        self.close()
        cfg = PreprocessConfig.from_json(self._config_path)
        self._cfg = cfg

        if not self._weights_path.is_file():
            logger.warning(
                "Model weights not found at %s; starting in degraded mode (model_loaded=False).",
                self._weights_path,
            )
            return

        model, meta = load_checkpoint(self._weights_path, self._device)
        if meta["model_backbone"] != cfg.model_backbone:
            raise RuntimeError(
                f"Backbone mismatch: checkpoint={meta['model_backbone']!r} "
                f"preprocessing_config={cfg.model_backbone!r}"
            )
        self._model = model
        self._meta = dict(meta)
        self._engine = GradCamEngine(model)
        logger.info("Loaded %s on %s from %s", cfg.model_backbone, self._device, self._weights_path)

    def close(self) -> None:
        with self._lock:
            if self._engine is not None:
                try:
                    self._engine.close()
                finally:
                    self._engine = None
            self._model = None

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

        # Forward pass + Grad-CAM backward share model/hook state: serialize.
        with self._lock:
            if self._model is None or self._engine is None:
                raise ModelNotLoadedError("Model was unloaded during request.")
            probs: np.ndarray = predict_probabilities(self._model, sample.tensor)
            class_id = int(probs.argmax())
            heatmap, overlay = self._engine(sample.tensor, sample.display_rgb, class_id)

        original_b64 = rgb_to_base64_png(sample.display_rgb)
        heatmap_b64 = rgb_to_base64_png(heatmap)
        overlay_b64 = rgb_to_base64_png(overlay)
        inference_ms = (time.perf_counter() - t0) * 1000.0

        return PredictResponse(
            predicted_class=CLASS_LABELS[class_id],  # type: ignore[arg-type]
            confidence=float(probs[class_id]),
            probabilities=ClassProbabilities(
                CN=float(probs[0]), MCI=float(probs[1]), AD=float(probs[2])
            ),
            slice_index_used=int(sample.slice_index_used),
            total_slices=int(sample.total_slices),
            original_slice_b64=original_b64,
            heatmap_only_b64=heatmap_b64,
            gradcam_overlay_b64=overlay_b64,
            inference_ms=round(inference_ms, 1),
            model_version=self.model_version,
        )