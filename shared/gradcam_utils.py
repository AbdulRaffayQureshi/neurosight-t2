"""Shared ResNet factory, checkpoint IO and Grad-CAM engine (ml/train_resnet.py + backend/inference.py)."""
from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Any, Dict, Final, Literal, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from torch import nn
from torchvision import models

from shared.preprocessing import CLASS_LABELS

Backbone = Literal["resnet18", "resnet50"]
BACKBONES: Final[Tuple[str, ...]] = ("resnet18", "resnet50")
DEFAULT_DROPOUT: Final[float] = 0.3
CHECKPOINT_KEYS: Final[Tuple[str, ...]] = (
    "model_state_dict",
    "model_backbone",
    "class_labels",
    "val_macro_f1",
    "epoch",
)


class CheckpointError(ValueError):
    """Checkpoint unreadable, incomplete, or inconsistent with the locked contract."""


# --------------------------------------------------------------------------- model factory
def build_resnet_model(
    backbone: Backbone,
    num_classes: int = 3,
    pretrained: bool = True,
    dropout: float = DEFAULT_DROPOUT,
) -> nn.Module:
    """Single source of truth for the architecture: torchvision ResNet, fc -> Sequential(Dropout, Linear)."""
    if backbone not in BACKBONES:
        raise ValueError(f"backbone must be one of {list(BACKBONES)}; got {backbone!r}")
    if isinstance(num_classes, bool) or num_classes < 2:
        raise ValueError(f"num_classes must be >= 2; got {num_classes!r}")
    if not 0.0 <= dropout < 1.0:
        raise ValueError(f"dropout must be in [0, 1); got {dropout!r}")

    if backbone == "resnet18":
        model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    else:
        model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
    in_features = int(model.fc.in_features)
    model.fc = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(in_features, num_classes))
    return model


# --------------------------------------------------------------------------- checkpoint IO
def save_checkpoint(
    path: Path,
    model: nn.Module,
    *,
    backbone: Backbone,
    val_macro_f1: float,
    epoch: int,
    dropout: float = DEFAULT_DROPOUT,
) -> None:
    """Atomic save in the locked checkpoint format (weights_only-loadable: tensors + primitives only)."""
    if backbone not in BACKBONES:
        raise ValueError(f"backbone must be one of {list(BACKBONES)}; got {backbone!r}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "model_backbone": str(backbone),
        "class_labels": list(CLASS_LABELS),
        "val_macro_f1": float(val_macro_f1),
        "epoch": int(epoch),
        "dropout": float(dropout),
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def load_checkpoint(weights_path: Path, device: torch.device) -> Tuple[nn.Module, Dict[str, Any]]:
    """-> (model in eval mode on `device`, metadata dict without the state dict)."""
    weights_path = Path(weights_path)
    if not weights_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {weights_path}")
    try:
        ckpt = torch.load(weights_path, map_location=device, weights_only=True)
    except Exception as exc:  # noqa: BLE001 - torch raises pickle/zip/runtime errors
        raise CheckpointError(f"Cannot read checkpoint {weights_path}: {exc}") from exc
    if not isinstance(ckpt, dict):
        raise CheckpointError("Checkpoint payload must be a dict.")
    missing = [k for k in CHECKPOINT_KEYS if k not in ckpt]
    if missing:
        raise CheckpointError(f"Checkpoint missing keys: {missing}")

    backbone = ckpt["model_backbone"]
    if backbone not in BACKBONES:
        raise CheckpointError(f"Invalid model_backbone {backbone!r}; allowed: {list(BACKBONES)}")
    labels = ckpt["class_labels"]
    if list(labels) != list(CLASS_LABELS):
        raise CheckpointError(f"class_labels {list(labels)} != locked {list(CLASS_LABELS)}")

    dropout = float(ckpt.get("dropout", DEFAULT_DROPOUT))
    model = build_resnet_model(backbone, num_classes=len(CLASS_LABELS), pretrained=False, dropout=dropout)
    try:
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
    except RuntimeError as exc:
        raise CheckpointError(f"State dict does not match {backbone} architecture: {exc}") from exc
    model.to(device).eval()
    meta = {k: v for k, v in ckpt.items() if k != "model_state_dict"}
    return model, meta


@torch.no_grad()
def predict_probabilities(
    model: nn.Module, tensor: torch.Tensor, device: torch.device | None = None
) -> np.ndarray:
    """(3, H, W) normalized tensor -> float64 softmax probabilities (num_classes,) ordered [CN, MCI, AD]."""
    dev = device or next(model.parameters()).device
    model.eval()
    x = tensor.detach().to(dev, dtype=torch.float32).unsqueeze(0)
    logits = model(x).float()
    return torch.softmax(logits, dim=1)[0].cpu().numpy().astype(np.float64)


# --------------------------------------------------------------------------- Grad-CAM
class GradCamEngine:
    """pytorch_grad_cam.GradCAM hooked on model.layer4[-1]. Hooks stay registered until close()."""

    def __init__(self, model: nn.Module, *, overlay_alpha: float = 0.5) -> None:
        layer4 = getattr(model, "layer4", None)
        if not isinstance(layer4, nn.Sequential) or len(layer4) == 0:
            raise ValueError("Model must expose a non-empty `layer4` nn.Sequential (ResNet).")
        if not 0.0 < overlay_alpha <= 1.0:
            raise ValueError(f"overlay_alpha must be in (0, 1]; got {overlay_alpha}")
        head = model.fc[-1] if isinstance(model.fc, nn.Sequential) else model.fc
        self.model = model
        self.overlay_alpha = float(overlay_alpha)
        self.num_classes = int(head.out_features)
        self._device = next(model.parameters()).device
        self._cam = GradCAM(model=model, target_layers=[layer4[-1]])

    def compute_cam(self, tensor: torch.Tensor, target_class: int) -> np.ndarray:
        """-> float32 (H, W) activation map in [0, 1]. Safe to call inside torch.no_grad()."""
        if not isinstance(tensor, torch.Tensor) or tensor.ndim != 3 or tensor.shape[0] != 3:
            raise ValueError(f"tensor must be a torch.Tensor of shape (3, H, W); got {getattr(tensor, 'shape', None)}")
        if isinstance(target_class, bool) or not isinstance(target_class, (int, np.integer)):
            raise ValueError(f"target_class must be an int; got {target_class!r}")
        if not 0 <= int(target_class) < self.num_classes:
            raise ValueError(f"target_class={target_class} out of range [0, {self.num_classes - 1}]")
        if not bool(torch.isfinite(tensor).all()):
            raise ValueError("tensor contains non-finite values.")

        self.model.eval()
        x = tensor.detach().to(self._device, dtype=torch.float32).unsqueeze(0).clone().requires_grad_(True)
        with torch.enable_grad():
            cam = self._cam(input_tensor=x, targets=[ClassifierOutputTarget(int(target_class))])
        out = np.asarray(cam[0], dtype=np.float32)
        h, w = int(tensor.shape[1]), int(tensor.shape[2])
        if out.shape != (h, w):
            out = cv2.resize(out, (w, h), interpolation=cv2.INTER_LINEAR)
        return np.clip(np.nan_to_num(out, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0).astype(np.float32)

    def __call__(
        self, tensor: torch.Tensor, display_rgb: np.ndarray, target_class: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """-> (heatmap_rgb uint8 (H, W, 3), overlay_rgb uint8 (H, W, 3))."""
        if (
            not isinstance(display_rgb, np.ndarray)
            or display_rgb.dtype != np.uint8
            or display_rgb.ndim != 3
            or display_rgb.shape[2] != 3
        ):
            raise ValueError("display_rgb must be a uint8 ndarray of shape (H, W, 3).")
        if tuple(display_rgb.shape[:2]) != (int(tensor.shape[1]), int(tensor.shape[2])):
            raise ValueError(f"display_rgb {display_rgb.shape[:2]} must match tensor spatial size {tuple(tensor.shape[1:])}.")

        cam = self.compute_cam(tensor, target_class)
        heat_u8 = np.rint(cam * 255.0).astype(np.uint8)
        heatmap_rgb = cv2.cvtColor(cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
        a = self.overlay_alpha
        blended = (1.0 - a) * display_rgb.astype(np.float32) + a * heatmap_rgb.astype(np.float32)
        overlay_rgb = np.clip(np.rint(blended), 0, 255).astype(np.uint8)
        return heatmap_rgb, overlay_rgb

    def close(self) -> None:
        release = getattr(getattr(self._cam, "activations_and_grads", None), "release", None)
        if callable(release):
            release()

    def __enter__(self) -> "GradCamEngine":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


def rgb_to_base64_png(rgb: np.ndarray) -> str:
    """uint8 (H, W, 3) -> base64 (ASCII, no data-URI prefix) PNG string."""
    if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("rgb must be a uint8 ndarray of shape (H, W, 3).")
    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


__all__ = [
    "BACKBONES",
    "Backbone",
    "CheckpointError",
    "GradCamEngine",
    "build_resnet_model",
    "load_checkpoint",
    "predict_probabilities",
    "rgb_to_base64_png",
    "save_checkpoint",
]