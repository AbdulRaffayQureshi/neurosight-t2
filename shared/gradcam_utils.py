"""Shared model factory, checkpoint IO, Grad-CAM engines and ensemble helpers (ml/* + backend/inference.py).

Backbones: resnet18, resnet50 (head `fc`, Grad-CAM layer `layer4[-1]`) and densenet121 (head `classifier`,
Grad-CAM layer `features[-1]`). Every head is `Sequential(Dropout, Linear)` -> state-dict keys `fc.1.*` / `classifier.1.*`.
Soft-voting ensemble = unweighted mean of member softmax probabilities; ensemble Grad-CAM = min-max-renormalised mean of
member CAMs for the ensemble's predicted class. Ensemble artifacts: member `.pt` checkpoints + `ensemble_manifest.json`.
"""
from __future__ import annotations

import base64
import io
import json
import math
import types
from pathlib import Path
from typing import Any, Dict, Final, List, Literal, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from torch import nn
from torchvision import models

from shared.preprocessing import CLASS_LABELS

Backbone = Literal["resnet18", "resnet50", "densenet121"]
BACKBONES: Final[Tuple[str, ...]] = ("resnet18", "resnet50", "densenet121")
RESNET_BACKBONES: Final[Tuple[str, ...]] = ("resnet18", "resnet50")
DENSENET_BACKBONES: Final[Tuple[str, ...]] = ("densenet121",)
DEFAULT_DROPOUT: Final[float] = 0.3
CHECKPOINT_KEYS: Final[Tuple[str, ...]] = (
    "model_state_dict",
    "model_backbone",
    "class_labels",
    "val_macro_f1",
    "epoch",
)

DEFAULT_ENSEMBLE_MEMBERS: Final[Tuple[str, ...]] = ("resnet50", "densenet121")
ENSEMBLE_MANIFEST_NAME: Final[str] = "ensemble_manifest.json"
ENSEMBLE_SCHEMA_VERSION: Final[int] = 1
ENSEMBLE_COMBINATION: Final[str] = "soft_vote_mean"


class CheckpointError(ValueError):
    """Checkpoint/manifest unreadable, incomplete, or inconsistent with the locked contract."""


def checkpoint_filename(backbone: str) -> str:
    """Backbone-specific checkpoint filename, e.g. `densenet121_t2_best.pt`."""
    if backbone not in BACKBONES:
        raise ValueError(f"backbone must be one of {list(BACKBONES)}; got {backbone!r}")
    return f"{backbone}_t2_best.pt"


def ensemble_name(members: Sequence[str]) -> str:
    """('resnet50', 'densenet121') -> 'ensemble_resnet50_densenet121'."""
    return "ensemble_" + "_".join(members)


# --------------------------------------------------------------------------- model factory
def _densenet_forward_out_of_place(self: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """torchvision DenseNet.forward with a non-inplace final ReLU.

    The stock forward applies `F.relu(features, inplace=True)` right after `features[-1]` (norm5). Grad-CAM hooks that
    layer; an in-place ReLU would silently rewrite the hooked activation (device-dependent). Out-of-place keeps the
    hooked tensor intact. Parameters, state-dict keys and outputs are identical to the stock forward.
    """
    feats = self.features(x)  # type: ignore[attr-defined]
    out = F.relu(feats, inplace=False)
    out = F.adaptive_avg_pool2d(out, (1, 1))
    out = torch.flatten(out, 1)
    return self.classifier(out)  # type: ignore[attr-defined,no-any-return]


def build_resnet_model(
    backbone: Backbone,
    num_classes: int = 3,
    pretrained: bool = True,
    dropout: float = DEFAULT_DROPOUT,
) -> nn.Module:
    """Single source of truth for architectures (name kept for backward compatibility; also builds DenseNet-121).

    resnet*: fc -> Sequential(Dropout, Linear). densenet121: classifier -> Sequential(Dropout, Linear(1024, num_classes)).
    """
    if backbone not in BACKBONES:
        raise ValueError(f"backbone must be one of {list(BACKBONES)}; got {backbone!r}")
    if isinstance(num_classes, bool) or num_classes < 2:
        raise ValueError(f"num_classes must be >= 2; got {num_classes!r}")
    if not 0.0 <= dropout < 1.0:
        raise ValueError(f"dropout must be in [0, 1); got {dropout!r}")

    if backbone == "resnet18":
        model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    elif backbone == "resnet50":
        model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
    else:
        model = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None)
        in_features = int(model.classifier.in_features)
        model.classifier = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(in_features, num_classes))
        model.forward = types.MethodType(_densenet_forward_out_of_place, model)  # type: ignore[method-assign]
        return model
    in_features = int(model.fc.in_features)
    model.fc = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(in_features, num_classes))
    return model


build_model = build_resnet_model  # backbone-neutral alias


# --------------------------------------------------------------------------- architecture routing helpers
def head_attr_name(model: nn.Module) -> str:
    """'fc' for ResNet, 'classifier' for DenseNet."""
    for name in ("fc", "classifier"):
        if isinstance(getattr(model, name, None), nn.Module):
            return name
    raise ValueError("Model must expose a classification head `fc` (ResNet) or `classifier` (DenseNet).")


def head_param_prefix(model: nn.Module) -> str:
    """Parameter-name prefix of the classification head: 'fc.' or 'classifier.'."""
    return head_attr_name(model) + "."


def head_linear(model: nn.Module) -> nn.Linear:
    head = getattr(model, head_attr_name(model))
    last = head[-1] if isinstance(head, nn.Sequential) else head
    if not isinstance(last, nn.Linear):
        raise ValueError("Classification head must end in nn.Linear.")
    return last


def get_gradcam_target_layer(model: nn.Module) -> nn.Module:
    """ResNet -> layer4[-1]; DenseNet-121 -> features[-1] (norm5)."""
    layer4 = getattr(model, "layer4", None)
    if isinstance(layer4, nn.Sequential) and len(layer4) > 0:
        return layer4[-1]
    features = getattr(model, "features", None)
    if isinstance(features, nn.Sequential) and len(features) > 0:
        return features[-1]
    raise ValueError(
        "Model must expose a non-empty `layer4` nn.Sequential (ResNet) or `features` nn.Sequential (DenseNet)."
    )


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


# --------------------------------------------------------------------------- soft voting
def ensemble_probabilities(
    member_probs: Sequence[np.ndarray], weights: Optional[Sequence[float]] = None
) -> np.ndarray:
    """Soft vote: (weighted, default uniform) mean of member probabilities.

    Each input is (C,) or (N, C) with identical shape and rows summing to ~1; output has the same shape (float64).
    """
    if len(member_probs) < 1:
        raise ValueError("member_probs must contain at least one array.")
    arrays = [np.asarray(p, dtype=np.float64) for p in member_probs]
    shape = arrays[0].shape
    if arrays[0].ndim not in (1, 2) or shape[-1] != len(CLASS_LABELS):
        raise ValueError(f"probabilities must have last dim {len(CLASS_LABELS)}; got shape {shape}")
    for a in arrays:
        if a.shape != shape:
            raise ValueError(f"member probability shapes differ: {[x.shape for x in arrays]}")
        if not np.all(np.isfinite(a)) or np.any(a < 0.0):
            raise ValueError("probabilities must be finite and non-negative.")
        if not np.allclose(a.sum(axis=-1), 1.0, atol=1e-3):
            raise ValueError("probability rows must sum to 1.")
    if weights is None:
        w = np.full(len(arrays), 1.0 / len(arrays), dtype=np.float64)
    else:
        w = np.asarray(list(weights), dtype=np.float64)
        if w.shape != (len(arrays),) or not np.all(np.isfinite(w)) or np.any(w < 0.0) or float(w.sum()) <= 0.0:
            raise ValueError("weights must be finite, non-negative, one per member, with a positive sum.")
        w = w / w.sum()
    out = np.zeros(shape, dtype=np.float64)
    for wi, a in zip(w, arrays):
        out += wi * a
    return out


# --------------------------------------------------------------------------- Grad-CAM
class GradCamEngine:
    """pytorch_grad_cam.GradCAM hooked on `get_gradcam_target_layer(model)`. Hooks stay registered until close()."""

    def __init__(self, model: nn.Module, *, overlay_alpha: float = 0.5) -> None:
        target_layer = get_gradcam_target_layer(model)
        if not 0.0 < overlay_alpha <= 1.0:
            raise ValueError(f"overlay_alpha must be in (0, 1]; got {overlay_alpha}")
        self.model = model
        self.overlay_alpha = float(overlay_alpha)
        self.num_classes = int(head_linear(model).out_features)
        self._device = next(model.parameters()).device
        self._cam = GradCAM(model=model, target_layers=[target_layer])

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

    def render_cam(self, cam: np.ndarray, display_rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """float (H, W) in [0, 1] + uint8 (H, W, 3) -> (heatmap_rgb, overlay_rgb) uint8 (H, W, 3)."""
        if (
            not isinstance(display_rgb, np.ndarray)
            or display_rgb.dtype != np.uint8
            or display_rgb.ndim != 3
            or display_rgb.shape[2] != 3
        ):
            raise ValueError("display_rgb must be a uint8 ndarray of shape (H, W, 3).")
        if tuple(display_rgb.shape[:2]) != tuple(cam.shape[:2]):
            raise ValueError(f"display_rgb {display_rgb.shape[:2]} must match tensor spatial size {tuple(cam.shape[:2])}.")
        heat_u8 = np.rint(np.clip(cam, 0.0, 1.0) * 255.0).astype(np.uint8)
        heatmap_rgb = cv2.cvtColor(cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
        a = self.overlay_alpha
        blended = (1.0 - a) * display_rgb.astype(np.float32) + a * heatmap_rgb.astype(np.float32)
        overlay_rgb = np.clip(np.rint(blended), 0, 255).astype(np.uint8)
        return heatmap_rgb, overlay_rgb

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
        return self.render_cam(cam, display_rgb)

    def close(self) -> None:
        release = getattr(getattr(self._cam, "activations_and_grads", None), "release", None)
        if callable(release):
            release()

    def __enter__(self) -> "GradCamEngine":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


class EnsembleGradCamEngine:
    """Grad-CAM for a soft-voting ensemble: mean of member CAMs (same target class), min-max renormalised to [0, 1].

    Same call signature/return as GradCamEngine, so callers (backend/inference.py) treat both identically.
    """

    def __init__(self, models_: Sequence[nn.Module], *, overlay_alpha: float = 0.5) -> None:
        if len(models_) < 2:
            raise ValueError("EnsembleGradCamEngine needs at least 2 member models.")
        self.engines: List[GradCamEngine] = []
        try:
            for m in models_:
                self.engines.append(GradCamEngine(m, overlay_alpha=overlay_alpha))
        except Exception:
            self.close()
            raise
        counts = {e.num_classes for e in self.engines}
        if len(counts) != 1:
            self.close()
            raise ValueError(f"Ensemble members disagree on num_classes: {sorted(counts)}")
        self.num_classes = int(next(iter(counts)))
        self.overlay_alpha = float(overlay_alpha)

    def compute_cam(self, tensor: torch.Tensor, target_class: int) -> np.ndarray:
        cams = np.stack([e.compute_cam(tensor, target_class) for e in self.engines], axis=0)
        mean = cams.mean(axis=0).astype(np.float32)
        lo, hi = float(mean.min()), float(mean.max())
        if hi - lo > 1e-8:
            mean = (mean - lo) / (hi - lo)
        return np.clip(np.nan_to_num(mean, nan=0.0), 0.0, 1.0).astype(np.float32)

    def __call__(
        self, tensor: torch.Tensor, display_rgb: np.ndarray, target_class: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        cam = self.compute_cam(tensor, target_class)
        return self.engines[0].render_cam(cam, display_rgb)

    def close(self) -> None:
        for e in self.engines:
            e.close()

    def __enter__(self) -> "EnsembleGradCamEngine":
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


# --------------------------------------------------------------------------- ensemble manifest IO
def _validate_manifest(raw: Any) -> Dict[str, Any]:
    if not isinstance(raw, dict):
        raise CheckpointError("Ensemble manifest must be a JSON object.")
    if raw.get("schema_version") != ENSEMBLE_SCHEMA_VERSION:
        raise CheckpointError(f"Unsupported ensemble manifest schema_version {raw.get('schema_version')!r}.")
    if raw.get("combination") != ENSEMBLE_COMBINATION:
        raise CheckpointError(f"Unsupported ensemble combination {raw.get('combination')!r}.")
    if list(raw.get("class_labels", [])) != list(CLASS_LABELS):
        raise CheckpointError(f"Manifest class_labels {raw.get('class_labels')!r} != locked {list(CLASS_LABELS)}")
    members = raw.get("members")
    if not isinstance(members, list) or len(members) < 2:
        raise CheckpointError("Ensemble manifest needs >= 2 members.")
    seen: set[str] = set()
    for m in members:
        if not isinstance(m, dict):
            raise CheckpointError("Each manifest member must be an object.")
        bb, wf = m.get("backbone"), m.get("weights")
        if bb not in BACKBONES:
            raise CheckpointError(f"Invalid member backbone {bb!r}; allowed: {list(BACKBONES)}")
        if bb in seen:
            raise CheckpointError(f"Duplicate ensemble member backbone {bb!r}.")
        seen.add(str(bb))
        if not isinstance(wf, str) or not wf or Path(wf).name != wf or wf in (".", ".."):
            raise CheckpointError(f"Member weights must be a plain filename next to the manifest; got {wf!r}")
        if not wf.endswith(".pt"):
            raise CheckpointError(f"Member weights must be a .pt file; got {wf!r}")
    return raw


def save_ensemble_manifest(
    path: Path, members: Sequence[Mapping[str, Any]], *, model_version: Optional[str] = None
) -> Dict[str, Any]:
    """Atomically write `ensemble_manifest.json`. members: dicts with `backbone`, `weights` (+ optional metadata)."""
    names = [str(m["backbone"]) for m in members]
    manifest: Dict[str, Any] = {
        "schema_version": ENSEMBLE_SCHEMA_VERSION,
        "ensemble_name": ensemble_name(names),
        "model_version": model_version or f"{ensemble_name(names)}-t2-v1",
        "combination": ENSEMBLE_COMBINATION,
        "class_labels": list(CLASS_LABELS),
        "members": [
            {
                k: (None if isinstance(v, float) and not math.isfinite(v) else v)
                for k, v in dict(m).items()
            }
            for m in members
        ],
    }
    _validate_manifest(manifest)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)
    return manifest


def load_ensemble_manifest(path: Path) -> Dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Ensemble manifest not found: {path}")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CheckpointError(f"Cannot read ensemble manifest {path}: {exc}") from exc
    return _validate_manifest(raw)


def load_ensemble(
    manifest_path: Path, device: torch.device
) -> Tuple[List[Tuple[str, nn.Module]], Dict[str, Any]]:
    """-> ([(backbone, eval-mode model), ...] in manifest order, manifest dict). Any member problem -> CheckpointError."""
    manifest_path = Path(manifest_path)
    manifest = load_ensemble_manifest(manifest_path)
    loaded: List[Tuple[str, nn.Module]] = []
    for entry in manifest["members"]:
        weights = manifest_path.parent / str(entry["weights"])
        try:
            model, meta = load_checkpoint(weights, device)
        except FileNotFoundError as exc:
            raise CheckpointError(f"Ensemble member checkpoint missing: {weights}") from exc
        if meta["model_backbone"] != entry["backbone"]:
            raise CheckpointError(
                f"Member {entry['weights']!r} holds backbone {meta['model_backbone']!r}; manifest says {entry['backbone']!r}"
            )
        loaded.append((str(entry["backbone"]), model))
    return loaded, manifest


__all__ = [
    "BACKBONES",
    "Backbone",
    "CheckpointError",
    "DEFAULT_ENSEMBLE_MEMBERS",
    "DENSENET_BACKBONES",
    "ENSEMBLE_COMBINATION",
    "ENSEMBLE_MANIFEST_NAME",
    "EnsembleGradCamEngine",
    "GradCamEngine",
    "RESNET_BACKBONES",
    "build_model",
    "build_resnet_model",
    "checkpoint_filename",
    "ensemble_name",
    "ensemble_probabilities",
    "get_gradcam_target_layer",
    "head_attr_name",
    "head_linear",
    "head_param_prefix",
    "load_checkpoint",
    "load_ensemble",
    "load_ensemble_manifest",
    "predict_probabilities",
    "rgb_to_base64_png",
    "save_checkpoint",
    "save_ensemble_manifest",
]