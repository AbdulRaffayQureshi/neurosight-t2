"""Shared 2.5D T2 preprocessing. Single source of truth for ml/ training and backend/ inference."""
from __future__ import annotations

import io
import json
import math
import zlib
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Dict, Final, List, Literal, Mapping, Optional, Tuple, Union

import cv2
import nibabel as nib
import numpy as np
import torch
from PIL import Image

ImageSource = Union[str, Path, bytes, bytearray, memoryview]
SourceFormat = Literal["nifti", "image"]

DEFAULT_SLICE_RATIO: Final[float] = 0.50
CLASS_LABELS: Final[Tuple[str, ...]] = ("CN", "MCI", "AD")
NIFTI_EXTENSIONS: Final[Tuple[str, ...]] = (".nii", ".nii.gz")
IMAGE_EXTENSIONS: Final[Tuple[str, ...]] = (".png", ".jpg", ".jpeg")
SUPPORTED_EXTENSIONS: Final[Tuple[str, ...]] = NIFTI_EXTENSIONS + IMAGE_EXTENSIONS

# An axial slice is "empty" if fewer than max(2, MIN_FOREGROUND_FRACTION * X * Y) voxels are non-zero.
MIN_FOREGROUND_FRACTION: Final[float] = 1e-3
MIN_SIDE_PIXELS: Final[int] = 8
MAX_DECOMPRESSED_BYTES: Final[int] = 1 << 30
_RAW_PIL_MODES: Final[frozenset[str]] = frozenset({"I;16", "I;16L", "I;16B", "I;16N", "I", "F"})


# --------------------------------------------------------------------------- errors
class PreprocessError(ValueError):
    """Invalid input data (client-side). Subclasses map to HTTP status codes in backend/main.py."""


class UnsupportedFormatError(PreprocessError):
    """Unsupported / undeterminable file type. HTTP 415."""


class CorruptImageError(PreprocessError):
    """Undecodable file, wrong dimensionality, or no usable foreground. HTTP 422."""


class InvalidSliceIndexError(PreprocessError):
    """slice_index / slice_ratio out of range. HTTP 400."""


class PreprocessConfigError(ValueError):
    """Invalid preprocessing_config.json (server-side misconfiguration). HTTP 500."""


# --------------------------------------------------------------------------- config
def _num_tuple(name: str, value: Any, length: int, *, integer: bool) -> Tuple[Any, ...]:
    if not isinstance(value, (list, tuple)) or len(value) != length:
        raise PreprocessConfigError(f"{name} must be a sequence of length {length}; got {value!r}")
    out: List[Any] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise PreprocessConfigError(f"{name} must contain numbers; got {value!r}")
        if integer and not isinstance(item, int):
            raise PreprocessConfigError(f"{name} must contain integers; got {value!r}")
        if not math.isfinite(float(item)):
            raise PreprocessConfigError(f"{name} must be finite; got {value!r}")
        out.append(int(item) if integer else float(item))
    return tuple(out)


@dataclass(frozen=True)
class PreprocessConfig:
    """Mirror of backend/artifacts/preprocessing_config.json (PROJECT_MEMORY.md §4A). Keys are locked."""

    model_backbone: str = "resnet50"
    input_size: Tuple[int, int] = (224, 224)
    num_slices: int = 3
    slice_axis: str = "axial"
    intensity_clip_percentiles: Tuple[float, float] = (1.0, 99.0)
    normalize_mean: Tuple[float, float, float] = (0.485, 0.456, 0.406)
    normalize_std: Tuple[float, float, float] = (0.229, 0.224, 0.225)
    class_labels: Tuple[str, ...] = CLASS_LABELS

    def __post_init__(self) -> None:
        if not isinstance(self.model_backbone, str) or not self.model_backbone.strip():
            raise PreprocessConfigError("model_backbone must be a non-empty string.")
        size = _num_tuple("input_size", self.input_size, 2, integer=True)
        if min(size) <= 0:
            raise PreprocessConfigError(f"input_size must be positive; got {size}")
        if isinstance(self.num_slices, bool) or self.num_slices != 3:
            raise PreprocessConfigError("num_slices must be 3 (2.5D input feeds 3 RGB channels of ResNet).")
        if self.slice_axis != "axial":
            raise PreprocessConfigError("slice_axis must be 'axial' in v1.")
        clip = _num_tuple("intensity_clip_percentiles", self.intensity_clip_percentiles, 2, integer=False)
        if not (0.0 <= clip[0] < clip[1] <= 100.0):
            raise PreprocessConfigError(f"intensity_clip_percentiles must satisfy 0 <= lo < hi <= 100; got {clip}")
        mean = _num_tuple("normalize_mean", self.normalize_mean, 3, integer=False)
        std = _num_tuple("normalize_std", self.normalize_std, 3, integer=False)
        if min(std) <= 0.0:
            raise PreprocessConfigError(f"normalize_std must be > 0; got {std}")
        if not isinstance(self.class_labels, (list, tuple)):
            raise PreprocessConfigError("class_labels must be a list.")
        labels = tuple(self.class_labels)
        if labels != CLASS_LABELS:
            raise PreprocessConfigError(f"class_labels must equal {list(CLASS_LABELS)} (LABEL_TO_ID order); got {list(labels)}")
        object.__setattr__(self, "input_size", size)
        object.__setattr__(self, "intensity_clip_percentiles", clip)
        object.__setattr__(self, "normalize_mean", mean)
        object.__setattr__(self, "normalize_std", std)
        object.__setattr__(self, "class_labels", labels)

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for f in fields(self):
            value = getattr(self, f.name)
            out[f.name] = list(value) if isinstance(value, tuple) else value
        return out

    def to_json(self, path: Optional[Union[str, Path]] = None) -> str:
        text = json.dumps(self.to_dict(), indent=2)
        if path is not None:
            target = Path(path)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text + "\n", encoding="utf-8")
        return text

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "PreprocessConfig":
        if not isinstance(payload, Mapping):
            raise PreprocessConfigError("Config payload must be a JSON object.")
        expected = {f.name for f in fields(cls)}
        missing = sorted(expected - set(payload))
        unknown = sorted(set(payload) - expected)
        if missing or unknown:
            raise PreprocessConfigError(f"Config keys mismatch; missing={missing} unknown={unknown}")
        return cls(**{key: payload[key] for key in expected})

    @classmethod
    def from_json(cls, source: Union[str, Path]) -> "PreprocessConfig":
        """`source` is a file path (str | Path) or a JSON document string starting with '{'."""
        if isinstance(source, str) and source.lstrip().startswith("{"):
            text = source
        else:
            path = Path(source)
            if not path.is_file():
                raise PreprocessConfigError(f"Preprocessing config not found: {path}")
            text = path.read_text(encoding="utf-8")
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise PreprocessConfigError(f"Invalid preprocessing config JSON: {exc}") from exc
        return cls.from_dict(payload)


# --------------------------------------------------------------------------- results
@dataclass(frozen=True, eq=False)
class LoadedUnitImage:
    """Pre-normalization result. `unit_image` is float32 (H, W, 3) in [0, 1]."""

    unit_image: np.ndarray
    slice_index_used: int  # index into the border-stripped axial stack (0 for 2D inputs)
    total_slices: int  # number of axial slices after border stripping (1 for 2D inputs)
    source_format: SourceFormat


@dataclass(frozen=True, eq=False)
class PreprocessedSample:
    tensor: torch.Tensor  # float32 (3, H, W), ImageNet-normalized
    display_rgb: np.ndarray  # uint8 (H, W, 3): center slice replicated to gray RGB (Grad-CAM overlay base)
    slice_index_used: int
    total_slices: int
    source_format: SourceFormat


# --------------------------------------------------------------------------- source handling
def detect_format(filename: str) -> SourceFormat:
    low = filename.strip().lower()
    if low.endswith(NIFTI_EXTENSIONS):
        return "nifti"
    if low.endswith(IMAGE_EXTENSIONS):
        return "image"
    raise UnsupportedFormatError(f"Unsupported file type {filename!r}; allowed: {list(SUPPORTED_EXTENSIONS)}")


def _read_source(source: ImageSource, filename: Optional[str]) -> Tuple[bytes, str]:
    """Path and bytes inputs converge here, so both decode through the identical code path."""
    if isinstance(source, (bytes, bytearray, memoryview)):
        if not filename:
            raise UnsupportedFormatError("A filename is required to infer the format of raw bytes.")
        return bytes(source), filename
    path = Path(source)
    return path.read_bytes(), (filename or path.name)


def _gunzip(data: bytes) -> bytes:
    decomp = zlib.decompressobj(wbits=31)
    out = decomp.decompress(data, MAX_DECOMPRESSED_BYTES + 1)
    if len(out) > MAX_DECOMPRESSED_BYTES:
        raise CorruptImageError(f"Decompressed volume exceeds {MAX_DECOMPRESSED_BYTES} bytes.")
    if not decomp.eof:
        raise CorruptImageError("Truncated gzip stream.")
    return out


def _decode_nifti(data: bytes) -> np.ndarray:
    """-> float32 (X, Y, Z) volume in canonical RAS+ (axis 2 = inferior->superior = axial slice axis)."""
    try:
        if data[:2] == b"\x1f\x8b":  # sniff gzip by magic bytes, independent of the filename
            data = _gunzip(data)
        image = None
        last_exc: Optional[Exception] = None
        for image_cls in (nib.Nifti1Image, nib.Nifti2Image):
            try:
                image = image_cls.from_bytes(data)
                break
            except Exception as exc:  # noqa: BLE001 - nibabel raises many unrelated types
                last_exc = exc
        if image is None:
            raise CorruptImageError(f"Not a valid NIfTI file: {last_exc}")
        canonical = nib.as_closest_canonical(image)
        volume = np.asarray(canonical.get_fdata(dtype=np.float32), dtype=np.float32)
    except PreprocessError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise CorruptImageError(f"Cannot decode NIfTI volume: {exc}") from exc

    while volume.ndim > 3 and volume.shape[-1] == 1:
        volume = volume[..., 0]
    if volume.ndim != 3:
        raise CorruptImageError(f"Expected a 3D volume; got shape {tuple(volume.shape)}.")
    if min(volume.shape[:2]) < MIN_SIDE_PIXELS:
        raise CorruptImageError(f"In-plane size too small: {tuple(volume.shape)}.")
    return np.nan_to_num(volume, nan=0.0, posinf=0.0, neginf=0.0)


def _decode_image(data: bytes) -> np.ndarray:
    """-> float32 (H, W) grayscale."""
    try:
        with Image.open(io.BytesIO(data), formats=["PNG", "JPEG"]) as img:
            img.load()
            if img.mode in _RAW_PIL_MODES:
                arr = np.asarray(img, dtype=np.float32)
            else:
                arr = np.asarray(img.convert("L"), dtype=np.float32)
    except PreprocessError:
        raise
    except Exception as exc:  # noqa: BLE001 - PIL raises SyntaxError/OSError/struct.error/...
        raise CorruptImageError(f"Cannot decode image: {exc}") from exc
    if arr.ndim != 2:
        raise CorruptImageError(f"Expected a 2D image; got shape {tuple(arr.shape)}.")
    if min(arr.shape) < MIN_SIDE_PIXELS:
        raise CorruptImageError(f"Image too small: {tuple(arr.shape)}.")
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


# --------------------------------------------------------------------------- slice selection
def _validate_slice_ratio(slice_ratio: float) -> None:
    if isinstance(slice_ratio, bool) or not isinstance(slice_ratio, (int, float)) or not (0.0 <= slice_ratio <= 1.0):
        raise InvalidSliceIndexError(f"slice_ratio must be a float in [0, 1]; got {slice_ratio!r}")


def _select_index(total: int, slice_index: Optional[int], slice_ratio: float) -> int:
    if slice_index is None:
        return min(max(int(math.floor(slice_ratio * (total - 1) + 0.5)), 0), total - 1)
    if isinstance(slice_index, bool) or not isinstance(slice_index, (int, np.integer)):
        raise InvalidSliceIndexError(f"slice_index must be an integer; got {slice_index!r}")
    idx = int(slice_index)
    if not 0 <= idx < total:
        raise InvalidSliceIndexError(f"slice_index={idx} out of range [0, {total - 1}] (border-stripped stack).")
    return idx


def _extract_nifti_stack(
    volume: np.ndarray, config: PreprocessConfig, slice_index: Optional[int], slice_ratio: float
) -> Tuple[np.ndarray, int, int]:
    nx, ny, _ = volume.shape
    counts = np.count_nonzero(volume, axis=(0, 1))
    min_voxels = max(2, int(math.ceil(MIN_FOREGROUND_FRACTION * nx * ny)))
    occupied = np.flatnonzero(counts >= min_voxels)
    if occupied.size == 0:
        raise CorruptImageError("Volume contains no non-empty axial slices.")
    first, last = int(occupied[0]), int(occupied[-1])
    total = last - first + 1
    used = _select_index(total, slice_index, slice_ratio)
    half = config.num_slices // 2
    # Clamp neighbours inside the stripped range so empty border slices are never sampled.
    indices = [first + min(max(used + off, 0), total - 1) for off in range(-half, half + 1)]
    # np.rot90 on a[x, y] -> rows = y descending (anterior at top), cols = x ascending (RAS+: patient right on image right).
    stack = np.stack([np.rot90(volume[:, :, k]) for k in indices], axis=-1).astype(np.float32)
    return stack, used, total


def _extract_image_stack(
    arr: np.ndarray, config: PreprocessConfig, slice_index: Optional[int]
) -> Tuple[np.ndarray, int, int]:
    if slice_index is not None and (isinstance(slice_index, bool) or slice_index != 0):
        raise InvalidSliceIndexError(f"2D inputs have a single slice; slice_index must be null or 0, got {slice_index!r}.")
    return np.repeat(arr[..., None], config.num_slices, axis=2).astype(np.float32), 0, 1


# --------------------------------------------------------------------------- intensity / geometry
def _scale_unit(stack: np.ndarray, clip: Tuple[float, float]) -> np.ndarray:
    """Foreground (>0) percentile clip over the whole 3-slice stack, then min-max to [0, 1]. Background stays 0."""
    foreground = stack > 0.0
    if not foreground.any():
        raise CorruptImageError("Selected slices contain no foreground (all-zero intensity).")
    lo, hi = (float(v) for v in np.percentile(stack[foreground], list(clip)))
    span = hi - lo
    if span <= 1e-6 * max(abs(hi), 1.0):
        raise CorruptImageError("Foreground has no intensity variation.")
    return ((np.clip(stack, lo, hi) - lo) / span).astype(np.float32)


def _resize_unit(unit: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    """Zero-pad (centered) to the target aspect ratio, then resize to (H, W) = size. Preserves anatomy proportions."""
    th, tw = size
    h, w = unit.shape[:2]
    target_ar = tw / th
    if w / h < target_ar:
        new_h, new_w = h, int(math.ceil(h * target_ar))
    else:
        new_h, new_w = int(math.ceil(w / target_ar)), w
    if (new_h, new_w) != (h, w):
        canvas = np.zeros((new_h, new_w, unit.shape[2]), dtype=np.float32)
        top, left = (new_h - h) // 2, (new_w - w) // 2
        canvas[top : top + h, left : left + w] = unit
        unit = canvas
    interpolation = cv2.INTER_AREA if (new_h > th or new_w > tw) else cv2.INTER_LINEAR
    out = cv2.resize(unit, (tw, th), interpolation=interpolation)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


# --------------------------------------------------------------------------- public API
def load_unit_image(
    source: ImageSource,
    *,
    config: Optional[PreprocessConfig] = None,
    filename: Optional[str] = None,
    slice_index: Optional[int] = None,
    slice_ratio: float = DEFAULT_SLICE_RATIO,
) -> LoadedUnitImage:
    """File path or raw bytes -> float32 (H, W, 3) image in [0, 1] (pre-normalization; augmentable)."""
    cfg = config or PreprocessConfig()
    _validate_slice_ratio(slice_ratio)
    data, name = _read_source(source, filename)
    fmt = detect_format(name)
    if fmt == "nifti":
        stack, used, total = _extract_nifti_stack(_decode_nifti(data), cfg, slice_index, slice_ratio)
    else:
        stack, used, total = _extract_image_stack(_decode_image(data), cfg, slice_index)
    unit = _resize_unit(_scale_unit(stack, cfg.intensity_clip_percentiles), cfg.input_size)
    return LoadedUnitImage(unit_image=unit, slice_index_used=used, total_slices=total, source_format=fmt)


def to_tensor(unit_image: np.ndarray, config: PreprocessConfig) -> torch.Tensor:
    """float32 (H, W, 3) in [0, 1] -> ImageNet-normalized float32 tensor (3, H, W)."""
    if unit_image.ndim != 3 or unit_image.shape != (*config.input_size, 3):
        raise ValueError(f"Expected unit image of shape {(*config.input_size, 3)}; got {unit_image.shape}")
    mean = np.asarray(config.normalize_mean, dtype=np.float32).reshape(1, 1, 3)
    std = np.asarray(config.normalize_std, dtype=np.float32).reshape(1, 1, 3)
    normalized = (unit_image.astype(np.float32, copy=False) - mean) / std
    tensor = torch.from_numpy(np.ascontiguousarray(normalized.transpose(2, 0, 1), dtype=np.float32))
    if not bool(torch.isfinite(tensor).all()):
        raise CorruptImageError("Non-finite values after normalization.")
    return tensor


def unit_to_display(unit_image: np.ndarray) -> np.ndarray:
    """Center-slice channel replicated to gray RGB, uint8 (H, W, 3). Avoids color fringing from distinct slices."""
    center = unit_image[..., unit_image.shape[-1] // 2]
    gray = np.rint(np.clip(center, 0.0, 1.0) * 255.0).astype(np.uint8)
    return np.repeat(gray[..., None], 3, axis=2)


def preprocess(
    source: ImageSource,
    *,
    config: Optional[PreprocessConfig] = None,
    filename: Optional[str] = None,
    slice_index: Optional[int] = None,
    slice_ratio: float = DEFAULT_SLICE_RATIO,
) -> PreprocessedSample:
    """Single entry point for inference: path | bytes -> (tensor, display image, slice metadata)."""
    cfg = config or PreprocessConfig()
    loaded = load_unit_image(source, config=cfg, filename=filename, slice_index=slice_index, slice_ratio=slice_ratio)
    return PreprocessedSample(
        tensor=to_tensor(loaded.unit_image, cfg),
        display_rgb=unit_to_display(loaded.unit_image),
        slice_index_used=loaded.slice_index_used,
        total_slices=loaded.total_slices,
        source_format=loaded.source_format,
    )


__all__ = [
    "CLASS_LABELS",
    "DEFAULT_SLICE_RATIO",
    "SUPPORTED_EXTENSIONS",
    "CorruptImageError",
    "ImageSource",
    "InvalidSliceIndexError",
    "LoadedUnitImage",
    "PreprocessConfig",
    "PreprocessConfigError",
    "PreprocessError",
    "PreprocessedSample",
    "UnsupportedFormatError",
    "detect_format",
    "load_unit_image",
    "preprocess",
    "to_tensor",
    "unit_to_display",
]