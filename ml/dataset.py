"""PyTorch Dataset over {train,val,test}.csv: DATA_DIR/filepath -> shared.preprocessing -> (tensor, label_id, image_id)."""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Final, List, Mapping, NamedTuple, Optional, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from backend.config import get_settings
from ml.dataset_split import load_manifest
from ml.metadata_filter import LABEL_TO_ID
from shared.preprocessing import (
    DEFAULT_SLICE_RATIO,
    PreprocessConfig,
    PreprocessError,
    load_unit_image,
    to_tensor,
)

logger = logging.getLogger("ml.dataset")

SPLITS: Final[Tuple[str, ...]] = ("train", "val", "test")


# --------------------------------------------------------------------------- augmentation
@dataclass(frozen=True)
class AugmentationConfig:
    """Medically conservative augmentations. No vertical flips by design."""

    max_rotation_deg: float = 10.0
    hflip_prob: float = 0.5
    brightness_range: float = 0.10  # multiplicative factor in [1 - r, 1 + r]
    contrast_range: float = 0.10  # factor around the foreground mean in [1 - r, 1 + r]

    def __post_init__(self) -> None:
        if not 0.0 <= self.max_rotation_deg <= 30.0:
            raise ValueError(f"max_rotation_deg must be in [0, 30]; got {self.max_rotation_deg}")
        if not 0.0 <= self.hflip_prob <= 1.0:
            raise ValueError(f"hflip_prob must be in [0, 1]; got {self.hflip_prob}")
        for name in ("brightness_range", "contrast_range"):
            value = getattr(self, name)
            if not 0.0 <= value < 0.5:
                raise ValueError(f"{name} must be in [0, 0.5); got {value}")


def _uniform(lo: float, hi: float) -> float:
    """Uses torch's RNG so DataLoader workers get distinct seeds and torch.manual_seed gives reproducibility."""
    return float(torch.empty(1).uniform_(lo, hi).item())


def augment_unit_image(image: np.ndarray, aug: AugmentationConfig) -> np.ndarray:
    """float32 (H, W, 3) in [0, 1] -> augmented float32 (H, W, 3) in [0, 1]. Background (0) stays 0."""
    out = image
    if aug.max_rotation_deg > 0.0:
        h, w = out.shape[:2]
        angle = _uniform(-aug.max_rotation_deg, aug.max_rotation_deg)
        matrix = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
        out = cv2.warpAffine(
            out, matrix, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0
        )
    if aug.hflip_prob > 0.0 and _uniform(0.0, 1.0) < aug.hflip_prob:
        out = out[:, ::-1]  # horizontal (left-right) flip only
    if aug.brightness_range > 0.0 or aug.contrast_range > 0.0:
        foreground = out > 0.0
        if bool(foreground.any()):
            brightness = 1.0 + _uniform(-aug.brightness_range, aug.brightness_range)
            contrast = 1.0 + _uniform(-aug.contrast_range, aug.contrast_range)
            mean = float(out[foreground].mean())
            jittered = ((out - mean) * contrast + mean) * brightness
            out = np.where(foreground, jittered, 0.0)
    return np.ascontiguousarray(np.clip(out, 0.0, 1.0), dtype=np.float32)


# --------------------------------------------------------------------------- config / weights
def resolve_preprocess_config(config: Optional[PreprocessConfig] = None) -> PreprocessConfig:
    """Explicit config > PREPROCESS_CONFIG_PATH if the file exists > locked defaults."""
    if config is not None:
        cfg = config
    else:
        path = get_settings().preprocess_config_path
        if path.is_file():
            cfg = PreprocessConfig.from_json(path)
            logger.info("Loaded preprocessing config from %s", path)
        else:
            cfg = PreprocessConfig()
            logger.info("PREPROCESS_CONFIG_PATH not found (%s); using locked defaults.", path)
    expected = tuple(sorted(LABEL_TO_ID, key=LABEL_TO_ID.__getitem__))
    if cfg.class_labels != expected:
        raise ValueError(f"class_labels {cfg.class_labels} do not match LABEL_TO_ID order {expected}")
    return cfg


def class_weights_from_counts(counts: Mapping[str, int]) -> torch.Tensor:
    """Inverse-frequency weights w_c = N / (K * n_c), ordered by label_id (CN, MCI, AD). float32 (3,)."""
    labels = sorted(LABEL_TO_ID, key=LABEL_TO_ID.__getitem__)
    missing = [label for label in labels if label not in counts]
    if missing:
        raise ValueError(f"Class counts missing labels: {missing}")
    n = np.asarray([int(counts[label]) for label in labels], dtype=np.float64)
    if (n <= 0).any():
        empty = [label for label, c in zip(labels, n) if c <= 0]
        raise ValueError(f"Cannot compute inverse-frequency weights; classes with zero samples: {empty}")
    weights = n.sum() / (len(n) * n)
    return torch.tensor(weights, dtype=torch.float32)


def class_weights_from_summary(
    summary_path: Optional[Path] = None,
    *,
    split: str = "train",
    count_key: str = "scan_class_counts",
) -> torch.Tensor:
    """Read split_summary.json (Stage 2) -> inverse-frequency weights for `split` (default: train, per-scan counts)."""
    path = summary_path or (get_settings().processed_data_dir / "split_summary.json")
    if not path.is_file():
        raise FileNotFoundError(f"split_summary.json not found: {path}")
    try:
        payload: Dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        counts = payload["splits"][split][count_key]
    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        raise ValueError(f"Malformed split summary {path}: expected splits.{split}.{count_key} ({exc!r})") from exc
    return class_weights_from_counts(counts)


# --------------------------------------------------------------------------- dataset
class _Record(NamedTuple):
    subject_id: str
    image_id: str
    path: Path
    label_id: int


class T2SliceDataset(Dataset[Tuple[torch.Tensor, int, str]]):
    """Scan-level dataset. __getitem__ -> (float32 tensor (3, H, W), label_id, image_id)."""

    def __init__(
        self,
        csv_path: Path,
        *,
        data_dir: Optional[Path] = None,
        is_train: bool = False,
        config: Optional[PreprocessConfig] = None,
        augmentation: Optional[AugmentationConfig] = None,
        slice_ratio: float = DEFAULT_SLICE_RATIO,
        verify_files: bool = True,
    ) -> None:
        super().__init__()
        self.csv_path = Path(csv_path)
        self.data_dir = Path(data_dir) if data_dir is not None else get_settings().data_dir
        self.is_train = is_train
        self.config = resolve_preprocess_config(config)
        self.augmentation = augmentation or AugmentationConfig()
        self.slice_ratio = slice_ratio

        manifest = load_manifest(self.csv_path)  # validates columns, labels, label_id, duplicate image_id
        self._records: List[_Record] = [
            _Record(
                subject_id=str(row.subject_id),
                image_id=str(row.image_id),
                path=self.data_dir / str(row.filepath),
                label_id=int(row.label_id),
            )
            for row in manifest.itertuples(index=False)
        ]
        if verify_files:
            missing = [r for r in self._records if not r.path.is_file()]
            if missing:
                raise FileNotFoundError(
                    f"{len(missing)} scan file(s) listed in {self.csv_path.name} are missing under {self.data_dir}; "
                    f"e.g. {[str(r.path) for r in missing[:5]]}"
                )

    @classmethod
    def from_split(
        cls,
        split: str,
        *,
        data_dir: Optional[Path] = None,
        processed_dir: Optional[Path] = None,
        is_train: Optional[bool] = None,
        **kwargs: Any,
    ) -> "T2SliceDataset":
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}; got {split!r}")
        root = Path(data_dir) if data_dir is not None else get_settings().data_dir
        processed = Path(processed_dir) if processed_dir is not None else root / "processed"
        return cls(
            processed / f"{split}.csv",
            data_dir=root,
            is_train=(split == "train") if is_train is None else is_train,
            **kwargs,
        )

    def __len__(self) -> int:
        return len(self._records)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int, str]:
        record = self._records[index]
        try:
            loaded = load_unit_image(record.path, config=self.config, slice_ratio=self.slice_ratio)
        except PreprocessError as exc:
            raise type(exc)(f"{record.image_id} ({record.path}): {exc}") from exc
        image = augment_unit_image(loaded.unit_image, self.augmentation) if self.is_train else loaded.unit_image
        return to_tensor(image, self.config), record.label_id, record.image_id

    @property
    def labels(self) -> np.ndarray:
        return np.asarray([r.label_id for r in self._records], dtype=np.int64)

    @property
    def subject_ids(self) -> List[str]:
        return [r.subject_id for r in self._records]