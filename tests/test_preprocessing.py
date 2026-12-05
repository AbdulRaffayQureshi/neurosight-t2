from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

import nibabel as nib
import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader

from ml.dataset import (
    AugmentationConfig,
    T2SliceDataset,
    augment_unit_image,
    class_weights_from_counts,
    class_weights_from_summary,
)
from ml.metadata_filter import LABEL_TO_ID, MANIFEST_COLUMNS
from shared.preprocessing import (
    CorruptImageError,
    InvalidSliceIndexError,
    PreprocessConfig,
    PreprocessConfigError,
    UnsupportedFormatError,
    load_unit_image,
    preprocess,
)

VOL_SHAPE = (40, 48, 30)
BORDER = 5
N_OCCUPIED = VOL_SHAPE[2] - 2 * BORDER  # 20 non-empty axial slices
SUFFIXES = [".nii.gz", ".nii", ".png", ".jpg"]

LOCKED_CONTRACT: Dict[str, object] = {
    "model_backbone": "resnet50",
    "input_size": [224, 224],
    "num_slices": 3,
    "slice_axis": "axial",
    "intensity_clip_percentiles": [1.0, 99.0],
    "normalize_mean": [0.485, 0.456, 0.406],
    "normalize_std": [0.229, 0.224, 0.225],
    "class_labels": ["CN", "MCI", "AD"],
}


# --------------------------------------------------------------------------- synthetic data helpers
def _make_volume(
    shape: tuple = VOL_SHAPE, border: int = BORDER, *, corrupt_voxels: bool = False, seed: int = 0
) -> np.ndarray:
    """Ellipsoid 'brain' with slice-dependent intensity, zero border slices, optional outlier/NaN/Inf voxels."""
    rng = np.random.default_rng(seed)
    nx, ny, nz = shape
    xx, yy = np.ogrid[:nx, :ny]
    mask = (((xx - (nx - 1) / 2) / (0.38 * nx)) ** 2 + ((yy - (ny - 1) / 2) / (0.38 * ny)) ** 2) <= 1.0
    vol = np.zeros(shape, dtype=np.float32)
    for k in range(border, nz - border):
        vol[:, :, k] = mask * (100.0 + 20.0 * k + rng.uniform(0.0, 30.0, size=(nx, ny)))
    if corrupt_voxels:
        mid, cx, cy = nz // 2, nx // 2, ny // 2
        vol[cx, cy, mid] = 1e6
        vol[cx + 1, cy, mid] = 5e6
        vol[cx - 1, cy, mid] = np.nan
        vol[cx - 2, cy, mid] = np.inf
    return vol


def _save_nifti(path: Path, volume: np.ndarray, affine: Optional[np.ndarray] = None) -> Path:
    img = nib.Nifti1Image(volume.astype(np.float32), np.diag([2.0, 2.0, 2.0, 1.0]) if affine is None else affine)
    img.set_data_dtype(np.float32)
    nib.save(img, str(path))
    return path


def _make_slice_u8(h: int = 64, w: int = 80, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.ogrid[:h, :w]
    mask = (((yy - (h - 1) / 2) / (0.4 * h)) ** 2 + ((xx - (w - 1) / 2) / (0.4 * w)) ** 2) <= 1.0
    return (mask * rng.integers(60, 220, size=(h, w))).astype(np.uint8)


def _save_2d(path: Path, arr: np.ndarray, *, rgb: bool = False) -> Path:
    Image.fromarray(np.stack([arr] * 3, axis=-1) if rgb else arr).save(path)
    return path


@pytest.fixture()
def assets(tmp_path: Path) -> Dict[str, Path]:
    vol = _make_volume(corrupt_voxels=True)
    arr = _make_slice_u8()
    return {
        ".nii.gz": _save_nifti(tmp_path / "vol.nii.gz", vol),
        ".nii": _save_nifti(tmp_path / "vol.nii", vol),
        ".png": _save_2d(tmp_path / "slice.png", arr),
        ".jpg": _save_2d(tmp_path / "slice.jpg", arr),
    }


# --------------------------------------------------------------------------- (a) output contract
@pytest.mark.parametrize("suffix", SUFFIXES)
def test_output_shape_dtype_finite(assets: Dict[str, Path], suffix: str) -> None:
    out = preprocess(assets[suffix])
    assert isinstance(out.tensor, torch.Tensor)
    assert out.tensor.shape == (3, 224, 224)
    assert out.tensor.dtype == torch.float32
    assert not torch.isnan(out.tensor).any()
    assert not torch.isinf(out.tensor).any()
    assert -2.12 <= float(out.tensor.min()) and float(out.tensor.max()) <= 2.65  # ImageNet-normalized [0, 1]
    assert out.display_rgb.shape == (224, 224, 3)
    assert out.display_rgb.dtype == np.uint8
    assert int(out.display_rgb.max()) > 0


def test_nifti_border_strip_and_default_middle_slice(assets: Dict[str, Path]) -> None:
    out = preprocess(assets[".nii.gz"])
    assert out.total_slices == N_OCCUPIED
    assert out.slice_index_used == 10  # floor(0.50 * 19 + 0.5)
    assert out.source_format == "nifti"
    assert preprocess(assets[".nii.gz"], slice_ratio=0.0).slice_index_used == 0
    assert preprocess(assets[".nii.gz"], slice_ratio=1.0).slice_index_used == N_OCCUPIED - 1


def test_stripped_index_is_independent_of_empty_borders(tmp_path: Path) -> None:
    vol = _make_volume()
    bordered = _save_nifti(tmp_path / "bordered.nii.gz", vol)
    cropped = _save_nifti(tmp_path / "cropped.nii.gz", vol[:, :, BORDER : VOL_SHAPE[2] - BORDER])
    for k in (0, 7, N_OCCUPIED - 1):
        a = load_unit_image(bordered, slice_index=k)
        b = load_unit_image(cropped, slice_index=k)
        assert a.total_slices == b.total_slices == N_OCCUPIED
        np.testing.assert_array_equal(a.unit_image, b.unit_image)


def test_boundary_slice_clamping(assets: Dict[str, Path]) -> None:
    lo = load_unit_image(assets[".nii.gz"], slice_index=0).unit_image
    np.testing.assert_array_equal(lo[..., 0], lo[..., 1])  # z-1 clamped to z
    assert not np.array_equal(lo[..., 1], lo[..., 2])
    hi = load_unit_image(assets[".nii.gz"], slice_index=N_OCCUPIED - 1).unit_image
    np.testing.assert_array_equal(hi[..., 1], hi[..., 2])  # z+1 clamped to z
    assert not np.array_equal(hi[..., 0], hi[..., 1])
    mid = load_unit_image(assets[".nii.gz"]).unit_image
    assert not np.array_equal(mid[..., 0], mid[..., 1]) and not np.array_equal(mid[..., 1], mid[..., 2])


def test_outlier_voxels_do_not_crush_contrast(assets: Dict[str, Path]) -> None:
    unit = load_unit_image(assets[".nii.gz"]).unit_image  # middle slice contains 1e6 / 5e6 / NaN / Inf voxels
    assert unit.dtype == np.float32
    assert float(unit.min()) >= 0.0 and float(unit.max()) <= 1.0
    center = unit[..., 1]
    assert float(np.median(center[center > 0])) > 0.2  # unclipped, median would be ~1e-4


def test_canonical_ras_reorientation(tmp_path: Path) -> None:
    vol = _make_volume()
    ras = _save_nifti(tmp_path / "ras.nii.gz", vol, np.diag([2.0, 2.0, 2.0, 1.0]))
    lps_x = _save_nifti(tmp_path / "flipped_x.nii.gz", vol[::-1].copy(), np.diag([-2.0, 2.0, 2.0, 1.0]))
    assert not np.array_equal(vol, vol[::-1])
    assert torch.equal(preprocess(ras).tensor, preprocess(lps_x).tensor)


def test_trailing_singleton_dimension_is_squeezed(tmp_path: Path) -> None:
    vol = _make_volume()
    v3 = _save_nifti(tmp_path / "v3.nii.gz", vol)
    v4 = _save_nifti(tmp_path / "v4.nii.gz", vol[..., None])
    assert torch.equal(preprocess(v3).tensor, preprocess(v4).tensor)


def test_custom_input_size_and_aspect_padding(assets: Dict[str, Path]) -> None:
    cfg = PreprocessConfig(input_size=(128, 160))
    for suffix in (".nii.gz", ".png"):
        assert preprocess(assets[suffix], config=cfg).tensor.shape == (3, 128, 160)


def test_2d_inputs_single_slice_semantics(assets: Dict[str, Path], tmp_path: Path) -> None:
    out = preprocess(assets[".png"])
    assert (out.slice_index_used, out.total_slices, out.source_format) == (0, 1, "image")
    assert preprocess(assets[".png"], slice_index=0).slice_index_used == 0
    with pytest.raises(InvalidSliceIndexError):
        preprocess(assets[".png"], slice_index=1)

    arr = _make_slice_u8()
    gray = _save_2d(tmp_path / "gray.png", arr)
    rgb = _save_2d(tmp_path / "rgb.png", arr, rgb=True)
    assert torch.equal(preprocess(gray).tensor, preprocess(rgb).tensor)

    p16 = tmp_path / "deep.png"
    Image.fromarray(arr.astype(np.uint16) * 200).save(p16)
    out16 = preprocess(p16)
    assert out16.tensor.shape == (3, 224, 224) and bool(torch.isfinite(out16.tensor).all())


# --------------------------------------------------------------------------- (b) path vs bytes parity
@pytest.mark.parametrize("suffix", SUFFIXES)
def test_path_and_bytes_are_identical(assets: Dict[str, Path], suffix: str) -> None:
    path = assets[suffix]
    from_path = preprocess(path)
    from_str = preprocess(str(path))
    from_bytes = preprocess(path.read_bytes(), filename=path.name)
    for other in (from_str, from_bytes):
        assert torch.equal(from_path.tensor, other.tensor)
        np.testing.assert_array_equal(from_path.display_rgb, other.display_rgb)
        assert (from_path.slice_index_used, from_path.total_slices) == (other.slice_index_used, other.total_slices)


def test_gz_and_plain_nifti_equivalent_and_magic_sniffing(assets: Dict[str, Path]) -> None:
    gz, plain = preprocess(assets[".nii.gz"]), preprocess(assets[".nii"])
    assert torch.equal(gz.tensor, plain.tensor)
    mislabeled = preprocess(assets[".nii.gz"].read_bytes(), filename="upload.nii")  # gzip bytes, .nii name
    assert torch.equal(gz.tensor, mislabeled.tensor)


# --------------------------------------------------------------------------- input validation errors
def test_unsupported_formats(tmp_path: Path) -> None:
    dcm = tmp_path / "scan.dcm"
    dcm.write_bytes(b"x")
    with pytest.raises(UnsupportedFormatError):
        preprocess(dcm)
    with pytest.raises(UnsupportedFormatError):
        preprocess(b"abc")  # bytes without filename
    with pytest.raises(UnsupportedFormatError):
        preprocess(b"abc", filename="scan.tiff")


@pytest.mark.parametrize(
    "name,payload",
    [
        ("bad.nii", b"not a nifti"),
        ("bad.nii.gz", b"\x1f\x8b" + b"junk" * 10),
        ("bad.png", b"\x89PNG\r\n\x1a\n" + b"junk"),
        ("bad.jpg", b"junk"),
    ],
)
def test_corrupt_payloads_raise_corrupt_image_error(name: str, payload: bytes) -> None:
    with pytest.raises(CorruptImageError):
        preprocess(payload, filename=name)


def test_degenerate_inputs_raise_corrupt_image_error(tmp_path: Path) -> None:
    empty_vol = _save_nifti(tmp_path / "empty.nii.gz", np.zeros(VOL_SHAPE, dtype=np.float32))
    flat_2d_nifti = tmp_path / "flat2d.nii.gz"
    nib.save(nib.Nifti1Image(np.ones((32, 32), dtype=np.float32), np.eye(4)), str(flat_2d_nifti))
    blank_png = _save_2d(tmp_path / "blank.png", np.zeros((32, 32), dtype=np.uint8))
    const_png = _save_2d(tmp_path / "const.png", np.full((32, 32), 255, dtype=np.uint8))
    for path in (empty_vol, flat_2d_nifti, blank_png, const_png):
        with pytest.raises(CorruptImageError):
            preprocess(path)


def test_invalid_slice_parameters(assets: Dict[str, Path]) -> None:
    path = assets[".nii.gz"]
    for bad in (N_OCCUPIED, -1, 999):
        with pytest.raises(InvalidSliceIndexError):
            preprocess(path, slice_index=bad)
    with pytest.raises(InvalidSliceIndexError):
        preprocess(path, slice_index=True)  # bool is not a slice index
    for bad_ratio in (-0.1, 1.5, float("nan")):
        with pytest.raises(InvalidSliceIndexError):
            preprocess(path, slice_ratio=bad_ratio)


# --------------------------------------------------------------------------- (c) PreprocessConfig round-trip
def test_config_json_roundtrip(tmp_path: Path) -> None:
    cfg = PreprocessConfig()
    path = tmp_path / "artifacts" / "preprocessing_config.json"
    text = cfg.to_json(path)

    assert json.loads(text) == LOCKED_CONTRACT
    assert json.loads(path.read_text(encoding="utf-8")) == LOCKED_CONTRACT
    assert PreprocessConfig.from_json(path) == cfg
    assert PreprocessConfig.from_json(str(path)) == cfg
    assert PreprocessConfig.from_json(text) == cfg
    assert PreprocessConfig.from_dict(json.loads(text)) == cfg
    custom = PreprocessConfig(model_backbone="resnet18")
    assert PreprocessConfig.from_json(custom.to_json()) == custom
    assert cfg.class_labels == tuple(sorted(LABEL_TO_ID, key=LABEL_TO_ID.__getitem__))


@pytest.mark.parametrize(
    "mutation",
    [
        {"class_labels": ["AD", "MCI", "CN"]},
        {"num_slices": 5},
        {"slice_axis": "coronal"},
        {"input_size": [224]},
        {"input_size": [224, 0]},
        {"intensity_clip_percentiles": [99.0, 1.0]},
        {"normalize_std": [0.2, 0.0, 0.2]},
        {"model_backbone": ""},
    ],
)
def test_config_rejects_invalid_values(mutation: Dict[str, object]) -> None:
    payload = dict(LOCKED_CONTRACT)
    payload.update(mutation)
    with pytest.raises(PreprocessConfigError):
        PreprocessConfig.from_dict(payload)


def test_config_rejects_bad_keys_files_and_json(tmp_path: Path) -> None:
    missing = {k: v for k, v in LOCKED_CONTRACT.items() if k != "slice_axis"}
    with pytest.raises(PreprocessConfigError, match="missing"):
        PreprocessConfig.from_dict(missing)
    with pytest.raises(PreprocessConfigError, match="unknown"):
        PreprocessConfig.from_dict({**LOCKED_CONTRACT, "slice_ratio": 0.5})
    with pytest.raises(PreprocessConfigError, match="not found"):
        PreprocessConfig.from_json(tmp_path / "nope.json")
    with pytest.raises(PreprocessConfigError, match="Invalid"):
        PreprocessConfig.from_json("{not json")


# --------------------------------------------------------------------------- (d) dataset / DataLoader / class weights
def _build_split_csv(tmp_path: Path) -> tuple[Path, Path]:
    data_dir = tmp_path / "data"
    labels = ["CN", "CN", "CN", "MCI", "MCI", "AD"]
    rows = []
    for i, label in enumerate(labels):
        rel = f"raw/I{i + 1}.nii.gz"
        (data_dir / "raw").mkdir(parents=True, exist_ok=True)
        _save_nifti(data_dir / rel, _make_volume(shape=(32, 32, 16), border=3, seed=i))
        rows.append(
            {
                "subject_id": f"S{i}",
                "image_id": f"I{i + 1}",
                "filepath": rel,
                "label": label,
                "label_id": LABEL_TO_ID[label],
                "sequence": "Axial T2-FLAIR",
            }
        )
    csv_path = tmp_path / "train.csv"
    pd.DataFrame(rows, columns=MANIFEST_COLUMNS).to_csv(csv_path, index=False)
    return csv_path, data_dir


def test_dataset_dataloader_batching(tmp_path: Path) -> None:
    csv_path, data_dir = _build_split_csv(tmp_path)
    ds = T2SliceDataset(csv_path, data_dir=data_dir, is_train=False, config=PreprocessConfig())
    assert len(ds) == 6
    assert ds.labels.tolist() == [0, 0, 0, 1, 1, 2]

    tensor, label_id, image_id = ds[0]
    assert tensor.shape == (3, 224, 224) and tensor.dtype == torch.float32
    assert (label_id, image_id) == (0, "I1")

    batches = list(DataLoader(ds, batch_size=4, shuffle=False, num_workers=0))
    assert [b[0].shape[0] for b in batches] == [4, 2]
    x, y, ids = batches[0]
    assert x.shape == (4, 3, 224, 224) and x.dtype == torch.float32
    assert y.dtype == torch.int64 and y.tolist() == [0, 0, 0, 1]
    assert list(ids) == ["I1", "I2", "I3", "I4"]
    assert all(bool(torch.isfinite(b[0]).all()) for b in batches)


def test_dataset_augmentation_only_in_train_mode(tmp_path: Path) -> None:
    csv_path, data_dir = _build_split_csv(tmp_path)
    cfg = PreprocessConfig()
    train = T2SliceDataset(csv_path, data_dir=data_dir, is_train=True, config=cfg)
    evald = T2SliceDataset(csv_path, data_dir=data_dir, is_train=False, config=cfg)

    torch.manual_seed(123)
    a = train[0][0]
    torch.manual_seed(123)
    b = train[0][0]
    assert torch.equal(a, b)  # reproducible under torch.manual_seed
    assert a.shape == (3, 224, 224) and bool(torch.isfinite(a).all())

    e = evald[0][0]
    assert not torch.equal(a, e)  # augmentation active
    assert torch.equal(e, evald[0][0])  # eval path deterministic


def test_augment_unit_image_properties() -> None:
    rng = np.random.default_rng(0)
    img = np.zeros((224, 224, 3), dtype=np.float32)
    img[60:160, 50:170, :] = rng.uniform(0.2, 0.9, size=(100, 120, 3)).astype(np.float32)

    identity = AugmentationConfig(max_rotation_deg=0.0, hflip_prob=0.0, brightness_range=0.0, contrast_range=0.0)
    np.testing.assert_array_equal(augment_unit_image(img, identity), img)

    hflip = AugmentationConfig(max_rotation_deg=0.0, hflip_prob=1.0, brightness_range=0.0, contrast_range=0.0)
    flipped = augment_unit_image(img, hflip)
    np.testing.assert_array_equal(flipped, img[:, ::-1])
    assert not np.array_equal(flipped, img[::-1])  # never a vertical flip

    jitter = AugmentationConfig(max_rotation_deg=0.0, hflip_prob=0.0, brightness_range=0.1, contrast_range=0.1)
    torch.manual_seed(0)
    out = augment_unit_image(img, jitter)
    assert out.dtype == np.float32 and out.shape == img.shape
    assert float(out.min()) >= 0.0 and float(out.max()) <= 1.0
    assert bool((out[img == 0] == 0).all())  # background untouched
    assert not np.array_equal(out, img)

    rot = AugmentationConfig(max_rotation_deg=10.0, hflip_prob=0.0, brightness_range=0.0, contrast_range=0.0)
    torch.manual_seed(1)
    rotated = augment_unit_image(img, rot)
    assert rotated.shape == img.shape and not np.array_equal(rotated, img)
    assert float(rotated[:5].max()) == 0.0  # zero-filled borders


def test_dataset_errors_and_from_split(tmp_path: Path) -> None:
    csv_path, data_dir = _build_split_csv(tmp_path)

    processed = data_dir / "processed"
    processed.mkdir(parents=True, exist_ok=True)
    (processed / "train.csv").write_bytes(csv_path.read_bytes())
    ds = T2SliceDataset.from_split("train", data_dir=data_dir, config=PreprocessConfig())
    assert ds.is_train is True and len(ds) == 6
    assert T2SliceDataset.from_split("train", data_dir=data_dir, config=PreprocessConfig(), is_train=False).is_train is False
    with pytest.raises(ValueError, match="split"):
        T2SliceDataset.from_split("dev", data_dir=data_dir, config=PreprocessConfig())

    (data_dir / "raw" / "I3.nii.gz").unlink()
    with pytest.raises(FileNotFoundError, match="I3"):
        T2SliceDataset(csv_path, data_dir=data_dir, config=PreprocessConfig())
    lazy = T2SliceDataset(csv_path, data_dir=data_dir, config=PreprocessConfig(), verify_files=False)
    with pytest.raises(FileNotFoundError):
        lazy[2]


def test_class_weights_inverse_frequency(tmp_path: Path) -> None:
    counts = {"CN": 60, "MCI": 30, "AD": 10}
    weights = class_weights_from_counts(counts)
    assert weights.dtype == torch.float32 and weights.shape == (3,)
    np.testing.assert_allclose(weights.numpy(), [100 / (3 * 60), 100 / (3 * 30), 100 / (3 * 10)], rtol=1e-6)
    assert float(weights[LABEL_TO_ID["AD"]]) > float(weights[LABEL_TO_ID["MCI"]]) > float(weights[LABEL_TO_ID["CN"]])

    summary = tmp_path / "split_summary.json"
    summary.write_text(json.dumps({"splits": {"train": {"scan_class_counts": counts}}}), encoding="utf-8")
    assert torch.equal(class_weights_from_summary(summary), weights)

    with pytest.raises(ValueError, match="zero"):
        class_weights_from_counts({"CN": 10, "MCI": 0, "AD": 5})
    with pytest.raises(ValueError, match="missing"):
        class_weights_from_counts({"CN": 10, "MCI": 5})
    with pytest.raises(ValueError, match="Malformed"):
        class_weights_from_summary(summary, split="val")
    with pytest.raises(FileNotFoundError):
        class_weights_from_summary(tmp_path / "nope.json")