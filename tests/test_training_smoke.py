from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from typing import NamedTuple

import nibabel as nib
import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from ml import train_resnet
from ml.dataset_split import run_split
from ml.metadata_filter import LABEL_TO_ID, MANIFEST_COLUMNS
from shared.gradcam_utils import (
    CheckpointError,
    GradCamEngine,
    build_resnet_model,
    load_checkpoint,
    predict_probabilities,
    rgb_to_base64_png,
)
from shared.preprocessing import CLASS_LABELS, PreprocessConfig, preprocess

CPU = torch.device("cpu")
REQUIRED_METRIC_KEYS = {
    "primary_model", "model_backbone", "test_subjects", "test_scans", "macro_f1", "balanced_accuracy",
    "macro_roc_auc", "class_labels", "confusion_matrix", "per_class_metrics", "ablation_table",
    "scan_level", "patient_level", "epochs", "history",
}


class Trained(NamedTuple):
    data_dir: Path
    out_dir: Path
    scan: Path


def _volume(seed: int, shape: tuple = (24, 24, 12), border: int = 2) -> np.ndarray:
    rng = np.random.default_rng(seed)
    nx, ny, nz = shape
    xx, yy = np.ogrid[:nx, :ny]
    mask = (((xx - (nx - 1) / 2) / (0.4 * nx)) ** 2 + ((yy - (ny - 1) / 2) / (0.4 * ny)) ** 2) <= 1.0
    vol = np.zeros(shape, dtype=np.float32)
    for k in range(border, nz - border):
        vol[:, :, k] = mask * (100.0 + 10.0 * k + rng.uniform(0.0, 50.0, size=(nx, ny)))
    return vol


@pytest.fixture(scope="module")
def trained(tmp_path_factory: pytest.TempPathFactory) -> Trained:
    root = tmp_path_factory.mktemp("smoke")
    data_dir = root / "data"
    (data_dir / "raw").mkdir(parents=True)
    rows, counter = [], 0
    for label in ("CN", "MCI", "AD"):
        for i in range(10):
            subject = f"{label}_S_{i:03d}"
            for _ in range(2 if i % 3 == 0 else 1):  # some multi-scan subjects
                counter += 1
                rel = f"raw/I{counter}.nii.gz"
                nib.save(nib.Nifti1Image(_volume(counter), np.diag([2.0, 2.0, 2.0, 1.0])), str(data_dir / rel))
                rows.append(
                    {"subject_id": subject, "image_id": f"I{counter}", "filepath": rel, "label": label,
                     "label_id": LABEL_TO_ID[label], "sequence": "Axial T2-FLAIR"}
                )
    processed = data_dir / "processed"
    processed.mkdir()
    manifest = processed / "manifest.csv"
    pd.DataFrame(rows, columns=MANIFEST_COLUMNS).to_csv(manifest, index=False)
    run_split(manifest_path=manifest, output_dir=processed, seed=42)

    out_dir = root / "artifacts"
    rc = train_resnet.main(
        ["--backbone", "resnet18", "--no_pretrained", "--epochs", "1", "--warmup_epochs", "0",
         "--batch_size", "2", "--num_workers", "0", "--seed", "0",
         "--data_dir", str(data_dir), "--output_dir", str(out_dir)]
    )
    assert rc == 0
    return Trained(data_dir, out_dir, data_dir / "raw" / "I1.nii.gz")


# --------------------------------------------------------------------------- (a) training CLI
def test_training_emits_artifacts_and_metrics(trained: Trained) -> None:
    for name in ("resnet_t2_best.pt", "preprocessing_config.json", "test_metrics.json"):
        assert (trained.out_dir / name).is_file(), name

    assert PreprocessConfig.from_json(trained.out_dir / "preprocessing_config.json") == PreprocessConfig(
        model_backbone="resnet18"
    )
    metrics = json.loads((trained.out_dir / "test_metrics.json").read_text(encoding="utf-8"))
    assert REQUIRED_METRIC_KEYS <= set(metrics)
    assert metrics["primary_model"] == metrics["model_backbone"] == "resnet18"
    assert metrics["class_labels"] == list(CLASS_LABELS)
    assert metrics["epochs"] == 1 and len(metrics["history"]) == 1
    assert metrics["history"][0]["stage"] == "finetune"
    assert np.isfinite(metrics["history"][0]["train_loss"])
    for level in ("scan_level", "patient_level"):
        block = metrics[level]
        assert 0.0 <= block["macro_f1"] <= 1.0 and 0.0 <= block["balanced_accuracy"] <= 1.0
        assert set(block["per_class_metrics"]) == set(CLASS_LABELS)
        for entry in block["per_class_metrics"].values():
            assert {"precision", "recall", "f1"} <= set(entry)
    assert np.asarray(metrics["confusion_matrix"]).shape == (3, 3)
    assert int(np.sum(metrics["confusion_matrix"])) == metrics["test_subjects"]
    assert int(np.sum(metrics["scan_level"]["confusion_matrix"])) == metrics["test_scans"]
    assert metrics["test_scans"] >= metrics["test_subjects"] > 0
    assert [r["backbone"] for r in metrics["ablation_table"]] == ["resnet18"]


def test_cli_rejects_invalid_args_and_missing_data(tmp_path: Path) -> None:
    assert train_resnet.main(["--epochs", "1", "--warmup_epochs", "5", "--data_dir", str(tmp_path),
                              "--output_dir", str(tmp_path / "o")]) == 2
    assert train_resnet.main(["--no_pretrained", "--data_dir", str(tmp_path), "--output_dir", str(tmp_path / "o")]) == 2


def test_backbone_freeze_and_metric_helpers() -> None:
    model = build_resnet_model("resnet18", pretrained=False)
    train_resnet.set_backbone_trainable(model, False)
    assert {n for n, p in model.named_parameters() if p.requires_grad} == {"fc.1.weight", "fc.1.bias"}
    train_resnet.set_backbone_trainable(model, True)
    assert all(p.requires_grad for p in model.parameters())

    y = np.array([0, 0, 1, 1])
    probs = np.array([[0.9, 0.05, 0.05], [0.6, 0.3, 0.1], [0.2, 0.7, 0.1], [0.1, 0.8, 0.1]])
    m = train_resnet.compute_metrics(y, probs)
    assert m["per_class_roc_auc"]["AD"] is None
    assert m["macro_roc_auc"] == pytest.approx(1.0) and m["macro_f1"] == pytest.approx(1.0)
    assert m["confusion_matrix"] == [[2, 0, 0], [0, 2, 0], [0, 0, 0]]

    ids, labels, agg = train_resnet.aggregate_by_subject(
        ["b", "a", "a"], np.array([2, 0, 1]), np.array([[0.1, 0.1, 0.8], [0.8, 0.1, 0.1], [0.2, 0.6, 0.2]])
    )
    assert ids == ["a", "b"] and labels.tolist() == [1, 2]  # tie on subject 'a' -> higher severity
    np.testing.assert_allclose(agg, [[0.5, 0.35, 0.15], [0.1, 0.1, 0.8]])


# --------------------------------------------------------------------------- (b) checkpoint reload
def test_load_checkpoint_and_probabilities(trained: Trained) -> None:
    model, meta = load_checkpoint(trained.out_dir / "resnet_t2_best.pt", CPU)
    assert meta["model_backbone"] == "resnet18" and meta["class_labels"] == list(CLASS_LABELS)
    assert meta["epoch"] == 1 and 0.0 <= meta["val_macro_f1"] <= 1.0
    assert "model_state_dict" not in meta and model.training is False

    probs = predict_probabilities(model, preprocess(trained.scan).tensor)
    assert probs.shape == (3,) and np.isfinite(probs).all() and (probs >= 0).all()
    assert float(probs.sum()) == pytest.approx(1.0, abs=1e-6)


def test_load_checkpoint_rejects_tampered_files(trained: Trained, tmp_path: Path) -> None:
    ckpt = torch.load(trained.out_dir / "resnet_t2_best.pt", map_location="cpu", weights_only=True)

    bad_labels = tmp_path / "bad_labels.pt"
    torch.save({**ckpt, "class_labels": ["AD", "MCI", "CN"]}, bad_labels)
    with pytest.raises(CheckpointError, match="class_labels"):
        load_checkpoint(bad_labels, CPU)

    bad_backbone = tmp_path / "bad_backbone.pt"
    torch.save({**ckpt, "model_backbone": "vgg16"}, bad_backbone)
    with pytest.raises(CheckpointError, match="backbone"):
        load_checkpoint(bad_backbone, CPU)

    wrong_arch = tmp_path / "wrong_arch.pt"
    torch.save({**ckpt, "model_backbone": "resnet50"}, wrong_arch)
    with pytest.raises(CheckpointError, match="architecture"):
        load_checkpoint(wrong_arch, CPU)

    incomplete = tmp_path / "incomplete.pt"
    torch.save({"model_backbone": "resnet18"}, incomplete)
    with pytest.raises(CheckpointError, match="missing"):
        load_checkpoint(incomplete, CPU)

    garbage = tmp_path / "garbage.pt"
    garbage.write_bytes(b"not a checkpoint")
    with pytest.raises(CheckpointError):
        load_checkpoint(garbage, CPU)
    with pytest.raises(FileNotFoundError):
        load_checkpoint(tmp_path / "nope.pt", CPU)


# --------------------------------------------------------------------------- (c) Grad-CAM
def test_gradcam_engine_outputs(trained: Trained) -> None:
    model, _ = load_checkpoint(trained.out_dir / "resnet_t2_best.pt", CPU)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    sample = preprocess(trained.scan)

    with GradCamEngine(model) as engine:
        target = int(predict_probabilities(model, sample.tensor).argmax())
        with torch.no_grad():  # inference-time usage: engine re-enables grad internally
            heatmap, overlay = engine(sample.tensor, sample.display_rgb, target)
        cam = engine.compute_cam(sample.tensor, target)
        with pytest.raises(ValueError):
            engine(sample.tensor, sample.display_rgb, 3)
        with pytest.raises(ValueError):
            engine(sample.tensor, sample.display_rgb[:100], target)

    for arr in (heatmap, overlay):
        assert arr.shape == (224, 224, 3) and arr.dtype == np.uint8
    assert cam.shape == (224, 224) and cam.dtype == np.float32
    assert np.isfinite(cam).all() and float(cam.min()) >= 0.0 and float(cam.max()) <= 1.0
    assert not np.array_equal(overlay, sample.display_rgb)
    for key, value in model.state_dict().items():
        assert torch.equal(value, before[key]), f"{key} changed during Grad-CAM"

    for arr in (heatmap, overlay):
        b64 = rgb_to_base64_png(arr)
        raw = base64.b64decode(b64, validate=True)
        assert raw.startswith(b"\x89PNG\r\n\x1a\n")
        with Image.open(io.BytesIO(raw)) as img:
            img.load()
            assert img.size == (224, 224) and img.mode == "RGB"
            np.testing.assert_array_equal(np.asarray(img), arr)

    with pytest.raises(ValueError):
        rgb_to_base64_png(arr.astype(np.float32))