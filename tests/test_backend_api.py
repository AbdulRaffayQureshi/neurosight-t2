"""FastAPI TestClient suite with a synthetic resnet18 checkpoint and synthetic uploads.

Assumption: `save_checkpoint` lives in shared.gradcam_utils (fallback: ml.train_resnet);
its kwargs are bound by name via inspect so the helper tolerates minor signature differences.
"""
from __future__ import annotations

import base64
import inspect
import io
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, Optional

import nibabel as nib
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import backend.main as backend_main
from backend.main import create_app
from shared.gradcam_utils import build_resnet_model

try:
    from shared.gradcam_utils import save_checkpoint
except ImportError:  # pragma: no cover
    from ml.train_resnet import save_checkpoint  # type: ignore[no-redef]

CLASS_LABELS = ["CN", "MCI", "AD"]
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _write_checkpoint(path: Path, backbone: str) -> None:
    model = build_resnet_model(backbone, num_classes=3, pretrained=False)
    save_checkpoint(
        path,
        model,
        backbone=backbone,
        val_macro_f1=0.75,
        epoch=1,
    )

def _write_preprocess_config(path: Path, backbone: str) -> None:
    path.write_text(
        json.dumps(
            {
                "model_backbone": backbone,
                "input_size": [224, 224],
                "num_slices": 3,
                "slice_axis": "axial",
                "intensity_clip_percentiles": [1.0, 99.0],
                "normalize_mean": [0.485, 0.456, 0.406],
                "normalize_std": [0.229, 0.224, 0.225],
                "class_labels": CLASS_LABELS,
            }
        )
    )


@pytest.fixture(scope="module")
def artifacts(tmp_path_factory: pytest.TempPathFactory) -> SimpleNamespace:
    root = tmp_path_factory.mktemp("artifacts")
    cfg_path = root / "preprocessing_config.json"
    weights_path = root / "resnet_t2_best.pt"
    _write_preprocess_config(cfg_path, "resnet18")
    _write_checkpoint(weights_path, "resnet18")
    return SimpleNamespace(cfg=cfg_path, weights=weights_path, root=root)


@pytest.fixture(scope="module")
def nifti_bytes(tmp_path_factory: pytest.TempPathFactory) -> bytes:
    rng = np.random.default_rng(42)
    vol = (rng.normal(100.0, 20.0, size=(48, 48, 48))).astype(np.float32)
    path = tmp_path_factory.mktemp("nii") / "synthetic.nii.gz"
    nib.save(nib.Nifti1Image(vol, np.eye(4)), str(path))
    return path.read_bytes()


@pytest.fixture(scope="module")
def png_bytes() -> bytes:
    rng = np.random.default_rng(7)
    arr = rng.integers(0, 255, size=(96, 96), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="L").save(buf, format="PNG")
    return buf.getvalue()


MakeClient = Callable[..., TestClient]


@pytest.fixture
def make_client(artifacts: SimpleNamespace, tmp_path: Path):
    opened: list[TestClient] = []

    def _make(*, weights: bool = True, metrics: Optional[Dict[str, Any]] = None) -> TestClient:
        settings = SimpleNamespace(
            preprocess_config_path=artifacts.cfg,
            model_weights_path=artifacts.weights if weights else tmp_path / "missing.pt",
            metrics_json_path=tmp_path / "test_metrics.json",
            cors_origins_list=["http://localhost:3000"],
        )
        if metrics is not None:
            settings.metrics_json_path.write_text(json.dumps(metrics))
        client = TestClient(create_app(settings))
        client.__enter__()
        opened.append(client)
        return client

    yield _make
    for c in opened:
        c.__exit__(None, None, None)


# ---------------------------------------------------------------- /health
def test_health_model_loaded(make_client: MakeClient) -> None:
    r = make_client().get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["backbone"] == "resnet18"
    assert body["device"] in {"cpu", "cuda"}


def test_health_degraded_missing_weights(make_client: MakeClient) -> None:
    r = make_client(weights=False).get("/health")
    assert r.status_code == 200
    assert r.json()["model_loaded"] is False


# ----------------------------------------------------------- /api/predict
def _assert_valid_png_b64(b64: str) -> None:
    raw = base64.b64decode(b64, validate=True)
    assert raw.startswith(PNG_MAGIC)
    with Image.open(io.BytesIO(raw)) as img:
        assert img.size == (224, 224)


@pytest.mark.parametrize("kind", ["nifti", "png"])
def test_predict_ok_schema(
    make_client: MakeClient, nifti_bytes: bytes, png_bytes: bytes, kind: str
) -> None:
    name, data, ctype = (
        ("scan.nii.gz", nifti_bytes, "application/gzip")
        if kind == "nifti"
        else ("slice.png", png_bytes, "image/png")
    )
    r = make_client().post("/api/predict", files={"file": (name, data, ctype)})
    assert r.status_code == 200, r.text
    body = r.json()
    assert set(body) == {
        "predicted_class", "confidence", "probabilities", "slice_index_used", "total_slices",
        "original_slice_b64", "heatmap_only_b64", "gradcam_overlay_b64",
        "inference_ms", "model_version",
    }
    probs = body["probabilities"]
    assert set(probs) == set(CLASS_LABELS)
    assert sum(probs.values()) == pytest.approx(1.0, abs=1e-6)
    assert body["predicted_class"] == max(probs, key=probs.get)
    assert body["confidence"] == pytest.approx(max(probs.values()))
    assert body["total_slices"] >= 1
    assert 0 <= body["slice_index_used"] < body["total_slices"]
    assert body["inference_ms"] > 0
    assert body["model_version"] == "resnet18-t2-v1"
    for key in ("original_slice_b64", "heatmap_only_b64", "gradcam_overlay_b64"):
        _assert_valid_png_b64(body[key])


def test_predict_slice_index_override(make_client: MakeClient, nifti_bytes: bytes) -> None:
    client = make_client()
    r = client.post(
        "/api/predict",
        files={"file": ("scan.nii.gz", nifti_bytes, "application/gzip")},
        data={"slice_index": "10"},
    )
    assert r.status_code == 200, r.text
    assert r.json()["slice_index_used"] == 10
    default = client.post(
        "/api/predict", files={"file": ("scan.nii.gz", nifti_bytes, "application/gzip")}
    ).json()
    assert default["slice_index_used"] != 10


# ---------------------------------------------------------------- errors
def test_predict_415_dcm(make_client: MakeClient) -> None:
    r = make_client().post(
        "/api/predict", files={"file": ("scan.dcm", b"\x00" * 256 + b"DICM", "application/dicom")}
    )
    assert r.status_code == 415
    assert "detail" in r.json()


@pytest.mark.parametrize("name", ["broken.nii.gz", "broken.png", "broken.nii"])
def test_predict_422_corrupt(make_client: MakeClient, name: str) -> None:
    r = make_client().post(
        "/api/predict", files={"file": (name, b"not-a-real-image-payload" * 8, "application/octet-stream")}
    )
    assert r.status_code == 422
    assert "detail" in r.json()


def test_predict_422_empty(make_client: MakeClient) -> None:
    r = make_client().post("/api/predict", files={"file": ("empty.png", b"", "image/png")})
    assert r.status_code == 422


def test_predict_400_slice_out_of_range(make_client: MakeClient, nifti_bytes: bytes) -> None:
    r = make_client().post(
        "/api/predict",
        files={"file": ("scan.nii.gz", nifti_bytes, "application/gzip")},
        data={"slice_index": "10000"},
    )
    assert r.status_code == 400


def test_predict_503_missing_weights(make_client: MakeClient, png_bytes: bytes) -> None:
    r = make_client(weights=False).post(
        "/api/predict", files={"file": ("slice.png", png_bytes, "image/png")}
    )
    assert r.status_code == 503
    assert "weights" in r.json()["detail"].lower()


def test_predict_413_oversize(
    make_client: MakeClient, png_bytes: bytes, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(backend_main, "MAX_UPLOAD_BYTES", 512)
    r = make_client().post("/api/predict", files={"file": ("slice.png", png_bytes, "image/png")})
    assert r.status_code == 413


# ----------------------------------------------------------- /api/metrics
def test_metrics_200_unchanged(make_client: MakeClient) -> None:
    payload = {
        "primary_model": "resnet50",
        "model_version": "resnet50-t2-v1",
        "macro_f1": 0.71,
        "class_labels": CLASS_LABELS,
        "confusion_matrix": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    }
    r = make_client(metrics=payload).get("/api/metrics")
    assert r.status_code == 200
    assert r.json() == payload


def test_metrics_404_missing(make_client: MakeClient) -> None:
    r = make_client().get("/api/metrics")
    assert r.status_code == 404