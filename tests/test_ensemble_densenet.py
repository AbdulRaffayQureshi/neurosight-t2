"""DenseNet-121 build + Grad-CAM, soft-vote averaging, ensemble manifest IO and backend ensemble serving (CPU, offline)."""
from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn
from torchvision import models

from backend.inference import InferenceService, ModelNotLoadedError
from backend.schemas import PredictResponse
from ml.train_resnet import (
    PRIMARY_BACKBONE,
    build_model_entry,
    evaluate_probabilities,
    merge_models,
    set_backbone_trainable,
    weights_name,
)
from shared.gradcam_utils import (
    BACKBONES,
    ENSEMBLE_MANIFEST_NAME,
    CheckpointError,
    EnsembleGradCamEngine,
    GradCamEngine,
    build_resnet_model,
    ensemble_name,
    ensemble_probabilities,
    get_gradcam_target_layer,
    head_param_prefix,
    load_checkpoint,
    load_ensemble,
    predict_probabilities,
    save_checkpoint,
    save_ensemble_manifest,
)
from shared.preprocessing import PreprocessConfig, preprocess

CPU = torch.device("cpu")
LEGACY_RESPONSE_KEYS = {
    "predicted_class", "confidence", "probabilities", "slice_index_used", "total_slices",
    "original_slice_b64", "heatmap_only_b64", "gradcam_overlay_b64", "inference_ms", "model_version",
}
ENSEMBLE_EXTRA_KEYS = {"serving_mode", "ensemble_members", "member_probabilities", "heatmap_source"}


def _png_bytes(seed: int = 0) -> bytes:
    rng = np.random.default_rng(seed)
    buf = io.BytesIO()
    Image.fromarray(rng.integers(0, 255, size=(96, 96), dtype=np.uint8), mode="L").save(buf, format="PNG")
    return buf.getvalue()


def _tensor_and_display(seed: int = 0) -> Tuple[torch.Tensor, np.ndarray]:
    gen = torch.Generator().manual_seed(seed)
    tensor = torch.randn(3, 224, 224, generator=gen)
    display = np.random.default_rng(seed).integers(0, 255, size=(224, 224, 3), dtype=np.uint8)
    return tensor, display


# --------------------------------------------------------------------------- preprocess config compatibility
@pytest.mark.parametrize("backbone", BACKBONES)
def test_preprocess_config_accepts_every_backbone(backbone: str, tmp_path: Path) -> None:
    """Fails first if shared/preprocessing.py still carries a resnet-only backbone allowlist."""
    cfg = PreprocessConfig(model_backbone=backbone)
    path = tmp_path / "cfg.json"
    cfg.to_json(path)
    assert PreprocessConfig.from_json(path).model_backbone == backbone


# --------------------------------------------------------------------------- DenseNet-121 build
def test_backbones_registry_is_backward_compatible() -> None:
    assert BACKBONES[:2] == ("resnet18", "resnet50")
    assert "densenet121" in BACKBONES


def test_densenet121_head_and_forward() -> None:
    model = build_resnet_model("densenet121", num_classes=3, pretrained=False, dropout=0.3)
    head = model.classifier
    assert isinstance(head, nn.Sequential) and len(head) == 2
    assert isinstance(head[0], nn.Dropout) and head[0].p == pytest.approx(0.3)
    assert isinstance(head[1], nn.Linear) and (head[1].in_features, head[1].out_features) == (1024, 3)
    assert "classifier.1.weight" in model.state_dict()
    assert head_param_prefix(model) == "classifier."
    model.eval()
    with torch.no_grad():
        assert model(torch.randn(2, 3, 224, 224)).shape == (2, 3)


def test_densenet121_out_of_place_forward_matches_stock_forward() -> None:
    torch.manual_seed(0)
    model = build_resnet_model("densenet121", pretrained=False).eval()
    x = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        patched = model(x)
        stock = models.DenseNet.forward(model, x)
    assert torch.allclose(patched, stock, atol=1e-5)


@pytest.mark.parametrize("backbone", ["resnet18", "densenet121"])
def test_head_prefix_routing_and_trainable_toggle(backbone: str) -> None:
    model = build_resnet_model(backbone, pretrained=False)
    prefix = head_param_prefix(model)
    assert prefix == ("fc." if backbone == "resnet18" else "classifier.")
    set_backbone_trainable(model, False)
    for name, p in model.named_parameters():
        assert p.requires_grad == name.startswith(prefix), name
    set_backbone_trainable(model, True)
    assert all(p.requires_grad for p in model.parameters())


def test_gradcam_target_layer_routing() -> None:
    r = build_resnet_model("resnet18", pretrained=False)
    d = build_resnet_model("densenet121", pretrained=False)
    assert get_gradcam_target_layer(r) is r.layer4[-1]
    assert get_gradcam_target_layer(d) is d.features[-1]
    with pytest.raises(ValueError, match="layer4"):
        get_gradcam_target_layer(nn.Linear(2, 2))


def test_densenet121_checkpoint_roundtrip(tmp_path: Path) -> None:
    model = build_resnet_model("densenet121", pretrained=False)
    path = tmp_path / weights_name("densenet121")
    save_checkpoint(path, model, backbone="densenet121", val_macro_f1=0.5, epoch=3)
    loaded, meta = load_checkpoint(path, CPU)
    assert meta["model_backbone"] == "densenet121" and meta["epoch"] == 3
    x = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        assert torch.allclose(model.eval()(x), loaded(x), atol=1e-6)


def test_densenet121_gradcam_shapes_and_range() -> None:
    model = build_resnet_model("densenet121", pretrained=False).eval()
    tensor, display = _tensor_and_display(1)
    with GradCamEngine(model) as engine:
        cam = engine.compute_cam(tensor, 1)
        heat, overlay = engine(tensor, display, 2)
        with torch.no_grad():  # hooks must work under no_grad (backend path)
            heat2, _ = engine(tensor, display, 0)
    assert cam.shape == (224, 224) and cam.dtype == np.float32 and 0.0 <= cam.min() <= cam.max() <= 1.0
    for img in (heat, overlay, heat2):
        assert img.shape == (224, 224, 3) and img.dtype == np.uint8


# --------------------------------------------------------------------------- soft voting
def test_ensemble_probabilities_mean_and_weights() -> None:
    a = np.array([0.7, 0.2, 0.1])
    b = np.array([0.1, 0.5, 0.4])
    np.testing.assert_allclose(ensemble_probabilities([a, b]), [0.4, 0.35, 0.25])
    np.testing.assert_allclose(ensemble_probabilities([a, b], weights=[3, 1]), 0.75 * a + 0.25 * b)
    batch = ensemble_probabilities([np.stack([a, b]), np.stack([b, a])])
    assert batch.shape == (2, 3)
    np.testing.assert_allclose(batch.sum(axis=1), 1.0)
    np.testing.assert_allclose(batch[0], batch[1])


@pytest.mark.parametrize(
    "bad",
    [
        [],
        [np.array([0.5, 0.5, 0.0]), np.array([[0.5, 0.5, 0.0]])],  # shape mismatch
        [np.array([0.5, 0.5])],  # wrong class count
        [np.array([0.9, 0.9, 0.9])],  # does not sum to 1
        [np.array([1.5, -0.5, 0.0])],  # negative
        [np.array([np.nan, 0.5, 0.5])],
    ],
)
def test_ensemble_probabilities_rejects_invalid(bad: list) -> None:
    with pytest.raises(ValueError):
        ensemble_probabilities(bad)


def test_ensemble_probabilities_rejects_bad_weights() -> None:
    p = np.array([0.2, 0.3, 0.5])
    for w in ([1.0], [-1.0, 2.0], [0.0, 0.0]):
        with pytest.raises(ValueError):
            ensemble_probabilities([p, p], weights=w)


def test_ensemble_of_identical_members_equals_member_metrics() -> None:
    rng = np.random.default_rng(0)
    probs = rng.dirichlet(np.ones(3), size=9)
    labels = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2])
    subjects = [f"s{i}" for i in range(9)]
    single = evaluate_probabilities(subjects, labels, probs)
    ens = evaluate_probabilities(subjects, labels, ensemble_probabilities([probs, probs]))
    assert ens[1]["macro_f1"] == pytest.approx(single[1]["macro_f1"])
    assert ens[1]["confusion_matrix"] == single[1]["confusion_matrix"]


def test_ensemble_gradcam_is_normalised_mean_of_member_cams() -> None:
    r = build_resnet_model("resnet18", pretrained=False).eval()
    d = build_resnet_model("densenet121", pretrained=False).eval()
    tensor, display = _tensor_and_display(2)
    with GradCamEngine(r) as er, GradCamEngine(d) as ed:
        cr, cd = er.compute_cam(tensor, 1), ed.compute_cam(tensor, 1)
    with EnsembleGradCamEngine([r, d]) as ens:
        cam = ens.compute_cam(tensor, 1)
        heat, overlay = ens(tensor, display, 1)
    mean = (cr + cd) / 2.0
    lo, hi = mean.min(), mean.max()
    expected = (mean - lo) / (hi - lo) if hi - lo > 1e-8 else mean
    np.testing.assert_allclose(cam, expected, atol=1e-5)
    assert heat.shape == overlay.shape == (224, 224, 3) and heat.dtype == overlay.dtype == np.uint8
    with pytest.raises(ValueError):
        EnsembleGradCamEngine([r])


# --------------------------------------------------------------------------- metrics bookkeeping
def test_merge_models_drops_stale_ensemble_when_member_retrained(tmp_path: Path) -> None:
    metrics = tmp_path / "test_metrics.json"
    ens_name = ensemble_name(("resnet50", "densenet121"))
    metrics.write_text(json.dumps({"models": {
        "resnet50": {"kind": "single", "members": ["resnet50"]},
        "densenet121": {"kind": "single", "members": ["densenet121"]},
        ens_name: {"kind": "ensemble", "members": ["resnet50", "densenet121"]},
    }}), encoding="utf-8")
    merged = merge_models(metrics, "densenet121", {"kind": "single", "members": ["densenet121"], "new": True})
    assert ens_name not in merged and merged["densenet121"]["new"] is True and "resnet50" in merged
    # unrelated retrain keeps the ensemble
    merged2 = merge_models(metrics, "resnet18", {"kind": "single", "members": ["resnet18"]})
    assert ens_name in merged2


def test_build_model_entry_carries_required_fields() -> None:
    probs = np.array([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]])
    labels = np.array([0, 1, 2])
    scan, patient, n = evaluate_probabilities(["a", "b", "c"], labels, probs)
    entry = build_model_entry(name="resnet50", kind="single", members=["resnet50"], model_version="v",
                              patient_level=patient, scan_level=scan)
    assert n == 3 and PRIMARY_BACKBONE == "resnet50"
    assert set(entry["per_class_f1"]) == {"CN", "MCI", "AD"}
    assert np.array(entry["confusion_matrix"]).shape == (3, 3)
    assert {"macro_f1", "balanced_accuracy", "macro_roc_auc"} <= set(entry)
    json.dumps(entry)  # serialisable


# --------------------------------------------------------------------------- manifest IO
@pytest.fixture(scope="module")
def artifacts(tmp_path_factory: pytest.TempPathFactory) -> Dict[str, Path]:
    """resnet18 + densenet121 checkpoints, manifest, per-backbone configs (small/fast stand-in for resnet50)."""
    root = tmp_path_factory.mktemp("artifacts")
    torch.manual_seed(0)
    for bb in ("resnet18", "densenet121"):
        save_checkpoint(root / weights_name(bb), build_resnet_model(bb, pretrained=False),
                        backbone=bb, val_macro_f1=0.6, epoch=2)
        PreprocessConfig(model_backbone=bb).to_json(root / f"preprocessing_config.{bb}.json")
    save_ensemble_manifest(root / ENSEMBLE_MANIFEST_NAME, [
        {"backbone": "resnet18", "weights": weights_name("resnet18"), "val_macro_f1": 0.6, "epoch": 2},
        {"backbone": "densenet121", "weights": weights_name("densenet121"), "val_macro_f1": 0.6, "epoch": 2},
    ])
    return {
        "root": root,
        "manifest": root / ENSEMBLE_MANIFEST_NAME,
        "cfg_r18": root / "preprocessing_config.resnet18.json",
        "cfg_d121": root / "preprocessing_config.densenet121.json",
        "w_r18": root / weights_name("resnet18"),
        "w_d121": root / weights_name("densenet121"),
    }


def test_manifest_roundtrip_and_load_ensemble(artifacts: Dict[str, Path]) -> None:
    members, manifest = load_ensemble(artifacts["manifest"], CPU)
    assert [n for n, _ in members] == ["resnet18", "densenet121"]
    assert manifest["ensemble_name"] == "ensemble_resnet18_densenet121"
    assert all(not m.training for _, m in members)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda m: m["members"].__setitem__(0, {**m["members"][0], "weights": "../evil.pt"}),
        lambda m: m["members"].__setitem__(1, {**m["members"][1], "backbone": "resnet18"}),  # duplicate
        lambda m: m["members"].__setitem__(0, {**m["members"][0], "backbone": "vgg16"}),
        lambda m: m.__setitem__("members", m["members"][:1]),
        lambda m: m.__setitem__("combination", "hard_vote"),
        lambda m: m.__setitem__("class_labels", ["AD", "MCI", "CN"]),
    ],
)
def test_manifest_validation_rejects_bad_contracts(artifacts: Dict[str, Path], tmp_path: Path, mutate) -> None:
    manifest = json.loads(artifacts["manifest"].read_text(encoding="utf-8"))
    mutate(manifest)
    bad = tmp_path / ENSEMBLE_MANIFEST_NAME
    bad.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(CheckpointError):
        load_ensemble(bad, CPU)


def test_load_ensemble_fails_on_missing_or_mislabelled_member(artifacts: Dict[str, Path], tmp_path: Path) -> None:
    only_manifest = tmp_path / ENSEMBLE_MANIFEST_NAME
    only_manifest.write_text(artifacts["manifest"].read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(CheckpointError, match="missing"):
        load_ensemble(only_manifest, CPU)

    swapped = tmp_path / "swap"
    swapped.mkdir()
    (swapped / weights_name("resnet18")).write_bytes(artifacts["w_d121"].read_bytes())  # densenet under resnet18 name
    (swapped / weights_name("densenet121")).write_bytes(artifacts["w_d121"].read_bytes())
    (swapped / ENSEMBLE_MANIFEST_NAME).write_text(artifacts["manifest"].read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(CheckpointError, match="holds backbone"):
        load_ensemble(swapped / ENSEMBLE_MANIFEST_NAME, CPU)


# --------------------------------------------------------------------------- backend serving
def test_backend_loads_and_serves_ensemble(artifacts: Dict[str, Path]) -> None:
    svc = InferenceService(artifacts["cfg_r18"], artifacts["manifest"], device="cpu")
    svc.load()
    try:
        assert svc.model_loaded and svc.serving_mode == "ensemble"
        assert svc.backbone == "ensemble_resnet18_densenet121"
        assert svc.member_names == ["resnet18", "densenet121"]
        assert svc.model_version == "ensemble_resnet18_densenet121-t2-v1"

        png = _png_bytes(3)
        resp = svc.predict(png, "slice.png", None)
        body = resp.model_dump(mode="json")
        assert LEGACY_RESPONSE_KEYS | ENSEMBLE_EXTRA_KEYS == set(body)
        assert body["serving_mode"] == "ensemble" and body["heatmap_source"] == "member_mean"
        assert body["ensemble_members"] == ["resnet18", "densenet121"]

        # averaged probabilities == mean of independently computed member probabilities
        cfg = PreprocessConfig.from_json(artifacts["cfg_r18"])
        sample = preprocess(png, filename="slice.png", config=cfg)
        members, _ = load_ensemble(artifacts["manifest"], CPU)
        indep = [predict_probabilities(m, sample.tensor) for _, m in members]
        for (name, _), p in zip(members, indep):
            got = body["member_probabilities"][name]
            np.testing.assert_allclose([got["CN"], got["MCI"], got["AD"]], p, atol=1e-6)
        mean = np.mean(indep, axis=0)
        np.testing.assert_allclose([body["probabilities"][k] for k in ("CN", "MCI", "AD")], mean, atol=1e-6)
        assert body["predicted_class"] == ("CN", "MCI", "AD")[int(mean.argmax())]
        assert body["confidence"] == pytest.approx(float(mean.max()), abs=1e-6)
        for key in ("original_slice_b64", "heatmap_only_b64", "gradcam_overlay_b64"):
            assert not body[key].startswith("data:") and len(body[key]) > 100
    finally:
        svc.close()


@pytest.mark.parametrize("cfg_key,weights_key,backbone", [("cfg_d121", "w_d121", "densenet121"),
                                                          ("cfg_r18", "w_r18", "resnet18")])
def test_backend_single_backbone_response_is_unchanged(
    artifacts: Dict[str, Path], cfg_key: str, weights_key: str, backbone: str
) -> None:
    svc = InferenceService(artifacts[cfg_key], artifacts[weights_key], device="cpu")
    svc.load()
    try:
        assert svc.serving_mode == "single" and svc.backbone == backbone
        resp = svc.predict(_png_bytes(4), "slice.png", None)
        assert set(resp.model_dump(mode="json")) == LEGACY_RESPONSE_KEYS  # extension keys omitted
        assert set(json.loads(resp.model_dump_json())) == LEGACY_RESPONSE_KEYS
        assert resp.model_version == f"{backbone}-t2-v1"
    finally:
        svc.close()


def test_backend_degrades_when_manifest_missing(artifacts: Dict[str, Path], tmp_path: Path) -> None:
    svc = InferenceService(artifacts["cfg_r18"], tmp_path / ENSEMBLE_MANIFEST_NAME, device="cpu")
    svc.load()
    assert not svc.model_loaded
    with pytest.raises(ModelNotLoadedError):
        svc.predict(_png_bytes(), "slice.png", None)


def test_backend_backbone_mismatch_aborts_startup(artifacts: Dict[str, Path], tmp_path: Path) -> None:
    single = InferenceService(artifacts["cfg_r18"], artifacts["w_d121"], device="cpu")
    with pytest.raises(RuntimeError, match="Backbone mismatch"):
        single.load()
    foreign_cfg = tmp_path / "preprocessing_config.json"
    PreprocessConfig(model_backbone="resnet50").to_json(foreign_cfg)  # resnet50 is not a member of this ensemble
    ens = InferenceService(foreign_cfg, artifacts["manifest"], device="cpu")
    with pytest.raises(RuntimeError, match="not an ensemble member"):
        ens.load()


def test_backend_ensemble_member_failure_aborts_startup(artifacts: Dict[str, Path], tmp_path: Path) -> None:
    manifest = tmp_path / ENSEMBLE_MANIFEST_NAME
    manifest.write_text(artifacts["manifest"].read_text(encoding="utf-8"), encoding="utf-8")
    (tmp_path / weights_name("resnet18")).write_bytes(artifacts["w_r18"].read_bytes())  # densenet member absent
    svc = InferenceService(artifacts["cfg_r18"], manifest, device="cpu")
    with pytest.raises(CheckpointError):
        svc.load()


def test_predict_response_schema_single_mode_has_no_extension_keys() -> None:
    kwargs = dict(
        predicted_class="CN", confidence=0.5,
        probabilities={"CN": 0.5, "MCI": 0.3, "AD": 0.2},
        slice_index_used=0, total_slices=1, original_slice_b64="a", heatmap_only_b64="b",
        gradcam_overlay_b64="c", inference_ms=1.0, model_version="v",
    )
    assert set(PredictResponse(**kwargs).model_dump()) == LEGACY_RESPONSE_KEYS
    with_ext = PredictResponse(**kwargs, serving_mode="ensemble", ensemble_members=["a", "b"], heatmap_source="member_mean")
    dumped = with_ext.model_dump()
    assert "serving_mode" in dumped and "member_probabilities" not in dumped  # still omitted when None