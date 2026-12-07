"""Soft-voting ensemble evaluation (zero retraining) on the exact leakage-free `test.csv` split.

Loads `<backbone>_t2_best.pt` for each member from --artifacts_dir, averages member softmax probabilities per scan,
aggregates per subject (same code path as ml.train_resnet), then:
  * upserts `models[ensemble_<a>_<b>]` (+ ablation row) into test_metrics.json, backfilling any member entry that is missing,
  * writes `ensemble_manifest.json` (member checkpoint filenames next to it) consumed by backend/inference.py.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch import nn

from backend.config import get_settings
from ml.dataset import T2SliceDataset
from ml.dataset_split import LeakageError
from ml.train_resnet import (
    CONFIG_NAME,
    LABEL_NAMES,
    METRICS_NAME,
    build_model_entry,
    evaluate_probabilities,
    make_loader,
    predict_loader,
    weights_name,
    write_json_atomic,
)
from shared.gradcam_utils import (
    BACKBONES,
    DEFAULT_ENSEMBLE_MEMBERS,
    ENSEMBLE_COMBINATION,
    ENSEMBLE_MANIFEST_NAME,
    CheckpointError,
    ensemble_name,
    ensemble_probabilities,
    load_checkpoint,
    save_ensemble_manifest,
)
from shared.preprocessing import PreprocessConfig

logger = logging.getLogger("ml.eval_ensemble")


def _assert_subject_disjoint(data_dir: Path) -> None:
    """Re-verify zero patient leakage across train/val/test before reporting any test number."""
    processed = data_dir / "processed"
    sets: Dict[str, set] = {}
    for split in ("train", "val", "test"):
        path = processed / f"{split}.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Missing split file: {path}")
        sets[split] = set(pd.read_csv(path, usecols=["subject_id"])["subject_id"].astype(str))
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = sets[a] & sets[b]
        if overlap:
            raise LeakageError(f"{len(overlap)} subject_id(s) shared between {a} and {b}: {sorted(overlap)[:5]}")


def _upsert_ablation(rows: List[Dict[str, Any]], row: Dict[str, Any]) -> List[Dict[str, Any]]:
    kept = [r for r in rows if isinstance(r, dict) and r.get("backbone") != row["backbone"]]
    kept.append(row)
    return sorted(kept, key=lambda r: str(r["backbone"]))


def _read_metrics(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}
    return raw if isinstance(raw, dict) else {}


def evaluate_ensemble(
    *,
    data_dir: Path,
    artifacts_dir: Path,
    members: Sequence[str] = DEFAULT_ENSEMBLE_MEMBERS,
    batch_size: int = 32,
    num_workers: int = 2,
    seed: int = 42,
) -> Dict[str, Any]:
    members = list(members)
    if len(members) < 2 or len(set(members)) != len(members) or any(m not in BACKBONES for m in members):
        raise ValueError(f"--members needs >= 2 distinct backbones from {list(BACKBONES)}; got {members}")
    data_dir, artifacts_dir = Path(data_dir), Path(artifacts_dir)
    _assert_subject_disjoint(data_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    loaded: Dict[str, Tuple[nn.Module, Dict[str, Any]]] = {}
    for backbone in members:
        path = artifacts_dir / weights_name(backbone)
        if not path.is_file():
            raise ValueError(
                f"Missing checkpoint {path}. Train it first: python -m ml.train_resnet --backbone {backbone} --no_legacy_alias"
            )
        model, meta = load_checkpoint(path, device)
        if meta["model_backbone"] != backbone:
            raise CheckpointError(f"{path.name} holds {meta['model_backbone']!r}, expected {backbone!r}")
        loaded[backbone] = (model, meta)

    cfg_path = artifacts_dir / CONFIG_NAME
    cfg = PreprocessConfig.from_json(cfg_path) if cfg_path.is_file() else PreprocessConfig(model_backbone=members[0])
    dataset = T2SliceDataset.from_split("test", data_dir=data_dir, config=cfg)
    loader = make_loader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, seed=seed,
                         pin_memory=use_amp)

    member_probs: Dict[str, np.ndarray] = {}
    labels_ref: Optional[np.ndarray] = None
    ids_ref: Optional[List[str]] = None
    for backbone in members:
        probs, labels, ids, _ = predict_loader(loaded[backbone][0], loader, device, use_amp=use_amp)
        if labels_ref is None or ids_ref is None:
            labels_ref, ids_ref = labels, ids
        elif ids != ids_ref or not np.array_equal(labels, labels_ref):
            raise RuntimeError("Member predictions are not aligned on the same test scans.")
        member_probs[backbone] = probs
    assert labels_ref is not None

    name = ensemble_name(members)
    ens_probs = ensemble_probabilities([member_probs[b] for b in members])
    scan_level, patient_level, n_subjects = evaluate_probabilities(dataset.subject_ids, labels_ref, ens_probs)

    metrics_path = artifacts_dir / METRICS_NAME
    payload = _read_metrics(metrics_path)
    models_dict: Dict[str, Any] = {
        str(k): v for k, v in (payload.get("models") or {}).items() if isinstance(v, dict)
    }
    ablation: List[Dict[str, Any]] = [r for r in (payload.get("ablation_table") or []) if isinstance(r, dict)]

    for backbone in members:  # backfill member entries only if training did not record them
        if backbone in models_dict:
            continue
        m_scan, m_patient, _ = evaluate_probabilities(dataset.subject_ids, labels_ref, member_probs[backbone])
        meta = loaded[backbone][1]
        models_dict[backbone] = build_model_entry(
            name=backbone, kind="single", members=[backbone], model_version=f"{backbone}-t2-v1",
            patient_level=m_patient, scan_level=m_scan,
            extra={"checkpoint": weights_name(backbone), "best_epoch": int(meta["epoch"]),
                   "best_val_macro_f1": float(meta["val_macro_f1"])},
        )
        ablation = _upsert_ablation(ablation, {
            "backbone": backbone, "macro_f1": m_patient["macro_f1"], "macro_roc_auc": m_patient["macro_roc_auc"],
            "balanced_accuracy": m_patient["balanced_accuracy"], "best_val_macro_f1": float(meta["val_macro_f1"]),
            "epochs": None,
        })

    manifest = save_ensemble_manifest(
        artifacts_dir / ENSEMBLE_MANIFEST_NAME,
        [
            {
                "backbone": b,
                "weights": weights_name(b),
                "val_macro_f1": float(loaded[b][1]["val_macro_f1"]),
                "epoch": int(loaded[b][1]["epoch"]),
            }
            for b in members
        ],
    )
    models_dict[name] = build_model_entry(
        name=name, kind="ensemble", members=members, model_version=str(manifest["model_version"]),
        patient_level=patient_level, scan_level=scan_level,
        extra={"combination": ENSEMBLE_COMBINATION, "manifest": ENSEMBLE_MANIFEST_NAME},
    )
    ablation = _upsert_ablation(ablation, {
        "backbone": name, "macro_f1": patient_level["macro_f1"], "macro_roc_auc": patient_level["macro_roc_auc"],
        "balanced_accuracy": patient_level["balanced_accuracy"], "best_val_macro_f1": None, "epochs": None,
    })

    if not payload:  # standalone run without a prior ml.train_resnet metrics file
        payload = {
            "primary_model": members[0], "model_version": f"{members[0]}-t2-v1", "evaluation_level": "patient",
            "test_subjects": n_subjects, "test_scans": int(scan_level["n"]), "class_labels": list(LABEL_NAMES),
            "macro_f1": models_dict[members[0]]["macro_f1"],
            "balanced_accuracy": models_dict[members[0]]["balanced_accuracy"],
            "macro_roc_auc": models_dict[members[0]]["macro_roc_auc"],
            "confusion_matrix": models_dict[members[0]]["confusion_matrix"],
            "per_class_metrics": models_dict[members[0]]["per_class_metrics"],
        }
    payload["models"] = models_dict
    payload["ablation_table"] = ablation
    payload["ensemble"] = {
        "name": name, "members": members, "combination": ENSEMBLE_COMBINATION, "manifest": ENSEMBLE_MANIFEST_NAME,
    }
    write_json_atomic(metrics_path, payload)
    logger.info(
        "%s (patient-level, %d subjects / %d scans): macro_f1=%.4f balanced_acc=%.4f roc_auc=%s | wrote %s",
        name, n_subjects, int(scan_level["n"]), patient_level["macro_f1"], patient_level["balanced_accuracy"],
        patient_level["macro_roc_auc"], artifacts_dir,
    )
    return payload


def _parse_args(argv: Optional[Sequence[str]]) -> argparse.Namespace:
    settings = get_settings()
    p = argparse.ArgumentParser(description="Evaluate the soft-voting ensemble on the leakage-free test split.")
    p.add_argument("--members", nargs="+", choices=list(BACKBONES), default=list(DEFAULT_ENSEMBLE_MEMBERS))
    p.add_argument("--data_dir", type=Path, default=settings.data_dir)
    p.add_argument("--artifacts_dir", type=Path, default=settings.model_weights_path.parent)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = _parse_args(argv)
    try:
        evaluate_ensemble(
            data_dir=args.data_dir, artifacts_dir=args.artifacts_dir, members=args.members,
            batch_size=args.batch_size, num_workers=args.num_workers, seed=args.seed,
        )
    except (ValueError, OSError, LeakageError) as exc:  # CheckpointError is a ValueError subclass
        logger.error("%s: %s", type(exc).__name__, exc)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())