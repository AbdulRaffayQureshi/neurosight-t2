"""ResNet-18/50 + DenseNet-121 trainer: warmup (head only) -> full fine-tune; best-by-val-Macro-F1; scan + patient-level test eval.

Outputs in --output_dir: `<backbone>_t2_best.pt`, `preprocessing_config.<backbone>.json`, `test_metrics.json` (per-model
entries merged under `models`), plus the legacy alias `resnet_t2_best.pt` + `preprocessing_config.json` (disable with
--no_legacy_alias for non-primary runs).
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import random
import shutil
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, Final, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from torch import nn
from torch.utils.data import DataLoader

from backend.config import get_settings
from ml.dataset import T2SliceDataset, class_weights_from_summary
from ml.dataset_split import subject_strat_labels
from ml.metadata_filter import LABEL_TO_ID
from shared.gradcam_utils import (
    BACKBONES,
    build_resnet_model,
    checkpoint_filename,
    head_attr_name,
    head_param_prefix,
    load_checkpoint,
    save_checkpoint,
)
from shared.preprocessing import PreprocessConfig

logger = logging.getLogger("ml.train_resnet")

WEIGHTS_NAME: Final[str] = "resnet_t2_best.pt"  # legacy alias = primary (resnet50) checkpoint served by default
CONFIG_NAME: Final[str] = "preprocessing_config.json"
METRICS_NAME: Final[str] = "test_metrics.json"
PRIMARY_BACKBONE: Final[str] = "resnet50"
LABEL_NAMES: Final[List[str]] = sorted(LABEL_TO_ID, key=LABEL_TO_ID.__getitem__)
LABEL_IDS: Final[List[int]] = [LABEL_TO_ID[n] for n in LABEL_NAMES]
LABEL_SMOOTHING: Final[float] = 0.05


def weights_name(backbone: str) -> str:
    """Backbone-specific checkpoint filename (`resnet18_t2_best.pt`, `resnet50_t2_best.pt`, `densenet121_t2_best.pt`)."""
    return checkpoint_filename(backbone)


def preprocess_config_name(backbone: str) -> str:
    """Per-backbone preprocessing config, used for single-model hot-swap (PREPROCESS_CONFIG_PATH)."""
    if backbone not in BACKBONES:
        raise ValueError(f"backbone must be one of {list(BACKBONES)}; got {backbone!r}")
    return f"preprocessing_config.{backbone}.json"


# --------------------------------------------------------------------------- utilities
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def set_backbone_trainable(model: nn.Module, trainable: bool) -> None:
    """trainable=False -> only the classification head (`fc.` / `classifier.`) receives gradients."""
    prefix = head_param_prefix(model)
    for name, param in model.named_parameters():
        param.requires_grad = trainable or name.startswith(prefix)


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    return value


json_safe = _json_safe


def write_json_atomic(path: Path, payload: Dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(_json_safe(payload), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _copy_atomic(src: Path, dst: Path) -> None:
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def make_loader(
    ds: T2SliceDataset, *, batch_size: int, shuffle: bool, num_workers: int, seed: int, pin_memory: bool
) -> DataLoader:
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=bool(shuffle and len(ds) > batch_size),
        persistent_workers=num_workers > 0,
        generator=generator if shuffle else None,
    )


# --------------------------------------------------------------------------- metrics
def _roc_auc_ovr(y_true: np.ndarray, probs: np.ndarray) -> Tuple[Optional[float], Dict[str, Optional[float]]]:
    """One-vs-rest AUC per class (None if the class has no positives or no negatives) and its macro mean."""
    per_class: Dict[str, Optional[float]] = {}
    for name, cid in LABEL_TO_ID.items():
        positives = y_true == cid
        if 0 < int(positives.sum()) < len(y_true):
            per_class[name] = float(roc_auc_score(positives.astype(int), probs[:, cid]))
        else:
            per_class[name] = None
    values = [v for v in per_class.values() if v is not None]
    return (float(np.mean(values)) if values else None), per_class


def compute_metrics(y_true: np.ndarray, probs: np.ndarray) -> Dict[str, Any]:
    """Macro metrics average over classes present in y_true; confusion matrix rows=true, cols=pred in [CN, MCI, AD]."""
    y_true = np.asarray(y_true, dtype=np.int64)
    preds = probs.argmax(axis=1)
    present = sorted(set(y_true.tolist()))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        macro_f1 = float(f1_score(y_true, preds, labels=present, average="macro", zero_division=0))
        balanced = float(balanced_accuracy_score(y_true, preds))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, preds, labels=LABEL_IDS, zero_division=0
    )
    macro_auc, per_class_auc = _roc_auc_ovr(y_true, probs)
    return {
        "n": int(len(y_true)),
        "macro_f1": macro_f1,
        "balanced_accuracy": balanced,
        "macro_roc_auc": macro_auc,
        "per_class_roc_auc": per_class_auc,
        "class_labels": list(LABEL_NAMES),
        "confusion_matrix": confusion_matrix(y_true, preds, labels=LABEL_IDS).tolist(),
        "per_class_metrics": {
            name: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i, name in enumerate(LABEL_NAMES)
        },
    }


def aggregate_by_subject(
    subject_ids: Sequence[str], labels: np.ndarray, probs: np.ndarray
) -> Tuple[List[str], np.ndarray, np.ndarray]:
    """Mean scan probabilities per subject; subject label = majority scan label (ties -> higher severity)."""
    frame = pd.DataFrame({"subject_id": list(subject_ids), "label_id": np.asarray(labels, dtype=np.int64)})
    strat = subject_strat_labels(frame)
    prob_frame = pd.DataFrame(probs, columns=["p0", "p1", "p2"])
    prob_frame["subject_id"] = list(subject_ids)
    mean = prob_frame.groupby("subject_id", sort=True).mean().loc[strat["subject_id"]]
    return (
        strat["subject_id"].tolist(),
        strat["strat_label_id"].to_numpy(dtype=np.int64),
        mean.to_numpy(dtype=np.float64),
    )


def evaluate_probabilities(
    subject_ids: Sequence[str], labels: np.ndarray, probs: np.ndarray
) -> Tuple[Dict[str, Any], Dict[str, Any], int]:
    """Scan probs -> (scan_level metrics, patient_level metrics, n_test_subjects). Shared by trainer and ensemble eval."""
    scan_level = compute_metrics(labels, probs)
    subjects, subject_labels, subject_probs = aggregate_by_subject(subject_ids, labels, probs)
    return scan_level, compute_metrics(subject_labels, subject_probs), len(subjects)


def build_model_entry(
    *,
    name: str,
    kind: str,
    members: Sequence[str],
    model_version: str,
    patient_level: Dict[str, Any],
    scan_level: Dict[str, Any],
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """One `models[name]` entry of test_metrics.json (patient-level headline metrics + full scan/patient detail)."""
    entry: Dict[str, Any] = {
        "name": name,
        "kind": kind,  # "single" | "ensemble"
        "members": list(members),
        "model_version": model_version,
        "evaluation_level": "patient",
        "macro_f1": patient_level["macro_f1"],
        "balanced_accuracy": patient_level["balanced_accuracy"],
        "macro_roc_auc": patient_level["macro_roc_auc"],
        "per_class_f1": {n: patient_level["per_class_metrics"][n]["f1"] for n in LABEL_NAMES},
        "per_class_metrics": patient_level["per_class_metrics"],
        "confusion_matrix": patient_level["confusion_matrix"],
        "class_labels": list(LABEL_NAMES),
        "scan_level": scan_level,
        "patient_level": patient_level,
    }
    if extra:
        entry.update(extra)
    return entry


# --------------------------------------------------------------------------- train / predict loops
def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: "torch.amp.GradScaler",
    device: torch.device,
    *,
    use_amp: bool,
    max_grad_norm: float,
    backbone_frozen: bool,
) -> float:
    model.train()
    if backbone_frozen:  # keep BatchNorm running stats of the pretrained backbone fixed
        head_name = head_attr_name(model)
        for name, child in model.named_children():
            if name != head_name:
                child.eval()
    params = [p for p in model.parameters() if p.requires_grad]
    loss_sum, seen = 0.0, 0
    for x, y, _ in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(x)
        loss = criterion(logits.float(), y)
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("Non-finite training loss; lower --lr or inspect inputs.")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(params, max_grad_norm)
        scaler.step(optimizer)
        scaler.update()
        loss_sum += float(loss.item()) * x.size(0)
        seen += x.size(0)
    return loss_sum / max(seen, 1)


@torch.no_grad()
def predict_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    use_amp: bool,
    criterion: Optional[nn.Module] = None,
) -> Tuple[np.ndarray, np.ndarray, List[str], float]:
    """-> (probs (N, 3) float64, labels (N,), image_ids, mean loss). Loader must be unshuffled."""
    model.eval()
    probs: List[np.ndarray] = []
    labels: List[np.ndarray] = []
    ids: List[str] = []
    loss_sum, seen = 0.0, 0
    for x, y, image_ids in loader:
        x = x.to(device, non_blocking=True)
        y_dev = y.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(x)
        logits = logits.float()
        if criterion is not None:
            loss_sum += float(criterion(logits, y_dev).item()) * x.size(0)
        probs.append(torch.softmax(logits, dim=1).cpu().numpy().astype(np.float64))
        labels.append(y.numpy().astype(np.int64))
        ids.extend(str(i) for i in image_ids)
        seen += x.size(0)
    return np.concatenate(probs), np.concatenate(labels), ids, loss_sum / max(seen, 1)


def _build_optimizer(model: nn.Module, lr: float, weight_decay: float) -> torch.optim.Optimizer:
    return torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=weight_decay)


def _merge_ablation(metrics_path: Path, row: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if metrics_path.is_file():
        try:
            previous = json.loads(metrics_path.read_text(encoding="utf-8")).get("ablation_table", [])
            rows = [r for r in previous if isinstance(r, dict) and r.get("backbone") != row["backbone"]]
        except (json.JSONDecodeError, AttributeError, OSError):
            rows = []
    rows.append(row)
    return sorted(rows, key=lambda r: str(r["backbone"]))


def merge_models(metrics_path: Path, name: str, entry: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Upsert `models[name]`, keep other models, drop ensemble entries made stale by retraining a member."""
    models: Dict[str, Dict[str, Any]] = {}
    if metrics_path.is_file():
        try:
            previous = json.loads(metrics_path.read_text(encoding="utf-8")).get("models", {})
            if isinstance(previous, dict):
                models = {str(k): v for k, v in previous.items() if isinstance(v, dict)}
        except (json.JSONDecodeError, AttributeError, OSError):
            models = {}
    if entry.get("kind") != "ensemble":
        models = {
            k: v for k, v in models.items() if not (v.get("kind") == "ensemble" and name in (v.get("members") or []))
        }
    models[name] = entry
    return models


# --------------------------------------------------------------------------- orchestration
def _validate_args(args: argparse.Namespace) -> None:
    if args.epochs < 1:
        raise ValueError("--epochs must be >= 1")
    if not 0 <= args.warmup_epochs <= args.epochs:
        raise ValueError("--warmup_epochs must satisfy 0 <= warmup_epochs <= epochs")
    if args.batch_size < 1 or args.num_workers < 0:
        raise ValueError("--batch_size must be >= 1 and --num_workers >= 0")
    if args.lr <= 0 or args.weight_decay < 0 or args.max_grad_norm <= 0:
        raise ValueError("--lr and --max_grad_norm must be > 0; --weight_decay >= 0")
    if args.patience < 0:
        raise ValueError("--patience must be >= 0 (0 disables early stopping)")


def train(args: argparse.Namespace) -> Dict[str, Any]:
    _validate_args(args)
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    data_dir, output_dir = Path(args.data_dir), Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    pin = device.type == "cuda"
    logger.info("device=%s amp_fp16=%s backbone=%s pretrained=%s", device, use_amp, args.backbone, not args.no_pretrained)

    cfg = PreprocessConfig(model_backbone=args.backbone)
    datasets = {s: T2SliceDataset.from_split(s, data_dir=data_dir, config=cfg) for s in ("train", "val", "test")}
    loaders = {
        "train": make_loader(datasets["train"], batch_size=args.batch_size, shuffle=True,
                             num_workers=args.num_workers, seed=args.seed, pin_memory=pin),
        "val": make_loader(datasets["val"], batch_size=args.batch_size, shuffle=False,
                           num_workers=args.num_workers, seed=args.seed, pin_memory=pin),
        "test": make_loader(datasets["test"], batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, seed=args.seed, pin_memory=pin),
    }

    weights = class_weights_from_summary(data_dir / "processed" / "split_summary.json").to(device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=LABEL_SMOOTHING)
    logger.info("class weights [CN, MCI, AD] = %s", [round(float(w), 4) for w in weights.cpu()])

    model = build_resnet_model(args.backbone, num_classes=len(LABEL_NAMES),
                               pretrained=not args.no_pretrained, dropout=args.dropout).to(device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    frozen = args.warmup_epochs > 0
    set_backbone_trainable(model, not frozen)
    optimizer = _build_optimizer(model, args.lr, args.weight_decay)
    scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None
    if not frozen:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs - args.warmup_epochs))

    best_path = output_dir / weights_name(args.backbone)
    best_f1, best_epoch, stale = -1.0, 0, 0
    history: List[Dict[str, Any]] = []

    for epoch in range(1, args.epochs + 1):
        if frozen and epoch > args.warmup_epochs:  # warmup -> full fine-tuning
            frozen = False
            set_backbone_trainable(model, True)
            optimizer = _build_optimizer(model, args.lr, args.weight_decay)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(1, args.epochs - args.warmup_epochs)
            )
        started = time.time()
        lr_now = float(optimizer.param_groups[0]["lr"])
        train_loss = train_one_epoch(
            model, loaders["train"], criterion, optimizer, scaler, device,
            use_amp=use_amp, max_grad_norm=args.max_grad_norm, backbone_frozen=frozen,
        )
        if scheduler is not None:
            scheduler.step()
        probs, labels, _, val_loss = predict_loader(model, loaders["val"], device, use_amp=use_amp, criterion=criterion)
        val = compute_metrics(labels, probs)
        history.append(
            {
                "epoch": epoch,
                "stage": "warmup" if frozen else "finetune",
                "lr": lr_now,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_macro_f1": val["macro_f1"],
                "val_balanced_accuracy": val["balanced_accuracy"],
                "seconds": round(time.time() - started, 2),
            }
        )
        logger.info("epoch %d/%d [%s] train_loss=%.4f val_loss=%.4f val_macro_f1=%.4f",
                    epoch, args.epochs, history[-1]["stage"], train_loss, val_loss, val["macro_f1"])

        if val["macro_f1"] > best_f1:
            best_f1, best_epoch, stale = float(val["macro_f1"]), epoch, 0
            save_checkpoint(best_path, model, backbone=args.backbone, val_macro_f1=best_f1,
                            epoch=epoch, dropout=args.dropout)
        elif not frozen:
            stale += 1
            if args.patience > 0 and stale >= args.patience:
                logger.info("Early stopping at epoch %d (no val Macro F1 gain for %d epochs).", epoch, stale)
                break

    if best_epoch == 0:
        raise RuntimeError("No checkpoint was saved.")

    best_model, meta = load_checkpoint(best_path, device)
    if meta["model_backbone"] != args.backbone:
        raise RuntimeError("Reloaded checkpoint backbone mismatch.")
    probs, labels, _, _ = predict_loader(best_model, loaders["test"], device, use_amp=use_amp)
    scan_level, patient_level, n_subjects = evaluate_probabilities(datasets["test"].subject_ids, labels, probs)

    # Artifacts: per-backbone config always; legacy alias (+ canonical config) only for the primary run.
    cfg.to_json(output_dir / preprocess_config_name(args.backbone))
    if not args.no_legacy_alias:
        _copy_atomic(best_path, output_dir / WEIGHTS_NAME)
        cfg.to_json(output_dir / CONFIG_NAME)
    elif not (output_dir / CONFIG_NAME).is_file():
        cfg.to_json(output_dir / CONFIG_NAME)  # keep ml.eval_ensemble / backend bootstrappable on a fresh dir

    metrics_path = output_dir / METRICS_NAME
    model_version = f"{args.backbone}-t2-v1"
    ablation_row = {
        "backbone": args.backbone,
        "macro_f1": patient_level["macro_f1"],
        "macro_roc_auc": patient_level["macro_roc_auc"],
        "balanced_accuracy": patient_level["balanced_accuracy"],
        "best_val_macro_f1": best_f1,
        "epochs": len(history),
    }
    entry = build_model_entry(
        name=args.backbone,
        kind="single",
        members=[args.backbone],
        model_version=model_version,
        patient_level=patient_level,
        scan_level=scan_level,
        extra={
            "checkpoint": weights_name(args.backbone),
            "pretrained": not args.no_pretrained,
            "best_epoch": best_epoch,
            "best_val_macro_f1": best_f1,
            "epochs": int(args.epochs),
            "epochs_completed": len(history),
            "warmup_epochs": int(args.warmup_epochs),
            "seed": int(args.seed),
        },
    )
    merged_models = merge_models(metrics_path, args.backbone, entry)
    ablation = [
        r for r in _merge_ablation(metrics_path, ablation_row)
        if not (str(r["backbone"]).startswith("ensemble_") and str(r["backbone"]) not in merged_models)
    ]
    payload: Dict[str, Any] = {
        "primary_model": args.backbone,
        "model_version": model_version,
        "evaluation_level": "patient",
        "test_subjects": n_subjects,
        "test_scans": int(scan_level["n"]),
        "macro_f1": patient_level["macro_f1"],
        "balanced_accuracy": patient_level["balanced_accuracy"],
        "macro_roc_auc": patient_level["macro_roc_auc"],
        "class_labels": list(LABEL_NAMES),
        "confusion_matrix": patient_level["confusion_matrix"],
        "per_class_metrics": patient_level["per_class_metrics"],
        "ablation_table": ablation,
        "models": merged_models,
        "scan_level": scan_level,
        "patient_level": patient_level,
        "model_backbone": args.backbone,
        "pretrained": not args.no_pretrained,
        "epochs": int(args.epochs),
        "epochs_completed": len(history),
        "warmup_epochs": int(args.warmup_epochs),
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_f1,
        "seed": int(args.seed),
        "history": history,
    }
    write_json_atomic(metrics_path, payload)
    logger.info("Test (patient-level): macro_f1=%.4f balanced_acc=%.4f roc_auc=%s | wrote %s",
                patient_level["macro_f1"], patient_level["balanced_accuracy"],
                patient_level["macro_roc_auc"], output_dir)
    return payload


def _parse_args(argv: Optional[Sequence[str]]) -> argparse.Namespace:
    settings = get_settings()
    p = argparse.ArgumentParser(description="Fine-tune ResNet-18/50 or DenseNet-121 on ADNI T2 2.5D slices.")
    p.add_argument("--backbone", choices=list(BACKBONES), default="resnet50")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--warmup_epochs", type=int, default=2, help="Epochs with frozen backbone (head only).")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=1e-2)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--patience", type=int, default=8, help="Early-stop patience in fine-tune epochs; 0 disables.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--no_pretrained", action="store_true", help="Random init (offline tests).")
    p.add_argument(
        "--no_legacy_alias",
        action="store_true",
        help="Do not (over)write resnet_t2_best.pt / preprocessing_config.json. Use for non-primary runs.",
    )
    p.add_argument("--data_dir", type=Path, default=settings.data_dir)
    p.add_argument("--output_dir", type=Path, default=settings.model_weights_path.parent)
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = _parse_args(argv)
    try:
        train(args)
    except (ValueError, OSError) as exc:  # SplitError, PreprocessError, CheckpointError, missing files, download errors
        logger.error("%s: %s", type(exc).__name__, exc)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())