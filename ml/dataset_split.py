"""Deterministic subject-level stratified 70/15/15 split with a hard zero-overlap guarantee."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import logging
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd
from sklearn.model_selection import train_test_split

from backend.config import get_settings
from ml.metadata_filter import LABEL_TO_ID, MANIFEST_COLUMNS

logger = logging.getLogger("ml.dataset_split")

SPLIT_NAMES = ("train", "val", "test")


class SplitError(ValueError):
    """Manifest invalid or split infeasible."""


class LeakageError(AssertionError):
    """Raised when any subject_id (or image_id) appears in more than one split."""


# --------------------------------------------------------------------------- manifest IO
def validate_manifest(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in MANIFEST_COLUMNS if c not in df.columns]
    if missing:
        raise SplitError(f"Manifest missing columns: {missing}")
    if df.empty:
        raise SplitError("Manifest is empty.")

    out = df[MANIFEST_COLUMNS].copy()
    for col in ("subject_id", "image_id", "filepath", "label"):
        s = out[col]
        if s.isna().any() or (s.astype(str).str.strip() == "").any():
            raise SplitError(f"Column '{col}' contains null/empty values.")
        out[col] = s.astype(str).str.strip()
    out["sequence"] = out["sequence"].astype(str)

    bad = sorted(set(out["label"]) - set(LABEL_TO_ID))
    if bad:
        raise SplitError(f"Invalid labels in manifest: {bad}; allowed: {sorted(LABEL_TO_ID)}")

    label_id = pd.to_numeric(out["label_id"], errors="coerce")
    if label_id.isna().any() or not (label_id == out["label"].map(LABEL_TO_ID)).all():
        raise SplitError("Column 'label_id' is missing/inconsistent with 'label' ({'CN':0,'MCI':1,'AD':2}).")
    out["label_id"] = label_id.astype(int)

    if out["image_id"].duplicated().any():
        raise SplitError("Duplicate image_id values in manifest.")
    return out.reset_index(drop=True)


def load_manifest(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise SplitError(f"Manifest not found: {path}")
    try:
        df = pd.read_csv(path, dtype=str)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
        raise SplitError(f"Cannot parse manifest {path}: {exc}") from exc
    return validate_manifest(df)


# --------------------------------------------------------------------------- splitting
def subject_strat_labels(df: pd.DataFrame) -> pd.DataFrame:
    """One label per subject: majority scan label; ties resolve to the higher label_id (more severe)."""
    counts = df.groupby(["subject_id", "label_id"]).size().reset_index(name="n")
    counts = counts.sort_values(["subject_id", "n", "label_id"], ascending=[True, False, False])
    subj = counts.drop_duplicates("subject_id", keep="first")[["subject_id", "label_id"]]
    return (
        subj.rename(columns={"label_id": "strat_label_id"})
        .sort_values("subject_id")
        .reset_index(drop=True)
    )


def split_subjects(
    subjects: pd.DataFrame,
    *,
    train_frac: float,
    val_frac: float,
    test_frac: float,
    seed: int,
    min_subjects_per_class: int,
) -> Dict[str, List[str]]:
    fracs = (train_frac, val_frac, test_frac)
    if any(f <= 0 for f in fracs) or not math.isclose(sum(fracs), 1.0, abs_tol=1e-6):
        raise SplitError(f"Fractions must be positive and sum to 1.0; got {fracs}")

    id_to_name = {v: k for k, v in LABEL_TO_ID.items()}
    class_counts = subjects["strat_label_id"].value_counts()
    too_small = {
        id_to_name[int(cid)]: int(n) for cid, n in class_counts.items() if n < min_subjects_per_class
    }
    if too_small:
        raise SplitError(
            f"Classes with fewer than {min_subjects_per_class} subjects cannot be stratified 70/15/15: {too_small}"
        )

    ids = subjects["subject_id"].to_numpy()
    y = subjects["strat_label_id"].to_numpy()
    try:
        train_ids, temp_ids, _, temp_y = train_test_split(
            ids, y, test_size=val_frac + test_frac, stratify=y, random_state=seed, shuffle=True
        )
        val_ids, test_ids = train_test_split(
            temp_ids,
            test_size=test_frac / (val_frac + test_frac),
            stratify=temp_y,
            random_state=seed,
            shuffle=True,
        )
    except ValueError as exc:
        raise SplitError(f"Stratified split infeasible: {exc}") from exc

    return {
        "train": sorted(map(str, train_ids)),
        "val": sorted(map(str, val_ids)),
        "test": sorted(map(str, test_ids)),
    }


def assert_no_subject_overlap(splits: Dict[str, pd.DataFrame]) -> None:
    """Hard runtime guard (not stripped by `python -O`): zero subject_id / image_id overlap."""
    subject_sets = {n: set(d["subject_id"]) for n, d in splits.items()}
    for a, b in itertools.combinations(SPLIT_NAMES, 2):
        shared = subject_sets[a] & subject_sets[b]
        if shared:
            raise LeakageError(
                f"{len(shared)} subject_id(s) shared between '{a}' and '{b}': {sorted(shared)[:10]}"
            )
    all_images = pd.concat([d["image_id"] for d in splits.values()], ignore_index=True)
    if all_images.duplicated().any():
        raise LeakageError("image_id appears in more than one split (or twice in one).")


def split_manifest(
    manifest: pd.DataFrame,
    *,
    seed: int = 42,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    min_subjects_per_class: int = 7,
) -> Dict[str, pd.DataFrame]:
    df = validate_manifest(manifest)
    subjects = subject_strat_labels(df)
    subject_sets = split_subjects(
        subjects,
        train_frac=train_frac,
        val_frac=val_frac,
        test_frac=test_frac,
        seed=seed,
        min_subjects_per_class=min_subjects_per_class,
    )
    splits = {
        name: df[df["subject_id"].isin(ids)]
        .sort_values(["subject_id", "image_id"])
        .reset_index(drop=True)
        for name, ids in subject_sets.items()
    }
    assert_no_subject_overlap(splits)
    if sum(len(d) for d in splits.values()) != len(df):
        raise SplitError("Row count mismatch after split (scans lost or duplicated).")
    empty = [n for n, d in splits.items() if d.empty]
    if empty:
        raise SplitError(f"Empty split(s): {empty}")
    return splits


# --------------------------------------------------------------------------- summary / CLI
def build_summary(
    splits: Dict[str, pd.DataFrame],
    *,
    seed: int,
    fractions: Dict[str, float],
    manifest_sha256: str,
) -> Dict[str, Any]:
    summary: Dict[str, Any] = {
        "seed": seed,
        "fractions": fractions,
        "label_map": dict(LABEL_TO_ID),
        "stratification_rule": "subject-level majority scan label; ties -> higher label_id",
        "manifest_sha256": manifest_sha256,
        "splits": {},
        "subject_overlap": {},
    }
    for name, d in splits.items():
        subj = subject_strat_labels(d)
        summary["splits"][name] = {
            "n_subjects": int(d["subject_id"].nunique()),
            "n_scans": int(len(d)),
            "scan_class_counts": {lab: int((d["label"] == lab).sum()) for lab in LABEL_TO_ID},
            "subject_class_counts": {
                lab: int((subj["strat_label_id"] == cid).sum()) for lab, cid in LABEL_TO_ID.items()
            },
        }
    for a, b in itertools.combinations(SPLIT_NAMES, 2):
        summary["subject_overlap"][f"{a}_{b}"] = len(set(splits[a]["subject_id"]) & set(splits[b]["subject_id"]))
    return summary


def run_split(
    *,
    manifest_path: Path,
    output_dir: Path,
    seed: int = 42,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    min_subjects_per_class: int = 7,
) -> Dict[str, Any]:
    manifest = load_manifest(manifest_path)
    splits = split_manifest(
        manifest,
        seed=seed,
        train_frac=train_frac,
        val_frac=val_frac,
        test_frac=test_frac,
        min_subjects_per_class=min_subjects_per_class,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, d in splits.items():
        d.to_csv(output_dir / f"{name}.csv", index=False)
    summary = build_summary(
        splits,
        seed=seed,
        fractions={"train": train_frac, "val": val_frac, "test": test_frac},
        manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
    )
    (output_dir / "split_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Zero subject overlap verified. %s", {n: s["n_subjects"] for n, s in summary["splits"].items()})
    return summary


def _parse_args(argv: Optional[Sequence[str]]) -> argparse.Namespace:
    processed = get_settings().processed_data_dir
    p = argparse.ArgumentParser(description="Subject-level stratified train/val/test split.")
    p.add_argument("--manifest", type=Path, default=processed / "manifest.csv")
    p.add_argument("--output_dir", type=Path, default=processed)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--train_frac", type=float, default=0.70)
    p.add_argument("--val_frac", type=float, default=0.15)
    p.add_argument("--test_frac", type=float, default=0.15)
    p.add_argument("--min_subjects_per_class", type=int, default=7)
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = _parse_args(argv)
    try:
        run_split(
            manifest_path=args.manifest,
            output_dir=args.output_dir,
            seed=args.seed,
            train_frac=args.train_frac,
            val_frac=args.val_frac,
            test_frac=args.test_frac,
            min_subjects_per_class=args.min_subjects_per_class,
        )
    except (SplitError, LeakageError) as exc:
        logger.error("%s: %s", type(exc).__name__, exc)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())