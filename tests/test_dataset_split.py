from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pytest

from ml import dataset_split, metadata_filter
from ml.dataset_split import (
    LeakageError,
    SplitError,
    assert_no_subject_overlap,
    load_manifest,
    run_split,
    split_manifest,
    subject_strat_labels,
)
from ml.metadata_filter import (
    LABEL_TO_ID,
    MANIFEST_COLUMNS,
    LabelError,
    MetadataError,
    MissingFilesError,
    build_manifest,
)


# --------------------------------------------------------------------------- fixtures
def _synthetic_manifest(
    n_per_class: Optional[Dict[str, int]] = None, seed: int = 0
) -> pd.DataFrame:
    """Imbalanced cohort; each subject has 1-4 scans."""
    rng = np.random.default_rng(seed)
    n_per_class = n_per_class or {"CN": 30, "MCI": 60, "AD": 20}
    rows: List[Dict[str, object]] = []
    counter = 1000
    for label, n in n_per_class.items():
        for i in range(n):
            subject = f"{label}_S_{i:04d}"
            for _ in range(int(rng.integers(1, 5))):
                counter += 1
                rows.append(
                    {
                        "subject_id": subject,
                        "image_id": f"I{counter}",
                        "filepath": f"raw/{subject}/I{counter}.nii.gz",
                        "label": label,
                        "label_id": LABEL_TO_ID[label],
                        "sequence": "Axial T2-FLAIR",
                    }
                )
    return pd.DataFrame(rows, columns=MANIFEST_COLUMNS)


def _touch(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")


_ADNI_ROWS: List[Tuple[str, str, str, str]] = [
    ("002_S_0001", "I1001", "CN", "Axial T2-FLAIR"),
    ("002_S_0001", "I1002", "CN", "Axial T2-FLAIR"),
    ("002_S_0002", "I1003", "MCI", "Axial T2-FLAIR"),
    ("002_S_0003", "I1004", "EMCI", "Axial T2-FLAIR"),
    ("002_S_0004", "I1005", "LMCI", "Axial T2-FLAIR"),
    ("002_S_0005", "I1006", "AD", "Axial T2-FLAIR"),
    ("002_S_0006", "I1007", "SMC", "Axial T2-FLAIR"),  # unmapped label
    ("002_S_0001", "I1008", "CN", "Sagittal 3D FLAIR"),  # wrong orientation
    ("002_S_0002", "I1009", "MCI", "MPRAGE"),  # wrong sequence
]


def _adni_fixture(tmp_path: Path, rows: Optional[List[Tuple[str, str, str, str]]] = None) -> Tuple[Path, Path]:
    data_dir = tmp_path / "data"
    rows = rows if rows is not None else _ADNI_ROWS
    df = pd.DataFrame(rows, columns=["Subject", "Image Data ID", "Group", "Description"])
    csv_path = tmp_path / "adni_meta.csv"
    df.to_csv(csv_path, index=False)
    for subject, image_id, _, _ in rows:
        ext = ".nii.gz" if image_id == "I1002" else ".nii"
        _touch(data_dir / "raw" / "ADNI" / subject / f"ADNI_{subject}_MR_Axial_T2-FLAIR__{image_id}{ext}")
    return data_dir, csv_path


def _oasis_fixture(tmp_path: Path, cdr_values: List[Optional[str]]) -> Tuple[Path, Path]:
    data_dir = tmp_path / "data"
    ids = ["OAS1_0001_MR1", "OAS1_0001_MR2", "OAS1_0002_MR1", "OAS1_0003_MR1", "OAS1_0004_MR1"]
    df = pd.DataFrame({"ID": ids, "CDR": cdr_values})
    csv_path = tmp_path / "oasis_meta.csv"
    df.to_csv(csv_path, index=False)
    for image_id in ids:
        _touch(data_dir / "raw" / "OASIS" / f"{image_id}_mpr_n4_anon_sbj_111.nii.gz")
    return data_dir, csv_path


# --------------------------------------------------------------------------- (a) zero leakage
@pytest.mark.parametrize("seed", [0, 1, 42, 2024])
def test_zero_subject_leakage(seed: int) -> None:
    manifest = _synthetic_manifest()
    assert (manifest.groupby("subject_id").size() > 1).any(), "fixture must contain multi-scan patients"

    splits = split_manifest(manifest, seed=seed)
    sets = {n: set(d["subject_id"]) for n, d in splits.items()}

    assert sets["train"].isdisjoint(sets["val"])
    assert sets["train"].isdisjoint(sets["test"])
    assert sets["val"].isdisjoint(sets["test"])
    assert set().union(*sets.values()) == set(manifest["subject_id"])
    assert sum(len(d) for d in splits.values()) == len(manifest)
    assert not pd.concat([d["image_id"] for d in splits.values()]).duplicated().any()

    scan_counts = manifest.groupby("subject_id").size()
    for d in splits.values():
        sizes = d.groupby("subject_id").size()
        assert (sizes == scan_counts.reindex(sizes.index)).all(), "all scans of a subject must co-locate"


def test_split_ratios_and_stratification() -> None:
    manifest = _synthetic_manifest()
    subj_all = subject_strat_labels(manifest)
    n_subjects = len(subj_all)
    splits = split_manifest(manifest, seed=42)

    for name, frac in (("train", 0.70), ("val", 0.15), ("test", 0.15)):
        d = splits[name]
        assert abs(d["subject_id"].nunique() / n_subjects - frac) <= 0.03
        subj = subject_strat_labels(d)
        for cid in LABEL_TO_ID.values():
            share = float((subj["strat_label_id"] == cid).mean())
            overall = float((subj_all["strat_label_id"] == cid).mean())
            assert abs(share - overall) <= 0.10, f"{name} class {cid} share drifted"


def test_assert_no_subject_overlap_raises_on_leak() -> None:
    splits = split_manifest(_synthetic_manifest(), seed=1)
    leaky = dict(splits)
    leaky["test"] = pd.concat([splits["test"], splits["train"].head(1)], ignore_index=True)
    with pytest.raises(LeakageError):
        assert_no_subject_overlap(leaky)


def test_subject_strat_label_majority_and_tie_break() -> None:
    df = pd.DataFrame(
        {
            "subject_id": ["a", "a", "a", "b", "b"],
            "label_id": [0, 0, 1, 0, 2],
        }
    )
    out = subject_strat_labels(df).set_index("subject_id")["strat_label_id"].to_dict()
    assert out == {"a": 0, "b": 2}  # majority; tie -> higher (more severe) label


# --------------------------------------------------------------------------- (b) determinism
def test_seed_reproducibility_and_input_order_invariance() -> None:
    manifest = _synthetic_manifest()
    a = split_manifest(manifest, seed=7)
    b = split_manifest(manifest, seed=7)
    c = split_manifest(manifest.sample(frac=1.0, random_state=3).reset_index(drop=True), seed=7)
    for name in ("train", "val", "test"):
        pd.testing.assert_frame_equal(a[name], b[name])
        pd.testing.assert_frame_equal(a[name], c[name])


def test_different_seed_changes_split() -> None:
    manifest = _synthetic_manifest()
    t1 = set(split_manifest(manifest, seed=1)["test"]["subject_id"])
    t2 = set(split_manifest(manifest, seed=2)["test"]["subject_id"])
    assert t1 != t2


def test_run_split_writes_artifacts(tmp_path: Path) -> None:
    manifest_path = tmp_path / "manifest.csv"
    _synthetic_manifest().to_csv(manifest_path, index=False)
    out_dir = tmp_path / "processed"

    summary = run_split(manifest_path=manifest_path, output_dir=out_dir, seed=7)

    for name in ("train", "val", "test"):
        assert (out_dir / f"{name}.csv").is_file()
    on_disk = json.loads((out_dir / "split_summary.json").read_text(encoding="utf-8"))
    assert on_disk == summary
    assert all(v == 0 for v in summary["subject_overlap"].values())
    assert sum(s["n_scans"] for s in summary["splits"].values()) == len(_synthetic_manifest())
    reloaded = {n: load_manifest(out_dir / f"{n}.csv") for n in ("train", "val", "test")}
    assert set(reloaded["train"]["subject_id"]).isdisjoint(reloaded["test"]["subject_id"])


# --------------------------------------------------------------------------- (c) label normalization
def test_adni_label_normalization_and_filtering(tmp_path: Path) -> None:
    data_dir, csv_path = _adni_fixture(tmp_path)
    manifest = build_manifest(source="adni", metadata_csv=csv_path, data_dir=data_dir)

    assert list(manifest.columns) == MANIFEST_COLUMNS
    assert manifest.set_index("image_id")["label_id"].to_dict() == {
        "I1001": 0, "I1002": 0, "I1003": 1, "I1004": 1, "I1005": 1, "I1006": 2,
    }
    assert set(manifest["label"]) <= set(LABEL_TO_ID)
    assert set(manifest["sequence"]) == {"Axial T2-FLAIR"}
    for fp in manifest["filepath"]:
        assert fp.startswith("raw/") and (data_dir / fp).is_file()


def test_oasis_cdr_label_normalization(tmp_path: Path) -> None:
    data_dir, csv_path = _oasis_fixture(tmp_path, ["0", "0", "0.5", "1", None])
    manifest = build_manifest(source="oasis", metadata_csv=csv_path, data_dir=data_dir)

    assert manifest.set_index("image_id")["label_id"].to_dict() == {
        "OAS1_0001_MR1": 0, "OAS1_0001_MR2": 0, "OAS1_0002_MR1": 1, "OAS1_0003_MR1": 2,
    }
    assert set(manifest["subject_id"]) == {"OAS1_0001", "OAS1_0002", "OAS1_0003"}
    assert set(manifest["sequence"]) == {"oasis_proxy"}


def test_manifest_feeds_splitter(tmp_path: Path) -> None:
    data_dir, csv_path = _adni_fixture(tmp_path)
    manifest = build_manifest(source="adni", metadata_csv=csv_path, data_dir=data_dir)
    assert dataset_split.validate_manifest(manifest).shape == manifest.shape


# --------------------------------------------------------------------------- (d) error handling
def test_strict_labels_raise(tmp_path: Path) -> None:
    data_dir, csv_path = _adni_fixture(tmp_path)
    with pytest.raises(LabelError, match="SMC"):
        build_manifest(source="adni", metadata_csv=csv_path, data_dir=data_dir, strict_labels=True)


def test_oasis_unmapped_cdr_strict_raises_and_lenient_drops(tmp_path: Path) -> None:
    data_dir, csv_path = _oasis_fixture(tmp_path, ["0", "0", "0.25", "1", "0.5"])
    with pytest.raises(LabelError):
        build_manifest(source="oasis", metadata_csv=csv_path, data_dir=data_dir, strict_labels=True)
    manifest = build_manifest(source="oasis", metadata_csv=csv_path, data_dir=data_dir)
    assert "OAS1_0002_MR1" not in set(manifest["image_id"])


def test_all_labels_invalid_raises(tmp_path: Path) -> None:
    rows = [("002_S_0001", "I1001", "SMC", "Axial T2-FLAIR"), ("002_S_0002", "I1002", "Patient", "Axial T2-FLAIR")]
    data_dir, csv_path = _adni_fixture(tmp_path, rows)
    with pytest.raises(LabelError, match="No rows"):
        build_manifest(source="adni", metadata_csv=csv_path, data_dir=data_dir)


def test_sequence_keyword_without_match_raises(tmp_path: Path) -> None:
    data_dir, csv_path = _adni_fixture(tmp_path)
    with pytest.raises(MetadataError, match="No rows match"):
        build_manifest(source="adni", metadata_csv=csv_path, data_dir=data_dir, sequence_keyword="DTI")


def test_missing_nifti_dropped_or_strict_raises(tmp_path: Path) -> None:
    data_dir, csv_path = _adni_fixture(tmp_path)
    (data_dir / "raw" / "ADNI" / "002_S_0004" / "ADNI_002_S_0004_MR_Axial_T2-FLAIR__I1005.nii").unlink()

    manifest = build_manifest(source="adni", metadata_csv=csv_path, data_dir=data_dir)
    assert "I1005" not in set(manifest["image_id"])
    with pytest.raises(MissingFilesError, match="I1005"):
        build_manifest(source="adni", metadata_csv=csv_path, data_dir=data_dir, strict_files=True)


def test_missing_or_empty_raw_dir_raises(tmp_path: Path) -> None:
    _, csv_path = _adni_fixture(tmp_path)
    with pytest.raises(MissingFilesError):
        build_manifest(source="adni", metadata_csv=csv_path, data_dir=tmp_path / "no_such_data")
    empty = tmp_path / "empty"
    (empty / "raw").mkdir(parents=True)
    with pytest.raises(MissingFilesError):
        build_manifest(source="adni", metadata_csv=csv_path, data_dir=empty)


def test_missing_metadata_csv_and_cli_exit_codes(tmp_path: Path) -> None:
    with pytest.raises(MetadataError, match="not found"):
        build_manifest(source="adni", metadata_csv=tmp_path / "nope.csv", data_dir=tmp_path)
    rc = metadata_filter.main(
        ["--source", "adni", "--metadata_csv", str(tmp_path / "nope.csv"), "--data_dir", str(tmp_path)]
    )
    assert rc == 2
    rc = dataset_split.main(["--manifest", str(tmp_path / "nope.csv"), "--output_dir", str(tmp_path)])
    assert rc == 2


def test_splitter_rejects_invalid_manifests(tmp_path: Path) -> None:
    base = _synthetic_manifest()

    with pytest.raises(SplitError, match="missing columns"):
        split_manifest(base.drop(columns=["filepath"]))

    bad_label = base.copy()
    bad_label.loc[0, "label"] = "XX"
    with pytest.raises(SplitError, match="Invalid labels"):
        split_manifest(bad_label)

    bad_id = base.copy()
    bad_id.loc[0, "label_id"] = 2  # row 0 is CN
    with pytest.raises(SplitError, match="label_id"):
        split_manifest(bad_id)

    dup = base.copy()
    dup.loc[1, "image_id"] = dup.loc[0, "image_id"]
    with pytest.raises(SplitError, match="Duplicate image_id"):
        split_manifest(dup)

    with pytest.raises(SplitError, match="empty"):
        split_manifest(base.iloc[0:0])

    with pytest.raises(SplitError, match="not found"):
        load_manifest(tmp_path / "nope.csv")


def test_splitter_rejects_tiny_class_and_bad_fractions() -> None:
    tiny = _synthetic_manifest({"CN": 30, "MCI": 30, "AD": 3})
    with pytest.raises(SplitError, match="AD"):
        split_manifest(tiny)
    with pytest.raises(SplitError, match="sum to 1.0"):
        split_manifest(_synthetic_manifest(), train_frac=0.5, val_frac=0.2, test_frac=0.2)