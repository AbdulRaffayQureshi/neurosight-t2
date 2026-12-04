"""ADNI / OASIS metadata -> normalized manifest.csv (subject_id,image_id,filepath,label,label_id,sequence)."""
from __future__ import annotations

import argparse
import logging
import re
import sys
from pathlib import Path
from typing import Dict, Final, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from backend.config import get_settings

logger = logging.getLogger("ml.metadata_filter")

LABEL_TO_ID: Final[Dict[str, int]] = {"CN": 0, "MCI": 1, "AD": 2}
MANIFEST_COLUMNS: Final[List[str]] = [
    "subject_id",
    "image_id",
    "filepath",
    "label",
    "label_id",
    "sequence",
]
NIFTI_SUFFIXES: Final[Tuple[str, ...]] = (".nii", ".nii.gz")

_SUBJECT_ALIASES: Final[Tuple[str, ...]] = (
    "subject_id", "ptid", "subject", "subject id", "participant_id",
)
_ADNI_IMAGE_ALIASES: Final[Tuple[str, ...]] = (
    "image data id", "image_id", "imageuid", "image id", "image_uid",
)
_OASIS_IMAGE_ALIASES: Final[Tuple[str, ...]] = (
    "image_id", "mr id", "mr_id", "mri id", "id", "imageid",
)
_DX_ALIASES: Final[Tuple[str, ...]] = (
    "group", "dx", "dx_bl", "research group", "research_group", "diagnosis", "label",
)
_SEQUENCE_ALIASES: Final[Tuple[str, ...]] = (
    "description", "sequence", "series_description", "protocol",
)
_PATH_ALIASES: Final[Tuple[str, ...]] = ("filepath", "file_path", "path")
_CDR_ALIASES: Final[Tuple[str, ...]] = ("cdr", "cdr_global")

# ADNI diagnosis strings -> canonical label. Anything else (SMC, Patient, ...) is unmapped.
_TEXT_LABELS: Final[Dict[str, str]] = {
    "CN": "CN", "NL": "CN", "NORMAL": "CN", "CONTROL": "CN",
    "MCI": "MCI", "EMCI": "MCI", "LMCI": "MCI",
    "AD": "AD", "DEMENTIA": "AD",
}

_ADNI_IMAGE_SUFFIX_RE: Final[re.Pattern[str]] = re.compile(r"_I(\d+)(?=_|$)", re.IGNORECASE)
_OASIS_ID_RE: Final[re.Pattern[str]] = re.compile(r"(OAS\d+_\d+_MR\d+)", re.IGNORECASE)
_OASIS_SESSION_RE: Final[re.Pattern[str]] = re.compile(r"_MR\d+", re.IGNORECASE)


class MetadataError(ValueError):
    """Invalid or unusable metadata."""


class LabelError(MetadataError):
    """Diagnosis labels could not be mapped to {CN, MCI, AD}."""


class MissingFilesError(MetadataError):
    """NIfTI files referenced by metadata are missing."""


# --------------------------------------------------------------------------- IO helpers
def read_metadata_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise MetadataError(f"Metadata CSV not found: {path}")
    try:
        df = pd.read_csv(path, dtype=str, skipinitialspace=True)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
        raise MetadataError(f"Cannot parse metadata CSV {path}: {exc}") from exc
    if df.empty:
        raise MetadataError(f"Metadata CSV has no rows: {path}")
    df.columns = [str(c).strip() for c in df.columns]
    return df


def _resolve_column(
    df: pd.DataFrame, aliases: Sequence[str], *, what: str, required: bool = True
) -> Optional[str]:
    lookup = {c.strip().lower(): c for c in df.columns}
    for alias in aliases:
        if alias in lookup:
            return lookup[alias]
    if required:
        raise MetadataError(
            f"Missing {what} column; expected one of {list(aliases)}; found {list(df.columns)}"
        )
    return None


# --------------------------------------------------------------------------- label mapping
def map_text_label(value: object) -> Optional[str]:
    if pd.isna(value):
        return None
    return _TEXT_LABELS.get(str(value).strip().upper())


def map_cdr_label(value: object) -> Optional[str]:
    """OASIS Clinical Dementia Rating: 0 -> CN, 0.5 -> MCI, {1,2,3} -> AD; anything else unmapped."""
    if pd.isna(value):
        return None
    try:
        cdr = float(str(value).strip())
    except ValueError:
        return None
    if np.isnan(cdr):
        return None
    if np.isclose(cdr, 0.0):
        return "CN"
    if np.isclose(cdr, 0.5):
        return "MCI"
    if any(np.isclose(cdr, v) for v in (1.0, 2.0, 3.0)):
        return "AD"
    return None


def apply_label_policy(df: pd.DataFrame, *, strict: bool) -> pd.DataFrame:
    unmapped = df["label"].isna()
    if unmapped.any():
        offenders = df.loc[unmapped, "label_raw"].fillna("<NA>").value_counts().to_dict()
        if strict:
            raise LabelError(f"Unmapped diagnosis labels (strict mode): {offenders}")
        logger.warning("Dropping %d rows with unmapped labels: %s", int(unmapped.sum()), offenders)
        df = df.loc[~unmapped]
    if df.empty:
        raise LabelError("No rows with a valid CN/MCI/AD label remain.")
    out = df.copy()
    out["label_id"] = out["label"].map(LABEL_TO_ID).astype(int)
    return out


# --------------------------------------------------------------------------- standardizers
def standardize_adni(
    df: pd.DataFrame,
    *,
    sequence_keyword: str,
    orientation_keyword: str,
    harmonize: bool,
) -> pd.DataFrame:
    c_sub = _resolve_column(df, _SUBJECT_ALIASES, what="subject")
    c_img = _resolve_column(df, _ADNI_IMAGE_ALIASES, what="image id")
    c_dx = _resolve_column(df, _DX_ALIASES, what="diagnosis")
    c_seq = _resolve_column(df, _SEQUENCE_ALIASES, what="sequence description")
    c_path = _resolve_column(df, _PATH_ALIASES, what="filepath", required=False)

    hint = df[c_path].str.strip() if c_path else pd.Series(np.nan, index=df.index, dtype="object")
    out = pd.DataFrame(
        {
            "subject_id": df[c_sub].str.strip(),
            "image_id": df[c_img].str.strip(),
            "sequence": df[c_seq].str.strip(),
            "label_raw": df[c_dx].str.strip(),
            "path_hint": hint,
        }
    )
    out = out.dropna(subset=["subject_id", "image_id"])
    out = out[(out["subject_id"] != "") & (out["image_id"] != "")]

    seq_lower = out["sequence"].fillna("").str.lower()
    mask = seq_lower.str.contains(sequence_keyword.lower(), regex=False)
    if orientation_keyword:
        mask &= seq_lower.str.contains(rf"\b{re.escape(orientation_keyword.lower())}", regex=True)
    filtered = out[mask]
    if filtered.empty:
        top = out["sequence"].value_counts().head(10).to_dict()
        raise MetadataError(
            f"No rows match sequence_keyword={sequence_keyword!r} "
            f"orientation_keyword={orientation_keyword!r}. Top descriptions: {top}"
        )

    if harmonize:
        counts = filtered["sequence"].value_counts()
        ordered = sorted(counts.items(), key=lambda kv: (-kv[1], str(kv[0])))
        keep = ordered[0][0]
        if len(ordered) > 1:
            logger.warning(
                "Harmonizing to dominant protocol %r; dropping %s",
                keep,
                {k: int(v) for k, v in ordered[1:]},
            )
        filtered = filtered[filtered["sequence"] == keep]

    filtered = filtered.copy()
    filtered["label"] = filtered["label_raw"].map(map_text_label)
    return filtered.reset_index(drop=True)


def standardize_oasis(df: pd.DataFrame) -> pd.DataFrame:
    c_img = _resolve_column(df, _OASIS_IMAGE_ALIASES, what="image id")
    c_sub = _resolve_column(df, _SUBJECT_ALIASES, what="subject", required=False)
    c_cdr = _resolve_column(df, _CDR_ALIASES, what="CDR", required=False)
    c_dx = _resolve_column(df, _DX_ALIASES, what="diagnosis", required=False)
    c_seq = _resolve_column(df, _SEQUENCE_ALIASES, what="sequence", required=False)
    c_path = _resolve_column(df, _PATH_ALIASES, what="filepath", required=False)
    if c_cdr is None and c_dx is None:
        raise MetadataError("OASIS metadata needs a CDR column or a diagnosis column.")

    image = df[c_img].str.strip()
    if c_sub:
        subject = df[c_sub].str.strip()
    else:
        if not image.dropna().str.contains(_OASIS_SESSION_RE).all():
            raise MetadataError(
                "Cannot derive subject_id from OASIS image ids (expected '<subject>_MR<n>'); "
                "provide a Subject column."
            )
        subject = image.str.replace(_OASIS_SESSION_RE.pattern + ".*$", "", regex=True, flags=re.IGNORECASE)

    raw = df[c_cdr] if c_cdr else df[c_dx]
    mapper = map_cdr_label if c_cdr else map_text_label
    hint = df[c_path].str.strip() if c_path else pd.Series(np.nan, index=df.index, dtype="object")
    sequence = df[c_seq].str.strip() if c_seq else pd.Series("oasis_proxy", index=df.index)

    out = pd.DataFrame(
        {
            "subject_id": subject,
            "image_id": image,
            "sequence": sequence,
            "label_raw": raw.str.strip(),
            "path_hint": hint,
        }
    )
    out = out.dropna(subset=["subject_id", "image_id"])
    out = out[(out["subject_id"] != "") & (out["image_id"] != "")].copy()
    out["label"] = out["label_raw"].map(mapper)
    return out.reset_index(drop=True)


# --------------------------------------------------------------------------- file resolution
def _strip_nifti_suffix(name: str) -> str:
    low = name.lower()
    if low.endswith(".nii.gz"):
        return name[:-7]
    if low.endswith(".nii"):
        return name[:-4]
    return name


def index_nifti_files(raw_dir: Path) -> Dict[str, List[Path]]:
    """Map lookup keys (stem, ADNI 'i<ImageUID>', OASIS session id) -> NIfTI paths (sorted)."""
    index: Dict[str, List[Path]] = {}
    for path in sorted(raw_dir.rglob("*")):
        if not path.is_file() or not path.name.lower().endswith(NIFTI_SUFFIXES):
            continue
        stem = _strip_nifti_suffix(path.name)
        keys = {stem.lower()}
        adni = _ADNI_IMAGE_SUFFIX_RE.findall(stem)
        if adni:
            keys.add(f"i{adni[-1]}")
        oasis = _OASIS_ID_RE.search(stem)
        if oasis:
            keys.add(oasis.group(1).lower())
        resolved = path.resolve()
        for key in keys:
            index.setdefault(key, []).append(resolved)
    return index


def _row_keys(image_id: str) -> List[str]:
    low = image_id.strip().lower()
    keys = [low]
    if low.isdigit():
        keys.append(f"i{low}")
    return keys


def _lookup(index: Dict[str, List[Path]], image_id: str) -> List[Path]:
    seen: List[Path] = []
    for key in _row_keys(image_id):
        for candidate in index.get(key, []):
            if candidate not in seen:
                seen.append(candidate)
    return seen


def _from_hint(hint: object, raw_dir: Path, data_dir: Path) -> Optional[Path]:
    if not isinstance(hint, str) or not hint:
        return None
    cand = Path(hint)
    options = [cand] if cand.is_absolute() else [raw_dir / cand, data_dir / cand]
    for option in options:
        if option.is_file() and option.name.lower().endswith(NIFTI_SUFFIXES):
            return option.resolve()
    return None


def _to_manifest_path(path: Path, data_root: Path) -> str:
    try:
        return path.relative_to(data_root).as_posix()
    except ValueError:
        return path.as_posix()


def attach_files(
    df: pd.DataFrame, *, raw_dir: Path, data_dir: Path, strict: bool
) -> pd.DataFrame:
    if not raw_dir.is_dir():
        raise MissingFilesError(f"Raw data directory not found: {raw_dir}")
    index = index_nifti_files(raw_dir)
    if not index:
        raise MissingFilesError(f"No .nii/.nii.gz files found under {raw_dir}")

    data_root = data_dir.resolve()
    paths: List[Optional[str]] = []
    ambiguous = 0
    for image_id, hint in zip(df["image_id"], df["path_hint"]):
        resolved = _from_hint(hint, raw_dir, data_dir)
        if resolved is None:
            candidates = _lookup(index, str(image_id))
            if len(candidates) > 1:
                ambiguous += 1
            resolved = candidates[0] if candidates else None
        paths.append(_to_manifest_path(resolved, data_root) if resolved is not None else None)

    out = df.copy()
    out["filepath"] = paths
    missing = out["filepath"].isna()
    if ambiguous:
        logger.warning(
            "%d image ids matched multiple files (first sorted path used); add a 'filepath' column to disambiguate.",
            ambiguous,
        )
    if missing.any():
        sample = out.loc[missing, "image_id"].head(10).tolist()
        if strict:
            raise MissingFilesError(f"{int(missing.sum())} metadata rows have no NIfTI file; e.g. {sample}")
        logger.warning("Dropping %d rows without NIfTI files; e.g. %s", int(missing.sum()), sample)
        out = out.loc[~missing]
    if out.empty:
        raise MissingFilesError(f"No metadata rows resolved to a NIfTI file under {raw_dir}")
    return out


# --------------------------------------------------------------------------- orchestration
def build_manifest(
    *,
    source: str,
    metadata_csv: Path,
    data_dir: Path,
    raw_dir: Optional[Path] = None,
    sequence_keyword: str = "FLAIR",
    orientation_keyword: str = "ax",
    harmonize: bool = True,
    strict_labels: bool = False,
    strict_files: bool = False,
) -> pd.DataFrame:
    raw = read_metadata_csv(metadata_csv)
    if source == "adni":
        std = standardize_adni(
            raw,
            sequence_keyword=sequence_keyword,
            orientation_keyword=orientation_keyword,
            harmonize=harmonize,
        )
    elif source == "oasis":
        std = standardize_oasis(raw)
    else:
        raise MetadataError(f"Unknown source {source!r}; expected 'adni' or 'oasis'.")

    std = apply_label_policy(std, strict=strict_labels)
    std = attach_files(std, raw_dir=raw_dir or (data_dir / "raw"), data_dir=data_dir, strict=strict_files)

    dup = std["image_id"].duplicated()
    if dup.any():
        logger.warning("Dropping %d duplicate image_id rows.", int(dup.sum()))
        std = std.loc[~dup]

    manifest = (
        std[MANIFEST_COLUMNS]
        .sort_values(["subject_id", "image_id"])
        .reset_index(drop=True)
    )

    multi = manifest.groupby("subject_id")["label"].nunique()
    if (multi > 1).any():
        logger.warning(
            "%d subjects have >1 distinct scan label (conversion); the splitter stratifies on majority label.",
            int((multi > 1).sum()),
        )
    absent = [lab for lab in LABEL_TO_ID if lab not in set(manifest["label"])]
    if absent:
        logger.warning("Classes absent from manifest: %s", absent)
    logger.info(
        "Manifest: %d scans, %d subjects, scan counts %s",
        len(manifest),
        manifest["subject_id"].nunique(),
        manifest["label"].value_counts().to_dict(),
    )
    return manifest


def write_manifest(manifest: pd.DataFrame, output: Path) -> Path:
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(output, index=False)
    return output


def _parse_args(argv: Optional[Sequence[str]]) -> argparse.Namespace:
    settings = get_settings()
    p = argparse.ArgumentParser(description="Build normalized manifest.csv from ADNI/OASIS metadata.")
    p.add_argument("--source", required=True, choices=["adni", "oasis"])
    p.add_argument("--metadata_csv", required=True, type=Path)
    p.add_argument("--sequence_keyword", default="FLAIR", help="Case-insensitive substring of the ADNI Description (e.g. FLAIR, T2).")
    p.add_argument("--orientation_keyword", default="ax", help="Word-prefix required in Description; '' disables.")
    p.add_argument("--keep_all_descriptions", action="store_true", help="Disable single-protocol harmonization.")
    p.add_argument("--data_dir", type=Path, default=settings.data_dir)
    p.add_argument("--raw_dir", type=Path, default=None, help="Default: <data_dir>/raw")
    p.add_argument("--output", type=Path, default=None, help="Default: <data_dir>/processed/manifest.csv")
    p.add_argument("--strict_labels", action="store_true", help="Raise on any unmapped diagnosis label.")
    p.add_argument("--strict_files", action="store_true", help="Raise on any row without a NIfTI file.")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = _parse_args(argv)
    output = args.output or (args.data_dir / "processed" / "manifest.csv")
    try:
        manifest = build_manifest(
            source=args.source,
            metadata_csv=args.metadata_csv,
            data_dir=args.data_dir,
            raw_dir=args.raw_dir,
            sequence_keyword=args.sequence_keyword,
            orientation_keyword=args.orientation_keyword,
            harmonize=not args.keep_all_descriptions,
            strict_labels=args.strict_labels,
            strict_files=args.strict_files,
        )
    except MetadataError as exc:
        logger.error("%s: %s", type(exc).__name__, exc)
        return 2
    write_manifest(manifest, output)
    logger.info("Wrote %s", output)
    return 0


if __name__ == "__main__":
    sys.exit(main())