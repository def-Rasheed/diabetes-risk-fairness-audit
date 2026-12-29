"""Load a real CSV from ``data/raw/`` if there is one, else the synthetic data.

A real file needs a target, a gender and an age (or age group) column. Common
names are recognized; for anything else put ``column_mapping.json`` next to it:

    {"columns": {"Sex": "gender", "Decision": "shortlisted"},
     "values": {"gender": {"0": "Male", "1": "Female"}}}
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import (AGE_LABELS, LEAKAGE_PATTERNS, NON_FEATURES, PROTECTED, RAW_DIR, SEED, SYNTHETIC_CSV,
                        TARGET)
from src.data.generate_dataset import generate_dataset

logger = logging.getLogger(__name__)

ALIASES: dict[str, tuple[str, ...]] = {
    TARGET: ("shortlist", "is_shortlisted", "hiringdecision", "hiring_decision", "selected", "decision", "status"),
    "gender": ("sex",),
    "age": ("candidate_age", "applicant_age"),
    "years_experience": ("experienceyears", "experience_years", "yearsexperience", "experience", "total_experience"),
    "skills_match_score": ("skillscore", "skill_score", "skills_score", "skills_match"),
    "education_level": ("educationlevel", "education", "education_tier", "degree"),
    "prior_promotions": ("promotions", "previous_promotions"),
}
POSITIVE = {"1", "1.0", "true", "yes", "y", "shortlisted", "selected", "hired", "accepted", "placed", "advance"}
NEGATIVE = {"0", "0.0", "false", "no", "n", "rejected", "not selected", "not_selected", "not shortlisted",
            "not placed", "reject", "not hired"}


@dataclass
class Dataset:
    """A cleaned table plus which of its columns the model may use."""

    frame: pd.DataFrame
    numeric: list[str]
    categorical: list[str]
    source: str
    is_synthetic: bool

    @property
    def features(self) -> list[str]:
        return self.numeric + self.categorical


def age_to_group(age: pd.Series) -> pd.Series:
    """Bin ages into <30, 30-44 and 45+; missing ages become 'Unknown'."""
    binned = pd.cut(pd.to_numeric(age, errors="coerce"), [-1, 29.999, 44.999, 200], labels=list(AGE_LABELS))
    return binned.astype(object).where(binned.notna(), "Unknown").astype(str)


def _snake(name: str) -> str:
    return re.sub(r"[^0-9a-z]+", "_", str(name).strip().lower()).strip("_")


def _parse_target(values: pd.Series) -> pd.Series:
    text = values.astype(str).str.strip().str.lower()
    unknown = sorted(set(text) - POSITIVE - NEGATIVE)
    if unknown:
        raise ValueError(f"Target has unrecognized values {unknown[:5]}; map them in column_mapping.json")
    return text.isin(POSITIVE).astype(int)


def standardize(raw: pd.DataFrame, mapping: dict[str, Any] | None = None, require_target: bool = True) -> pd.DataFrame:
    """Rename columns, apply value maps, derive ``age_group`` and parse the target."""
    mapping = mapping or {}
    frame = raw.rename(columns=mapping.get("columns", {})).rename(columns=_snake)
    if frame.columns.duplicated().any():
        raise ValueError(f"Duplicate columns after renaming: {list(frame.columns[frame.columns.duplicated()])}")
    for canonical, names in ALIASES.items():
        if canonical not in frame.columns:
            match = next((name for name in names if name in frame.columns), None)
            if match:
                logger.info("Using column '%s' as '%s'", match, canonical)
                frame = frame.rename(columns={match: canonical})
    for column, values in mapping.get("values", {}).items():
        frame[column] = frame[column].astype(str).map(lambda v, m=values: m.get(v, v))
    if "age_group" not in frame.columns and "age" in frame.columns:
        frame["age_group"] = age_to_group(frame["age"])

    required = [*PROTECTED, TARGET] if require_target else [*PROTECTED]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing required column(s) {missing}; found {list(frame.columns)}")
    for column in PROTECTED:
        text = frame[column].astype(object).where(frame[column].notna(), "Unknown").astype(str).str.strip()
        frame[column] = text.replace({"": "Unknown"})
    frame["gender"] = frame["gender"].replace({"M": "Male", "F": "Female", "m": "Male", "f": "Female",
                                               "male": "Male", "female": "Female"})
    if require_target:
        empty = frame[TARGET].isna()
        if empty.any():
            logger.warning("Dropping %d rows with no target value", int(empty.sum()))
            frame = frame[~empty].copy()
        frame[TARGET] = _parse_target(frame[TARGET])
        if frame[TARGET].nunique() < 2:
            raise ValueError("The target needs both shortlisted and rejected candidates")
    return frame.reset_index(drop=True)


def infer_features(frame: pd.DataFrame, max_categories: int = 30) -> tuple[list[str], list[str]]:
    """Split usable columns into numeric and categorical, dropping leakage and IDs."""
    numeric: list[str] = []
    categorical: list[str] = []
    for column in frame.columns:
        if column in NON_FEATURES or column.endswith("_id"):
            continue
        if any(pattern in column for pattern in LEAKAGE_PATTERNS):
            logger.warning("Excluding '%s': known only after screening (leakage)", column)
        elif frame[column].nunique() < 2:
            logger.warning("Excluding '%s': it has no variation", column)
        elif pd.api.types.is_numeric_dtype(frame[column]) and not pd.api.types.is_bool_dtype(frame[column]):
            numeric.append(column)
        elif frame[column].nunique() <= max_categories:
            categorical.append(column)
        else:
            logger.warning("Excluding '%s': too many categories (free text?)", column)
    if not numeric and not categorical:
        raise ValueError("No usable feature columns found")
    return numeric, categorical


def clean_categories(frame: pd.DataFrame, categorical: list[str]) -> pd.DataFrame:
    """Store categoricals as plain text with an explicit 'Missing' level."""
    out = frame.copy()
    for column in categorical:
        out[column] = out[column].astype(object).where(out[column].notna(), "Missing").astype(str)
    return out


def load_dataset(path: Path | None = None, rows: int = 5000, seed: int = SEED,
                 force_synthetic: bool = False) -> Dataset:
    """Load ``path``, else the first CSV in ``data/raw/``, else synthetic data."""
    if path is None and not force_synthetic:
        path = next(iter(sorted(RAW_DIR.glob("*.csv"))), None)
    if path is not None and not force_synthetic:
        map_file = Path(path).parent / "column_mapping.json"
        mapping = json.loads(map_file.read_text(encoding="utf-8")) if map_file.exists() else None
        frame, source, synthetic = standardize(pd.read_csv(path), mapping), Path(path).name, False
    else:
        frame = generate_dataset(rows, seed)
        SYNTHETIC_CSV.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(SYNTHETIC_CSV, index=False)
        source, synthetic = f"synthetic (n={rows}, seed={seed})", True
    numeric, categorical = infer_features(frame)
    logger.info("Loaded %d rows from %s; %d features", len(frame), source, len(numeric) + len(categorical))
    return Dataset(clean_categories(frame, categorical), numeric, categorical, source, synthetic)
