"""Stage B: leakage-free split, preprocessing pipeline, and the baseline model.

CLI: ``python -m src.models.baseline``
"""
from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import TARGET, AuditConfig, setup_logging
from src.data.load_data import Dataset, load_dataset
from src.metrics.fairness import audit, group_metrics, intersection

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Splits:
    """Row positions of each split."""

    train: np.ndarray
    val: np.ndarray
    test: np.ndarray

    def to_dict(self) -> dict[str, list[int]]:
        return {name: getattr(self, name).tolist() for name in ("train", "val", "test")}


def split_data(frame: pd.DataFrame, cfg: AuditConfig) -> Splits:
    """Split stratified by label, gender and age group; tiny cells use the label only."""
    label = frame[TARGET].astype(str)
    strata = intersection(frame) + " | " + label
    counts = strata.map(strata.value_counts())
    strata = strata.where(counts >= 10, "other | " + label)
    strata = strata.where(strata.map(strata.value_counts()) >= 10, label)
    if strata.value_counts().min() < 10:
        strata = label
    rows = np.arange(len(frame))
    rest, test = train_test_split(rows, test_size=cfg.test_size, stratify=strata, random_state=cfg.seed)
    train, val = train_test_split(rest, test_size=cfg.val_size / (1 - cfg.test_size),
                                  stratify=strata.iloc[rest], random_state=cfg.seed)
    return Splits(np.sort(train), np.sort(val), np.sort(test))


def build_preprocessor(numeric: list[str], categorical: list[str]) -> ColumnTransformer:
    """Impute and scale numbers, one-hot encode categories. Fitted on training rows only."""
    return ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
    ], verbose_feature_names_out=False)


def build_pipeline(numeric: list[str], categorical: list[str], cfg: AuditConfig) -> Pipeline:
    """Preprocessing plus the chosen classifier."""
    if cfg.model == "logreg":
        classifier: Any = LogisticRegression(C=1.0, max_iter=2000)
    elif cfg.model == "hgb":
        classifier = HistGradientBoostingClassifier(max_depth=4, learning_rate=0.06, max_iter=150,
                                                    l2_regularization=1.0, random_state=cfg.seed)
    else:
        raise ValueError(f"Unknown model '{cfg.model}' (use 'logreg' or 'hgb')")
    return Pipeline([("prepare", build_preprocessor(numeric, categorical)), ("classifier", classifier)])


@dataclass
class ShortlistModel:
    """A fitted pipeline plus its decision rule: one cutoff, or one per group.

    ``offsets`` maps attribute -> group -> shift added to the base ``threshold``.
    """

    name: str
    pipeline: Pipeline
    features: list[str]
    threshold: float = 0.5
    offsets: dict[str, dict[str, float]] = field(default_factory=dict)

    @property
    def uses_group_thresholds(self) -> bool:
        return bool(self.offsets)

    def scores(self, frame: pd.DataFrame) -> np.ndarray:
        """Estimated probability of being shortlisted."""
        return self.pipeline.predict_proba(frame[self.features])[:, 1]

    def thresholds(self, frame: pd.DataFrame) -> np.ndarray:
        """The cutoff for each row. Groups never seen in tuning get the base cutoff."""
        values = np.full(len(frame), self.threshold, dtype=float)
        for attribute, shifts in self.offsets.items():
            values += frame[attribute].astype(str).map(shifts).fillna(0.0).to_numpy(dtype=float)
        return np.clip(values, 0.01, 0.99)

    def decide(self, frame: pd.DataFrame) -> np.ndarray:
        """1 = advance to interview, 0 = reject."""
        return (self.scores(frame) >= self.thresholds(frame)).astype(int)


def train_baseline(train: pd.DataFrame, data: Dataset, cfg: AuditConfig, name: str = "baseline",
                   sample_weight: np.ndarray | None = None) -> ShortlistModel:
    """Fit the classifier. Gender and age group are not among ``data.features``."""
    pipeline = build_pipeline(data.numeric, data.categorical, cfg)
    pipeline.fit(train[data.features], train[TARGET], classifier__sample_weight=sample_weight)
    return ShortlistModel(name, pipeline, data.features)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage B: train and audit the baseline.")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--model", choices=["logreg", "hgb"], default="logreg")
    args = parser.parse_args()
    setup_logging()
    cfg, data = AuditConfig(model=args.model), load_dataset(args.data)
    splits = split_data(data.frame, cfg)
    model = train_baseline(data.frame.iloc[splits.train], data, cfg)
    test = data.frame.iloc[splits.test]
    y, pred, score = test[TARGET].to_numpy(), model.decide(test), model.scores(test)
    print(pd.Series(audit(y, pred, score, test, cfg.fn_cost, cfg.fp_cost)).to_string())
    print(group_metrics(y, pred, score, intersection(test)).round(3).to_string())


if __name__ == "__main__":
    main()
