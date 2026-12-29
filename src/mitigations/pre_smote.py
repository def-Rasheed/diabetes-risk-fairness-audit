"""Pre-processing 1: SMOTE for mixed data (SMOTE-NC), plus a subgroup check.

``strategy="class"`` balances shortlisted vs rejected overall (standard SMOTE).
``strategy="group"`` balances them inside every gender x age group cell.

The default backend is a small implementation in this file, so results do not
depend on the installed imbalanced-learn version. ``backend="imblearn"`` uses
that library's SMOTENC instead (class strategy only).
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from src.config import PROTECTED, TARGET, AuditConfig
from src.data.load_data import Dataset
from src.metrics.fairness import intersection
from src.models.baseline import ShortlistModel, train_baseline

logger = logging.getLogger(__name__)


def _impute(train: pd.DataFrame, data: Dataset) -> pd.DataFrame:
    """SMOTE cannot measure distances to blanks; fill them with training medians."""
    return train[[*data.numeric, *data.categorical, *PROTECTED, TARGET]].assign(
        **{c: train[c].astype(float).fillna(train[c].median()) for c in data.numeric})


def _synthesize(minority: pd.DataFrame, count: int, numeric: list[str], categorical: list[str],
                scale: pd.Series, k: int, rng: np.random.Generator) -> pd.DataFrame:
    """Create ``count`` rows between minority rows and their nearest neighbors."""
    k = min(k, len(minority) - 1)
    if k < 1:  # one example only: there is nothing to interpolate with
        return minority.iloc[np.zeros(count, dtype=int)].reset_index(drop=True)
    points = (minority[numeric] / scale).to_numpy(dtype=float)
    if categorical:
        # SMOTE-NC: one differing category counts as the median numeric std.
        penalty = float(np.median(points.std(axis=0))) if numeric else 1.0
        dummies = pd.get_dummies(minority[categorical].astype(str)).to_numpy(dtype=float)
        points = np.hstack([points, dummies * penalty / np.sqrt(2)])
    neighbors = NearestNeighbors(n_neighbors=k + 1).fit(points).kneighbors(points, return_distance=False)[:, 1:]

    base = rng.integers(0, len(minority), count)
    partner = neighbors[base, rng.integers(0, k, count)]
    step = rng.random((count, 1))
    values = minority[numeric].to_numpy(dtype=float)
    new = pd.DataFrame(values[base] + step * (values[partner] - values[base]), columns=numeric)
    for column in categorical:  # most common value among the neighbors
        codes, levels = pd.factorize(minority[column])
        votes = np.stack([(codes[neighbors[base]] == i).sum(axis=1) for i in range(len(levels))], axis=1)
        new[column] = np.asarray(levels)[votes.argmax(axis=1)]
    return new


def smote_resample(train: pd.DataFrame, data: Dataset, cfg: AuditConfig, strategy: str = "class") -> pd.DataFrame:
    """Return the training rows followed by synthetic shortlisted candidates."""
    filled = _impute(train, data)
    tracked = [*data.categorical, *PROTECTED]  # carried along so subgroup effects are visible
    if cfg.smote_backend == "imblearn" and strategy == "class":
        from imblearn.over_sampling import SMOTENC

        columns = [*data.numeric, *tracked]
        sampler = SMOTENC(categorical_features=list(range(len(data.numeric), len(columns))),
                          k_neighbors=cfg.smote_k, random_state=cfg.seed)
        x, y = sampler.fit_resample(filled[columns], filled[TARGET])
        return x.assign(**{TARGET: np.asarray(y)})
    if strategy not in ("class", "group"):
        raise ValueError("strategy must be 'class' or 'group'")

    rng = np.random.default_rng(cfg.seed)
    scale = filled[data.numeric].std().replace(0, 1.0)
    cells = intersection(filled) if strategy == "group" else pd.Series("all", index=filled.index)
    parts = [filled]
    for _, cell in filled.groupby(cells, sort=True):
        minority = cell[cell[TARGET] == 1].reset_index(drop=True)
        needed = len(cell) - 2 * len(minority)
        if needed > 0 and len(minority):
            new = _synthesize(minority, needed, data.numeric, tracked, scale, cfg.smote_k, rng)
            parts.append(new.assign(**{TARGET: 1}))
    return pd.concat(parts, ignore_index=True)


def distribution_check(before: pd.DataFrame, after: pd.DataFrame) -> pd.DataFrame:
    """Size and shortlist rate of each gender x age cell before and after resampling."""
    tables = [f.groupby(intersection(f))[TARGET].agg(["size", "mean"]).add_prefix(f"{name}_")
              for name, f in (("before", before), ("after", after))]
    table = pd.concat(tables, axis=1).rename(columns=lambda c: c.replace("_size", "_n").replace("_mean", "_rate"))
    return table.rename_axis("group").reset_index()


def train_smote(train: pd.DataFrame, data: Dataset, cfg: AuditConfig,
                strategy: str = "class") -> tuple[ShortlistModel, pd.DataFrame]:
    """Fit on resampled rows. Validation and test rows are never resampled."""
    resampled = smote_resample(train, data, cfg, strategy)
    name = "smote" if strategy == "class" else "smote_group"
    logger.debug("%s: %d -> %d training rows", name, len(train), len(resampled))
    return train_baseline(resampled, data, cfg, name), distribution_check(train, resampled)
