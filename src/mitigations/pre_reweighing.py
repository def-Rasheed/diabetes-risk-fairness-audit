"""Pre-processing 2: reweighing (Kamiran & Calders, 2012).

Each row gets ``P(group) * P(label) / P(group, label)``. After weighting, group
and label are statistically independent: shortlisted women count for more,
shortlisted men for less. No row is changed or invented.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import TARGET, AuditConfig
from src.data.load_data import Dataset
from src.metrics.fairness import intersection
from src.models.baseline import ShortlistModel, train_baseline


def reweighing_weights(groups: pd.Series, labels: pd.Series) -> np.ndarray:
    """Weights that make ``groups`` and ``labels`` independent; they average 1."""
    g, y = pd.Series(np.asarray(groups)), pd.Series(np.asarray(labels))
    n = len(g)
    joint = pd.Series(1, index=range(n)).groupby([g, y]).transform("sum")
    return (g.map(g.value_counts()) * y.map(y.value_counts()) / (n * joint)).to_numpy(dtype=float)


def train_reweighed(train: pd.DataFrame, data: Dataset, cfg: AuditConfig) -> ShortlistModel:
    """Fit the classifier with reweighing over gender x age group cells."""
    weights = reweighing_weights(intersection(train), train[TARGET])
    return train_baseline(train, data, cfg, "reweighing", weights)
