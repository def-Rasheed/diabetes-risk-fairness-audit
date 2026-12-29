"""Explanations that need no extra packages.

Linear models get exact contributions: coefficient * (value - training average),
in log-odds. This is what SHAP returns for a linear model with independent
features. For tree models, each feature is swapped for a typical value and the
change in log-odds is reported.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.models.baseline import ShortlistModel


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _column_owner(model: ShortlistModel) -> list[str]:
    """The original feature behind each column the classifier sees."""
    owners: list[str] = []
    for name, step, columns in model.pipeline.named_steps["prepare"].transformers_:
        if name == "num":
            owners += list(columns)
        elif name == "cat" and len(columns):
            for column, levels in zip(columns, step.categories_):
                owners += [column] * len(levels)
    return owners


def build_reference(model: ShortlistModel, train: pd.DataFrame, numeric: list[str]) -> dict[str, object]:
    """Averages needed to explain single decisions. Contains no individual records."""
    typical = {c: float(train[c].median()) if c in numeric else str(train[c].mode().iloc[0])
               for c in model.features}
    matrix = np.asarray(model.pipeline.named_steps["prepare"].transform(train[model.features]), dtype=float)
    return {"typical": typical, "mean_vector": matrix.mean(axis=0)}


def explain_rows(model: ShortlistModel, frame: pd.DataFrame, reference: dict) -> pd.DataFrame:
    """Contribution (log-odds) of each feature for each row; positive helps the candidate."""
    classifier = model.pipeline.named_steps["classifier"]
    if hasattr(classifier, "coef_"):
        matrix = np.asarray(model.pipeline.named_steps["prepare"].transform(frame[model.features]), dtype=float)
        parts = pd.DataFrame((matrix - reference["mean_vector"]) * classifier.coef_[0], index=frame.index)
        return parts.T.groupby(_column_owner(model)).sum().T[model.features]
    actual = _logit(model.scores(frame))
    return pd.DataFrame({
        feature: actual - _logit(model.scores(frame.assign(**{feature: reference["typical"][feature]})))
        for feature in model.features}, index=frame.index)


def permutation_importance_auc(model: ShortlistModel, frame: pd.DataFrame, y: np.ndarray, seed: int,
                               repeats: int = 10) -> pd.DataFrame:
    """Drop in ROC AUC when one feature is shuffled, averaged over ``repeats``."""
    rng = np.random.default_rng(seed)
    full = roc_auc_score(y, model.scores(frame))
    rows = []
    for feature in model.features:
        drops = [full - roc_auc_score(y, model.scores(
            frame.assign(**{feature: frame[feature].to_numpy()[rng.permutation(len(frame))]})))
            for _ in range(repeats)]
        rows.append({"feature": feature, "importance": float(np.mean(drops)), "std": float(np.std(drops))})
    return pd.DataFrame(rows).sort_values("importance", ascending=False, ignore_index=True)
