"""Utility, fairness and cost metrics.

Every gap is "largest group value minus smallest". Groups smaller than
``MIN_GROUP_SIZE`` stay in the per-group table but are left out of the gaps,
because rates based on a handful of people are mostly noise.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.config import FOUR_FIFTHS, MIN_GROUP_SIZE, PROTECTED


def _ratio(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator else float("nan")


def utility_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray | None = None) -> dict[str, float]:
    """Accuracy, precision, recall, F1, ROC AUC and the raw error rates."""
    y, p = np.asarray(y_true).astype(bool), np.asarray(y_pred).astype(bool)
    tp, fp, fn, tn = int((y & p).sum()), int((~y & p).sum()), int((y & ~p).sum()), int((~y & ~p).sum())
    recall = _ratio(tp, tp + fn)
    has_auc = y_score is not None and 0 < y.sum() < len(y)
    return {
        "accuracy": _ratio(tp + tn, len(y)),
        "precision": _ratio(tp, tp + fp) if tp + fp else 0.0,
        "recall": recall,
        "f1": _ratio(2 * tp, 2 * tp + fp + fn) if y.any() else float("nan"),
        "roc_auc": float(roc_auc_score(y, y_score)) if has_auc else float("nan"),
        "selection_rate": float(p.mean()) if len(p) else float("nan"),
        "tpr": recall, "fnr": 1 - recall, "fpr": _ratio(fp, fp + tn),
    }


def group_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray | None,
                  groups: pd.Series | np.ndarray) -> pd.DataFrame:
    """One row of :func:`utility_metrics` per group, with its size."""
    y, p, g = np.asarray(y_true), np.asarray(y_pred), np.asarray(groups).astype(str)
    s = None if y_score is None else np.asarray(y_score)
    rows = {}
    for name in sorted(set(g)):
        mask = g == name
        rows[name] = {"n": int(mask.sum()), "positives": int(y[mask].sum()),
                      **utility_metrics(y[mask], p[mask], None if s is None else s[mask])}
    return pd.DataFrame(rows).T.rename_axis("group")


def _gap(values: pd.Series) -> float:
    values = values.dropna()
    return float(values.max() - values.min()) if len(values) else float("nan")


def fairness_metrics(y_true: np.ndarray, y_pred: np.ndarray, groups: pd.Series | np.ndarray,
                     min_group_size: int = MIN_GROUP_SIZE) -> dict[str, float | bool]:
    """Gaps between groups for one protected attribute.

    ``fnr_parity_gap`` always equals ``equalized_odds_tpr_diff`` because
    FNR = 1 - TPR. Both are reported since audits quote either name.
    """
    table = group_metrics(y_true, y_pred, None, groups)
    table = table[table["n"] >= min_group_size]
    rates = table["selection_rate"]
    # If nobody is selected the ratio is undefined, which must not count as a pass.
    impact = _ratio(rates.min(), rates.max()) if len(rates) else float("nan")
    return {
        "demographic_parity_difference": _gap(rates),
        "disparate_impact_ratio": impact,
        "passes_four_fifths": bool(impact >= FOUR_FIFTHS),
        "equalized_odds_tpr_diff": _gap(table["tpr"]),
        "equalized_odds_fpr_diff": _gap(table["fpr"]),
        "fnr_parity_gap": _gap(table["fnr"]),
    }


def expected_cost(y_true: np.ndarray, y_pred: np.ndarray, fn_cost: float, fp_cost: float) -> float:
    """Average cost per candidate of missed (FN) and wasted (FP) interviews."""
    y, p = np.asarray(y_true).astype(bool), np.asarray(y_pred).astype(bool)
    return float((fn_cost * (y & ~p).sum() + fp_cost * (~y & p).sum()) / len(y))


def intersection(frame: pd.DataFrame, attributes: tuple[str, ...] = PROTECTED) -> pd.Series:
    """Combined group label such as ``Female | 45+``."""
    return frame[list(attributes)].astype(str).agg(" | ".join, axis=1)


def audit(y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray, frame: pd.DataFrame,
          fn_cost: float, fp_cost: float) -> dict[str, float | bool]:
    """All metrics of one model as a flat dict.

    Unprefixed fairness metrics are the worse of gender and age group; the
    ``gender_``, ``age_group_`` and ``intersection_`` versions hold the detail.
    """
    result: dict[str, float | bool] = {
        k: v for k, v in utility_metrics(y_true, y_pred, y_score).items() if k not in ("tpr",)}
    result["expected_cost"] = expected_cost(y_true, y_pred, fn_cost, fp_cost)
    single = {a: fairness_metrics(y_true, y_pred, frame[a]) for a in PROTECTED}
    for key in next(iter(single.values())):
        values = [single[a][key] for a in PROTECTED]
        if key == "passes_four_fifths":
            result[key] = all(values)
        else:
            result[key] = float(min(values) if key == "disparate_impact_ratio" else max(values))
    for name, metrics in {**single, "intersection": fairness_metrics(y_true, y_pred, intersection(frame))}.items():
        result.update({f"{name}_{key}": value for key, value in metrics.items()})
    return result
