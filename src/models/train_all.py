"""Train the baseline and every mitigation on one split.

All models except the raw baseline get their cutoff tuned on validation for the
same cost, so differences come from the mitigation and not from the cutoff.
``baseline_tuned`` is the control: no mitigation, only a tuned cutoff.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import pandas as pd

from src.config import TARGET, AuditConfig
from src.data.load_data import Dataset
from src.mitigations.in_cost_sensitive import train_cost_sensitive, train_fair_regularized
from src.mitigations.post_thresholds import optimize_group_thresholds, tune_single_threshold
from src.mitigations.pre_reweighing import train_reweighed
from src.mitigations.pre_smote import train_smote
from src.models.baseline import ShortlistModel, Splits, train_baseline

# name -> (label for charts and slides, tier)
METHODS: dict[str, tuple[str, str]] = {
    "baseline": ("Baseline (cutoff 0.50)", "Baseline"),
    "baseline_tuned": ("Baseline, tuned cutoff", "Baseline"),
    "smote": ("SMOTE", "Pre-processing"),
    "smote_group": ("SMOTE per group", "Pre-processing"),
    "reweighing": ("Reweighing", "Pre-processing"),
    "cost_sensitive": ("Cost-sensitive weights", "In-processing"),
    "fair_regularized": ("Fairness-regularized", "In-processing"),
    "thresholds_eo": ("Group cutoffs (eq. odds)", "Post-processing"),
    "thresholds_dp": ("Group cutoffs (parity)", "Post-processing"),
}


@dataclass
class TrainingResult:
    """Fitted models and the SMOTE subgroup checks."""

    models: dict[str, ShortlistModel]
    smote_checks: dict[str, pd.DataFrame]


def _with_cutoff(name: str, model: ShortlistModel, val: pd.DataFrame, cfg: AuditConfig) -> ShortlistModel:
    if name == "baseline":
        return model
    if name.startswith("thresholds_"):
        target = "demographic_parity" if name == "thresholds_dp" else cfg.threshold_target
        return optimize_group_thresholds(model, val, cfg, target, name)
    cutoff = tune_single_threshold(val[TARGET].to_numpy(), model.scores(val), cfg.fn_cost, cfg.fp_cost)
    return replace(model, name=name, threshold=cutoff)


def train_all(data: Dataset, splits: Splits, cfg: AuditConfig) -> TrainingResult:
    """Fit every method on train and tune cutoffs on validation. Test is untouched."""
    train, val = data.frame.iloc[splits.train], data.frame.iloc[splits.val]
    base = train_baseline(train, data, cfg)
    smote, check_class = train_smote(train, data, cfg, "class")
    smote_group, check_group = train_smote(train, data, cfg, "group")
    fitted = {
        "baseline": base, "baseline_tuned": base, "smote": smote, "smote_group": smote_group,
        "reweighing": train_reweighed(train, data, cfg), "cost_sensitive": train_cost_sensitive(train, data, cfg),
        "fair_regularized": train_fair_regularized(train, data, cfg),
        "thresholds_eo": base, "thresholds_dp": base,
    }
    models = {name: _with_cutoff(name, model, val, cfg) for name, model in fitted.items()}
    return TrainingResult(models, {"smote": check_class, "smote_group": check_group})
