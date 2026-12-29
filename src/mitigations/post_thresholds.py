"""Post-processing: choose decision cutoffs on validation predictions.

A group's cutoff is ``base + gender shift + age shift``. Adding shifts, instead
of tuning a free cutoff for each gender x age cell, matters because the smallest
cell has only a few shortlisted people in validation.

The search minimizes, on validation data only:
    normalized cost + penalty * mean gap + a small charge for the size of shifts
"""
from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd

from src.config import MIN_GROUP_SIZE, PROTECTED, TARGET, AuditConfig
from src.metrics.fairness import expected_cost, group_metrics, intersection
from src.models.baseline import ShortlistModel

GRID = np.round(np.arange(0.01, 1.0, 0.01), 2)
MAX_SHIFT = 25  # in grid steps, i.e. 0.25
SHIFT_CHARGE = 0.05
TARGETS = ("equalized_odds", "fnr_parity", "demographic_parity")


def tune_single_threshold(y: np.ndarray, scores: np.ndarray, fn_cost: float, fp_cost: float) -> float:
    """The one cutoff with the lowest expected cost."""
    costs = [expected_cost(y, scores >= t, fn_cost, fp_cost) for t in GRID]
    return float(GRID[int(np.argmin(costs))])


class _Search:
    """Coordinate descent over the base cutoff and the group shifts."""

    def __init__(self, y: np.ndarray, scores: np.ndarray, frame: pd.DataFrame, cfg: AuditConfig, target: str) -> None:
        if target not in TARGETS:
            raise ValueError(f"target must be one of {TARGETS}")
        y = np.asarray(y).astype(bool)
        self.cfg, self.target, self.n = cfg, target, len(y)
        cells = frame[list(PROTECTED)].astype(str).drop_duplicates().sort_values(list(PROTECTED))
        self.keys: list[tuple[str, str]] = []  # adjustable (attribute, group) pairs
        self.members: list[np.ndarray] = []  # which cells each pair covers
        self.pools: list[np.ndarray] = []  # per attribute: groups x cells
        for attribute in PROTECTED:
            sizes = frame[attribute].astype(str).value_counts()
            levels = [g for g in sorted(sizes.index) if sizes[g] >= MIN_GROUP_SIZE]
            if len(levels) < 2:
                continue
            masks = {g: (cells[attribute] == g).to_numpy() for g in levels}
            self.pools.append(np.array([masks[g] for g in levels], dtype=float))
            reference = max(levels, key=lambda g: (sizes[g], g))  # the largest group is not shifted
            for level in levels:
                if level != reference:
                    self.keys.append((attribute, level))
                    self.members.append(masks[level])
        # hits[c, t] / alarms[c, t]: TP and FP of cell c at grid cutoff t.
        hits, alarms = [], []
        for cell in cells.itertuples(index=False):
            inside = (frame[list(PROTECTED)].astype(str).to_numpy() == np.array(cell)).all(axis=1)
            above = scores[inside][:, None] >= GRID[None, :]
            hits.append(above[y[inside]].sum(axis=0))
            alarms.append(above[~y[inside]].sum(axis=0))
        self.hits, self.alarms = np.array(hits, dtype=float), np.array(alarms, dtype=float)
        self.positives = np.array([(frame[list(PROTECTED)].astype(str).to_numpy()[y] == np.array(c)).all(axis=1).sum()
                                   for c in cells.itertuples(index=False)], dtype=float)
        sizes_all = np.array([(frame[list(PROTECTED)].astype(str).to_numpy() == np.array(c)).all(axis=1).sum()
                              for c in cells.itertuples(index=False)], dtype=float)
        self.negatives = sizes_all - self.positives
        self.index = np.arange(len(cells))
        # Cost of the better trivial policy: reject everyone or invite everyone.
        self.unit = max(min(cfg.fn_cost * self.positives.sum(), cfg.fp_cost * self.negatives.sum()), 1e-9)

    def objective(self, params: np.ndarray) -> float:
        steps = np.full(len(self.index), params[0])
        for shift, member in zip(params[1:], self.members):
            steps = steps + shift * member
        steps = np.clip(steps, 0, len(GRID) - 1).astype(int)
        tp, fp = self.hits[self.index, steps], self.alarms[self.index, steps]
        cost = (self.cfg.fn_cost * (self.positives - tp).sum() + self.cfg.fp_cost * fp.sum()) / self.unit
        gaps = []
        for pool in self.pools:
            if self.target == "demographic_parity":
                pairs = [(tp + fp, self.positives + self.negatives)]
            elif self.target == "fnr_parity":
                pairs = [(tp, self.positives)]
            else:
                pairs = [(tp, self.positives), (fp, self.negatives)]
            for part, whole in pairs:
                total = pool @ whole
                rates = (pool @ part)[total > 0] / total[total > 0]
                gaps.append(rates.max() - rates.min())
        shift_size = np.abs(params[1:]).sum() / 100
        return cost + self.cfg.threshold_lambda * float(np.mean(gaps or [0])) + SHIFT_CHARGE * shift_size

    def run(self, start: int) -> np.ndarray:
        """Best parameters (in grid steps) over several starting cutoffs."""
        best, best_value = np.zeros(1 + len(self.keys)), np.inf
        for offset in (-10, 0, 10):
            params = np.zeros(1 + len(self.keys))
            params[0] = np.clip(start + offset, 0, len(GRID) - 1)
            value = self.objective(params)
            for _ in range(20):
                previous = value
                for i in range(len(params)):
                    options = range(len(GRID)) if i == 0 else range(-MAX_SHIFT, MAX_SHIFT + 1)
                    for option in options:
                        trial = params.copy()
                        trial[i] = option
                        trial_value = self.objective(trial)
                        if trial_value < value - 1e-12:
                            params, value = trial, trial_value
                if previous - value < 1e-9:
                    break
            if value < best_value - 1e-12:
                best, best_value = params, value
        return best


def optimize_group_thresholds(model: ShortlistModel, val: pd.DataFrame, cfg: AuditConfig, target: str | None = None,
                              name: str = "group_thresholds") -> ShortlistModel:
    """Copy of ``model`` with cutoffs per gender and age group, tuned on ``val``."""
    y, scores = val[TARGET].to_numpy(), model.scores(val)
    start = tune_single_threshold(y, scores, cfg.fn_cost, cfg.fp_cost)
    search = _Search(y, scores, val, cfg, target or cfg.threshold_target)
    params = search.run(int(np.argmin(np.abs(GRID - start))))
    offsets: dict[str, dict[str, float]] = {}
    for (attribute, level), shift in zip(search.keys, params[1:]):
        offsets.setdefault(attribute, {})[level] = round(float(shift) / 100, 2)
    return replace(model, name=name, threshold=float(GRID[int(params[0])]), offsets=offsets)


def threshold_audit_log(before: ShortlistModel, after: ShortlistModel, val: pd.DataFrame) -> list[dict[str, Any]]:
    """For every gender x age cell: old and new cutoff, and who is affected (validation)."""
    y, groups = val[TARGET].to_numpy(), intersection(val)
    old, new = before.decide(val), after.decide(val)
    old_rates, new_rates = group_metrics(y, old, None, groups), group_metrics(y, new, None, groups)
    log = []
    for group in old_rates.index:
        mask = (groups == group).to_numpy()
        old_cut, new_cut = before.thresholds(val[mask])[0], after.thresholds(val[mask])[0]
        log.append({
            "group": group, "n_validation": int(mask.sum()),
            "threshold_before": round(float(old_cut), 2), "threshold_after": round(float(new_cut), 2),
            "shift": round(float(new_cut - old_cut), 2),
            "moved_to_shortlist": int(((new == 1) & (old == 0))[mask].sum()),
            "moved_to_reject": int(((new == 0) & (old == 1))[mask].sum()),
            "tpr_before": round(float(old_rates.at[group, "tpr"]), 3),
            "tpr_after": round(float(new_rates.at[group, "tpr"]), 3),
        })
    return log
