"""Pick the winning method with an explicit utility-versus-fairness score.

    utility  = mean(F1, ROC AUC, 1 - cost / cost of the best trivial policy)
    fairness = mean over gender and age group of
               mean(min(1, impact ratio / 0.8), 1 - TPR gap, 1 - FPR gap)
    score    = (1 - w) * utility + w * fairness        (w = fairness_weight)

Gate first, then score: only methods whose average impact ratio reaches
``min_impact_ratio`` for gender and for age can win. Without the gate, methods
score almost the same and a model that fails the four-fifths rule can win. If
no method passes, all of them compete and the text says so.

Scores are averages over many resamples of the development data (train +
validation). The test set is only used to report the result.

CLI: ``python -m src.models.select_winner --fairness-weight 0.7``
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import ARTIFACTS_DIR, FOUR_FIFTHS, PROTECTED

# These read gender and age at decision time, which may be unlawful in hiring.
GROUP_AWARE = frozenset({"thresholds_eo", "thresholds_dp"})


@dataclass(frozen=True)
class Selection:
    """The winner, the best method that ignores group membership, and why."""

    winner: str
    group_blind_alternative: str
    ranking: pd.DataFrame
    justification: str


def score_methods(metrics: pd.DataFrame, fairness_weight: float = 0.5) -> pd.DataFrame:
    """Add utility, fairness and score. ``metrics`` is indexed by method name."""
    if not 0 <= fairness_weight <= 1:
        raise ValueError("fairness_weight must be between 0 and 1")
    value = (1 - metrics["expected_cost"] / metrics["trivial_cost"]).clip(0, 1)
    utility = (metrics["f1"] + metrics["roc_auc"] + value) / 3
    parts = []
    for attribute in PROTECTED:
        impact = (metrics[f"{attribute}_disparate_impact_ratio"] / FOUR_FIFTHS).clip(upper=1).fillna(0)
        parts.append((impact + (1 - metrics[f"{attribute}_equalized_odds_tpr_diff"])
                      + (1 - metrics[f"{attribute}_equalized_odds_fpr_diff"])) / 3)
    fairness = sum(parts) / len(parts)
    table = pd.DataFrame({"utility": utility, "fairness": fairness}).astype(float)
    table["score"] = (1 - fairness_weight) * table["utility"] + fairness_weight * table["fairness"]
    return table.sort_values("score", ascending=False, kind="stable")


def select_winner(dev_metrics: pd.DataFrame, labels: dict[str, str], fairness_weight: float = 0.5,
                  min_impact_ratio: float = FOUR_FIFTHS) -> Selection:
    """Rank the methods on development metrics and explain the choice in words."""
    scored = score_methods(dev_metrics, fairness_weight)
    ratios = dev_metrics[[f"{a}_disparate_impact_ratio" for a in PROTECTED]].astype(float).fillna(0)
    scored["passes_gate"] = (ratios >= min_impact_ratio).all(axis=1)
    top_score = str(scored.index[0])
    any_pass = bool(scored["passes_gate"].any())
    # Passing methods first, each part still ordered by score.
    ranking = scored.sort_values("passes_gate", ascending=False, kind="stable") if any_pass else scored
    winner = str(ranking.index[0])
    blind = str(next(name for name in ranking.index if name not in GROUP_AWARE))
    best, second = ranking.iloc[0], ranking.iloc[1]
    w, b = dev_metrics.loc[winner], dev_metrics.loc["baseline"]
    if min_impact_ratio <= 0:
        scope = "of all methods (the impact ratio gate is off)"
    elif any_pass:
        scope = (f"of the {int(scored['passes_gate'].sum())} methods whose average impact ratio is at least "
                 f"{min_impact_ratio:.2f} for both gender and age")
    else:
        scope = f"of all methods; none reached an impact ratio of {min_impact_ratio:.2f} for both gender and age"
    text = [
        f"{labels[winner]} has the highest development score {scope}: {best['score']:.3f} "
        f"(utility {best['utility']:.3f}, fairness {best['fairness']:.3f}, fairness weight {fairness_weight:.2f}).",
        f"Against the raw baseline, expected cost per candidate goes from {b['expected_cost']:.3f} to "
        f"{w['expected_cost']:.3f}, the gender impact ratio from {b['gender_disparate_impact_ratio']:.2f} to "
        f"{w['gender_disparate_impact_ratio']:.2f}, and the age ratio from "
        f"{b['age_group_disparate_impact_ratio']:.2f} to {w['age_group_disparate_impact_ratio']:.2f}.",
        f"The runner-up is {labels[str(ranking.index[1])]}, with {second['score']:.3f}.",
    ]
    if top_score != winner:
        text.append(f"On score alone {labels[top_score]} would lead with {scored.at[top_score, 'score']:.3f}, "
                    "but it does not pass the gate.")
    if abs(best["score"] - second["score"]) < 0.01:
        text.append("The difference is small, so treat the two as close.")
    if winner in GROUP_AWARE:
        text.append("Warning: it applies different cutoffs by gender and age, which can be unlawful in hiring. "
                    f"The best method that never reads group membership when deciding is {labels[blind]} "
                    f"(score {ranking.at[blind, 'score']:.3f}).")
    elif winner.startswith("baseline"):
        text.append("No mitigation beat the baseline under this weighting.")
    else:
        text.append("It does not read gender or age when deciding about a candidate.")
    return Selection(winner, blind, ranking, " ".join(text))


def main() -> None:
    parser = argparse.ArgumentParser(description="Re-rank a finished benchmark with another fairness weight.")
    parser.add_argument("--artifacts", type=Path, default=ARTIFACTS_DIR)
    parser.add_argument("--fairness-weight", type=float, default=0.5)
    parser.add_argument("--min-impact-ratio", type=float, default=FOUR_FIFTHS, help="0 switches the gate off")
    args = parser.parse_args()
    metrics = pd.read_csv(args.artifacts / "selection_metrics.csv", index_col="method").replace({np.inf: np.nan})
    result = select_winner(metrics, metrics["label"].to_dict(), args.fairness_weight,
                           args.min_impact_ratio)
    print(result.ranking.round(3).to_string(), "\n\n" + result.justification)


if __name__ == "__main__":
    main()
