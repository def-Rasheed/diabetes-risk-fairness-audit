"""What the web app calls: load the bundle, judge one candidate, audit a CSV.

Kept apart from Streamlit so it can be tested and reused without a browser.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn

from src.config import ARTIFACTS_DIR, PROTECTED, TARGET
from src.data.load_data import NEGATIVE, POSITIVE, standardize
from src.metrics.fairness import fairness_metrics, group_metrics, utility_metrics
from src.models.explain import explain_rows

DECISION = {1: "Advance to interview", 0: "Do not advance"}


class BundleError(RuntimeError):
    """The saved models are missing or were made with another scikit-learn version."""


def load_bundle(path: Path = ARTIFACTS_DIR / "model_bundle.joblib") -> dict[str, Any]:
    """Load the models saved by the benchmark. Only open bundles you created yourself."""
    if not path.exists():
        raise BundleError("No trained models found. Run the benchmark first.")
    try:
        bundle = joblib.load(path)
        saved = bundle["metadata"]["versions"]["scikit-learn"]
    except Exception as error:  # pickles from other versions fail in many ways
        raise BundleError(f"The saved models cannot be opened ({type(error).__name__}). Run the benchmark again.") from error
    if saved.split(".")[:2] != sklearn.__version__.split(".")[:2]:
        raise BundleError(f"The models were saved with scikit-learn {saved}, but {sklearn.__version__} is installed. "
                          "Run the benchmark again.")
    return bundle


def prepare_candidates(raw: pd.DataFrame, bundle: dict[str, Any]) -> tuple[pd.DataFrame, list[str]]:
    """Match columns to the training data. Returns the table and any warnings."""
    frame, notes = standardize(raw, require_target=False), []
    for column, spec in bundle["schema"].items():
        if column not in frame.columns:
            notes.append(f"Column '{column}' is missing; a typical value was used.")
            frame[column] = np.nan if spec["type"] == "numeric" else spec["default"]
        elif spec["type"] == "numeric":
            numbers = pd.to_numeric(frame[column], errors="coerce")
            bad = int((numbers.isna() & frame[column].notna()).sum())
            if bad:
                notes.append(f"{bad} value(s) in '{column}' are not numbers; a typical value was used.")
            frame[column] = numbers.astype(float)
        else:
            frame[column] = frame[column].astype(object).where(frame[column].notna(), "Missing").astype(str)
            unknown = sorted(set(frame[column]) - set(spec["options"]) - {"Missing"})
            if unknown:
                notes.append(f"'{column}' has values the model never saw: {', '.join(unknown[:5])}.")
    for attribute, known in bundle["groups"].items():
        unknown = sorted(set(frame[attribute]) - set(known))
        if unknown:
            notes.append(f"'{attribute}' has groups absent from training: {', '.join(unknown[:5])}. "
                         "Results for them are unreliable.")
    return frame, notes


def evaluate_candidate(values: dict[str, Any], bundle: dict[str, Any], method: str | None = None) -> dict[str, Any]:
    """Baseline and mitigated decision for one person, with reasons."""
    method = method or bundle["metadata"]["winner"]
    frame, notes = prepare_candidates(pd.DataFrame([values]), bundle)
    result: dict[str, Any] = {"method": method, "notes": notes}
    for key, name in (("baseline", "baseline"), ("mitigated", method)):
        model = bundle["models"][name]
        decision = int(model.decide(frame)[0])
        result[key] = {"probability": float(model.scores(frame)[0]), "threshold": float(model.thresholds(frame)[0]),
                       "decision": decision, "text": DECISION[decision]}
    parts = explain_rows(bundle["models"][method], frame, bundle["references"][method]).iloc[0]
    order = parts.abs().sort_values(ascending=False).index
    result["contributions"] = parts[order]
    helped, hurt = [c for c in order if parts[c] > 0.05][:2], [c for c in order if parts[c] < -0.05][:2]
    readable = lambda names: " and ".join(n.replace("_", " ") for n in names)  # noqa: E731
    sentence = [f"Helped most by {readable(helped)}." if helped else "", f"Held back most by {readable(hurt)}." if hurt else ""]
    result["reason"] = " ".join(s for s in sentence if s) or "Close to the average candidate on every feature."
    return result


def group_what_if(values: dict[str, Any], bundle: dict[str, Any], method: str | None = None) -> pd.DataFrame:
    """The same person in every gender and age group: does the decision change?

    Only the group label changes. ``years_experience`` and other proxies stay as
    entered, so this tests direct use of the label, not indirect bias.
    """
    method = method or bundle["metadata"]["winner"]
    rows = []
    for gender in bundle["groups"]["gender"]:
        for age in bundle["groups"]["age_group"]:
            outcome = evaluate_candidate({**values, "gender": gender, "age_group": age}, bundle, method)["mitigated"]
            rows.append({"gender": gender, "age_group": age, "probability": outcome["probability"],
                         "cutoff": outcome["threshold"], "decision": outcome["text"]})
    return pd.DataFrame(rows)


def audit_batch(raw: pd.DataFrame, bundle: dict[str, Any], method: str | None = None) -> dict[str, Any]:
    """Score a CSV and summarize how each group fares under both models."""
    if raw.empty:
        raise ValueError("The file has no rows")
    method = method or bundle["metadata"]["winner"]
    frame, notes = prepare_candidates(raw, bundle)
    baseline, model = bundle["models"]["baseline"], bundle["models"][method]
    before, after = baseline.decide(frame), model.decide(frame)
    parts = explain_rows(model, frame, bundle["references"][method])

    report = raw.reset_index(drop=True).copy()
    report["audit_age_group"] = frame["age_group"]
    report["baseline_probability"] = baseline.scores(frame).round(4)
    report["baseline_decision"] = [DECISION[d] for d in before]
    report["mitigated_probability"] = model.scores(frame).round(4)
    report["mitigated_cutoff"] = model.thresholds(frame).round(2)
    report["mitigated_decision"] = [DECISION[d] for d in after]
    report["decision_changed"] = np.where(before != after, "yes", "no")
    report["strongest_factor"] = parts.abs().idxmax(axis=1).to_numpy()

    truth = None
    if TARGET in frame.columns:
        text = frame[TARGET].astype(str).str.strip().str.lower()
        if text.isin(POSITIVE | NEGATIVE).all():
            truth = text.isin(POSITIVE).astype(int).to_numpy()
        else:
            notes.append("The outcome column has blank or unknown values, so accuracy was not computed.")
    reference = truth if truth is not None else np.zeros(len(frame), dtype=int)
    groups, fairness = [], []
    for attribute in PROTECTED:
        table = {"attribute": attribute}
        for name, decisions in (("baseline", before), ("mitigated", after)):
            rates = group_metrics(reference, decisions, None, frame[attribute])
            table |= {"group": rates.index, "n": rates["n"].astype(int).to_numpy(),
                      f"{name}_shortlist_rate": rates["selection_rate"].to_numpy()}
            gaps = fairness_metrics(reference, decisions, frame[attribute])
            fairness.append({"attribute": attribute, "model": name, "impact_ratio": gaps["disparate_impact_ratio"],
                             "passes_four_fifths": gaps["passes_four_fifths"],
                             **({"tpr_gap": gaps["equalized_odds_tpr_diff"], "fpr_gap": gaps["equalized_odds_fpr_diff"]}
                                if truth is not None else {})})
        groups.append(pd.DataFrame(table))
    utility = None
    if truth is not None:
        utility = pd.DataFrame({n: utility_metrics(truth, d, m.scores(frame)) for n, d, m in
                                (("baseline", before, baseline), ("mitigated", after, model))}).T
    return {"report": report, "notes": notes, "groups": pd.concat(groups, ignore_index=True),
            "fairness": pd.DataFrame(fairness), "utility": utility, "changed": int((before != after).sum())}
