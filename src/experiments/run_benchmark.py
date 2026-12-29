"""Stage C: train every method, compare them, pick a winner and export everything.

CLI: ``python -m src.experiments.run_benchmark``
     ``python -m src.experiments.run_benchmark --fn-cost 1 --fp-cost 1 --fairness-weight 0.7``
"""
from __future__ import annotations

import argparse
import json
import logging
import platform
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn

from src.config import (ARTIFACTS_DIR, DISCLAIMER, MIN_GROUP_SIZE, PROTECTED, SEED, TARGET, TRUE_MERIT, AuditConfig,
                        setup_logging)
from src.data.eda import run_eda
from src.data.load_data import Dataset, load_dataset
from src.experiments import figures as fg
from src.experiments.reporting import write_reports
from src.metrics.fairness import audit, fairness_metrics, group_metrics, intersection
from src.mitigations.in_cost_sensitive import train_fair_regularized
from src.mitigations.post_thresholds import threshold_audit_log, tune_single_threshold
from src.models.baseline import ShortlistModel, Splits, split_data, train_baseline
from src.models.explain import build_reference, permutation_importance_auc
from src.models.select_winner import select_winner
from src.models.train_all import METHODS, train_all

logger = logging.getLogger(__name__)
LABELS = {name: label for name, (label, _) in METHODS.items()}
PROXY_AUC = 0.55  # a feature counts as a proxy when it predicts a protected attribute this well


def evaluate(frame: pd.DataFrame, decisions: dict[str, np.ndarray], models: dict[str, ShortlistModel],
             cfg: AuditConfig) -> pd.DataFrame:
    """One row of metrics per method."""
    y = frame[TARGET].to_numpy()
    trivial = min(cfg.fn_cost * y.mean(), cfg.fp_cost * (1 - y.mean()))
    rows = {}
    for name, pred in decisions.items():
        rows[name] = {"label": METHODS[name][0], "tier": METHODS[name][1], "threshold": models[name].threshold,
                      **audit(y, pred, models[name].scores(frame), frame, cfg.fn_cost, cfg.fp_cost),
                      "trivial_cost": trivial}
        if TRUE_MERIT in frame.columns:  # synthetic data only; informative, never used to choose
            truth = frame[TRUE_MERIT].to_numpy()
            rows[name]["true_merit_recall"] = float(pred[truth == 1].mean())
            for a in PROTECTED:
                rows[name][f"{a}_true_merit_tpr_gap"] = fairness_metrics(truth, pred, frame[a])["equalized_odds_tpr_diff"]
    return pd.DataFrame(rows).T.rename_axis("method").infer_objects()


def development_resamples(data: Dataset, splits: Splits, cfg: AuditConfig, repeats: int) -> pd.DataFrame:
    """Metrics of every method on ``repeats`` random re-splits of the development rows.

    Development = train + validation. Each repeat trains, tunes and scores on
    separate parts of it, so the choice of winner does not hang on one small
    validation set, and the test rows are never involved.
    """
    rows = np.sort(np.concatenate([splits.train, splits.val]))
    dev = replace(data, frame=data.frame.iloc[rows].reset_index(drop=True))
    runs = []
    for i in range(repeats):
        run_cfg = replace(cfg, seed=cfg.seed + 1000 + i)
        parts = split_data(dev.frame, run_cfg)
        models = train_all(dev, parts, run_cfg).models
        held_out = dev.frame.iloc[parts.test]
        table = evaluate(held_out, {n: m.decide(held_out) for n, m in models.items()}, models, run_cfg)
        runs.append(table.assign(repeat=i))
    return pd.concat(runs)


def summarize_resamples(runs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mean of every metric, and a mean/sd table for the headline metrics."""
    numeric = runs.drop(columns=["label", "tier", "repeat"]).astype(float).groupby(level=0)
    means, spread = numeric.mean().loc[list(METHODS)], numeric.std().loc[list(METHODS)]
    columns = ["accuracy", "f1", "roc_auc", "recall", "selection_rate", "expected_cost",
               "gender_disparate_impact_ratio", "age_group_disparate_impact_ratio", "disparate_impact_ratio",
               "equalized_odds_tpr_diff", "equalized_odds_fpr_diff"]
    stability = means[columns].add_suffix("_mean").join(spread[columns].add_suffix("_sd"))
    stability["repeats"] = runs["repeat"].nunique()
    labels = pd.Series(LABELS, name="label")
    return means.assign(label=labels), stability.assign(label=labels)


def proxy_ablation(data: Dataset, splits: Splits, cfg: AuditConfig, proxies: pd.DataFrame) -> pd.DataFrame:
    """Does hiding gender/age, or also their proxies, make the model fair?"""
    single = proxies[proxies["feature"] != "ALL FEATURES"]
    flagged = set(single.loc[single["auc"] >= PROXY_AUC, "feature"])
    keep_num, keep_cat = ([c for c in part if c not in flagged] for part in (data.numeric, data.categorical))
    variants = {"Uses gender and age": (data.numeric, [*data.categorical, *PROTECTED]),
                "Gender and age hidden (our baseline)": (data.numeric, data.categorical)}
    if flagged and (keep_num or keep_cat):
        variants["Proxies removed too"] = (keep_num, keep_cat)
    rows = []
    train, val, test = (data.frame.iloc[i] for i in (splits.train, splits.val, splits.test))
    for label, (numeric, categorical) in variants.items():
        model = train_baseline(train, replace(data, numeric=numeric, categorical=categorical), cfg)
        model.threshold = tune_single_threshold(val[TARGET].to_numpy(), model.scores(val), cfg.fn_cost, cfg.fp_cost)
        metrics = audit(test[TARGET].to_numpy(), model.decide(test), model.scores(test), test, cfg.fn_cost, cfg.fp_cost)
        rows.append({"variant": label, "features": len(numeric) + len(categorical),
                     **{k: metrics[k] for k in ("roc_auc", "f1", "expected_cost", "gender_disparate_impact_ratio",
                                                "age_group_disparate_impact_ratio")}})
    return pd.DataFrame(rows).assign(removed_proxies=", ".join(sorted(flagged)))


def cost_framings(data: Dataset, splits: Splits, cfg: AuditConfig) -> pd.DataFrame:
    """Repeat the comparison under other views of which error is worse."""
    test, rows = data.frame.iloc[splits.test], []
    for fn, fp in dict.fromkeys([(cfg.fn_cost, cfg.fp_cost), (5.0, 1.0), (1.0, 1.0), (1.0, 3.0)]):
        run_cfg = replace(cfg, fn_cost=fn, fp_cost=fp)
        models = train_all(data, splits, run_cfg).models
        table = evaluate(test, {n: m.decide(test) for n, m in models.items()}, models, run_cfg)
        rows.append(table[["label", "threshold", "selection_rate", "recall", "precision", "expected_cost",
                           "gender_disparate_impact_ratio", "age_group_disparate_impact_ratio"]]
                    .reset_index().assign(fn_cost=fn, fp_cost=fp))
    return pd.concat(rows, ignore_index=True)


def lambda_sweep(data: Dataset, splits: Splits, cfg: AuditConfig) -> pd.DataFrame:
    """Fairness penalty strength against cost and impact ratio, on validation."""
    train, val, rows = data.frame.iloc[splits.train], data.frame.iloc[splits.val], []
    for strength in sorted({0.0, 1.0, 3.0, 10.0, 30.0, 100.0, cfg.fairness_lambda}):
        model = train_fair_regularized(train, data, cfg, strength)
        y, scores = val[TARGET].to_numpy(), model.scores(val)
        model.threshold = tune_single_threshold(y, scores, cfg.fn_cost, cfg.fp_cost)
        rows.append({"fairness_lambda": strength,
                     **audit(y, model.decide(val), scores, val, cfg.fn_cost, cfg.fp_cost)})
    return pd.DataFrame(rows)


def _clean(value: Any) -> Any:
    """Make numpy values and NaN valid JSON."""
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    return value


def _feature_schema(data: Dataset, train: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """What the app needs to draw a form: types, ranges, options and typical values."""
    schema: dict[str, dict[str, Any]] = {}
    for column in data.numeric:
        values = train[column].dropna()
        schema[column] = {"type": "numeric", "min": float(values.min()), "max": float(values.max()),
                          "default": float(values.median()), "integer": bool((values % 1 == 0).all())}
    for column in data.categorical:
        schema[column] = {"type": "categorical", "options": sorted(train[column].unique()),
                          "default": str(train[column].mode().iloc[0])}
    return schema


def check_group_sizes(data: Dataset, cfg: AuditConfig) -> None:
    """Stop early when groups are too small for any gap to be measured."""
    needed = int(np.ceil(MIN_GROUP_SIZE / ((1 - cfg.test_size) * cfg.test_size)))
    for attribute in PROTECTED:
        counts = data.frame[attribute].value_counts()
        if (counts >= needed).sum() < 2:
            raise ValueError(f"'{attribute}' needs at least two groups with {needed} or more candidates to be audited; "
                             f"found {counts.to_dict()}")


def run_benchmark(data: Dataset, cfg: AuditConfig, out: Path = ARTIFACTS_DIR, repeats: int = 20) -> pd.DataFrame:
    """Run the full comparison and write all artifacts. Returns the test metrics."""
    check_group_sizes(data, cfg)
    figures = out / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    eda = run_eda(data, out)
    splits = split_data(data.frame, cfg)
    train, val, test = (data.frame.iloc[i] for i in (splits.train, splits.val, splits.test))
    logger.info("Split: %d train, %d validation, %d test", len(train), len(val), len(test))

    result = train_all(data, splits, cfg)
    models = result.models
    logger.info("Comparing methods on %d resamples of the development data", repeats)
    runs = development_resamples(data, splits, cfg, repeats)
    selection_metrics, stability = summarize_resamples(runs)
    selection = select_winner(selection_metrics, LABELS, cfg.fairness_weight, cfg.min_impact_ratio)
    winner = selection.winner
    logger.info("Winner: %s", selection.justification)

    decisions = {name: model.decide(test) for name, model in models.items()}
    metrics = evaluate(test, decisions, models, cfg)
    metrics.insert(2, "winner", metrics.index == winner)
    metrics = metrics.join(selection.ranking.add_prefix("selection_"))

    groups = pd.concat([
        group_metrics(test[TARGET], decisions[name], models[name].scores(test), key).assign(method=name, slice=label)
        for name in models for label, key in [*((a, test[a]) for a in PROTECTED), ("intersection", intersection(test))]
    ]).reset_index()
    logs = {n: threshold_audit_log(models["baseline_tuned"], models[n], val) for n in ("thresholds_eo", "thresholds_dp")}
    importance = permutation_importance_auc(models[winner], val, val[TARGET].to_numpy(), cfg.seed)
    sweep, ablation = lambda_sweep(data, splits, cfg), proxy_ablation(data, splits, cfg, eda["proxies"])
    framings = cost_framings(data, splits, cfg)

    merit = None
    if TRUE_MERIT in test.columns:
        qualified = test[test[TRUE_MERIT] == 1]
        makers = {"Past recruiters": qualified[TARGET].to_numpy(), LABELS["baseline"]: models["baseline"].decide(qualified),
                  LABELS["baseline_tuned"]: models["baseline_tuned"].decide(qualified),
                  f"Winner: {LABELS[winner]}": models[winner].decide(qualified)}
        if winner in ("baseline", "baseline_tuned"):
            makers.pop(f"Winner: {LABELS[winner]}")
        merit = pd.DataFrame({m: pd.concat([pd.Series(p, index=qualified.index).groupby(qualified[a]).mean()
                                            for a in PROTECTED]) for m, p in makers.items()})
        order = ["Male", "Female", "<30", "30-44", "45+"]
        merit = merit.loc[[g for g in order if g in merit.index]]
        merit.rename_axis("group").to_csv(out / "true_merit_check.csv")

    # Tables
    metrics.to_csv(out / "metrics_comparison.csv")
    selection_metrics.to_csv(out / "selection_metrics.csv", index_label="method")
    groups.to_csv(out / "group_metrics.csv", index=False)
    importance.to_csv(out / "feature_importance.csv", index=False)
    sweep.to_csv(out / "lambda_sweep.csv", index=False)
    ablation.to_csv(out / "proxy_ablation.csv", index=False)
    framings.to_csv(out / "cost_framings.csv", index=False)
    pd.concat([t.assign(method=n) for n, t in result.smote_checks.items()]).to_csv(
        out / "smote_distribution_check.csv", index=False)
    stability.to_csv(out / "stability.csv", index_label="method")
    metadata = {"source": data.source, "is_synthetic": data.is_synthetic, "config": asdict(cfg),
                "rows": {"train": len(train), "validation": len(val), "test": len(test)}, "winner": winner,
                "group_blind_alternative": selection.group_blind_alternative, "justification": selection.justification,
                "disclaimer": DISCLAIMER, "labels": LABELS,
                "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                             "numpy": np.__version__, "pandas": pd.__version__}}
    (out / "metrics_comparison.json").write_text(json.dumps(_clean(
        {**metadata, "ranking": selection.ranking.to_dict("index"), "test_metrics": metrics.to_dict("index")}),
        indent=2), encoding="utf-8")
    (out / "threshold_audit_log.json").write_text(json.dumps(_clean(
        {n: {"base": models[n].threshold, "shifts": models[n].offsets, "groups": log} for n, log in logs.items()}),
        indent=2), encoding="utf-8")
    (out / "split_indices.json").write_text(json.dumps(splits.to_dict()), encoding="utf-8")
    joblib.dump({"models": models, "metadata": metadata, "schema": _feature_schema(data, train),
                 "references": {n: build_reference(m, train, data.numeric) for n, m in models.items()},
                 "groups": {a: sorted(train[a].unique()) for a in PROTECTED}}, out / "model_bundle.joblib")

    # Figures
    src = data.source
    fg.tradeoff(metrics, winner, figures / "07_tradeoff.png", src)
    fg.metric_bars(metrics, {"gender_disparate_impact_ratio": "Impact ratio, gender (higher)",
                             "age_group_disparate_impact_ratio": "Impact ratio, age (higher)",
                             "equalized_odds_tpr_diff": "TPR gap (lower)", "equalized_odds_fpr_diff": "FPR gap (lower)"},
                   winner, figures / "08_fairness_metrics.png", src, "Fairness by method",
                   "Test set. Blue: winner. Dashed: four-fifths rule. Gaps are the worse of gender and age",
                   ("gender_disparate_impact_ratio", "age_group_disparate_impact_ratio"))
    fg.metric_bars(metrics, {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall", "f1": "F1",
                             "roc_auc": "ROC AUC"}, winner, figures / "09_utility_metrics.png", src,
                   "Utility by method", "Test set, measured against past decisions. Blue: winner")
    fg.heatmap(metrics, {"accuracy": ("Accuracy", True), "precision": ("Precision", True), "recall": ("Recall", True),
                         "f1": ("F1", True), "roc_auc": ("ROC AUC", True), "expected_cost": ("Cost", False),
                         "gender_disparate_impact_ratio": ("Impact ratio\ngender", True),
                         "age_group_disparate_impact_ratio": ("Impact ratio\nage", True),
                         "equalized_odds_tpr_diff": ("TPR gap", False), "equalized_odds_fpr_diff": ("FPR gap", False)},
               figures / "10_metric_heatmap.png", src)
    cells = groups[groups["slice"] == "intersection"].set_index("group")
    fg.group_change(cells[cells["method"] == "baseline"], cells[cells["method"] == winner], LABELS[winner],
                    figures / "11_group_change.png", src)
    fg.threshold_shifts(logs, LABELS, figures / "12_threshold_shifts.png", src)
    fg.simple_bars(importance["feature"].tolist(), importance["importance"].to_numpy(),
                   figures / "13_feature_importance.png", src, "What the winning model relies on",
                   "Drop in validation ROC AUC when a feature is shuffled", "{:.3f}")
    fg.lambda_sweep(sweep, cfg.fairness_lambda, figures / "14_lambda_sweep.png", src)
    fg.simple_bars(ablation["variant"].tolist(), ablation["gender_disparate_impact_ratio"].to_numpy(),
                   figures / "15_proxy_ablation.png", src, "Does hiding gender and age remove the gap?",
                   "Gender impact ratio on the test set, tuned cutoff. Dashed: four-fifths rule", rule=0.8)
    fg.simple_bars(stability["label"].tolist(), stability["disparate_impact_ratio_mean"].to_numpy(),
                   figures / "16_stability.png", src, f"How stable is fairness over {repeats} resamples?",
                   "Worse impact ratio, gender or age: mean and standard deviation. Dashed: four-fifths rule",
                   rule=0.8, errors=stability["disparate_impact_ratio_sd"].to_numpy())
    if merit is not None:
        fg.true_merit(merit, figures / "17_true_merit.png", src)
    write_reports(out, data, eda, metrics, selection, stability, ablation, framings, merit, logs, result.smote_checks, cfg)
    logger.info("All artifacts are in %s", out)
    return metrics


def main() -> None:
    defaults = AuditConfig()
    parser = argparse.ArgumentParser(description="Compare the baseline with all mitigations.")
    parser.add_argument("--data", type=Path, help="CSV to audit (default: data/raw/, then synthetic)")
    parser.add_argument("--synthetic", action="store_true", help="ignore data/raw/ and use synthetic data")
    parser.add_argument("--rows", type=int, default=5000, help="synthetic rows")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--model", choices=["logreg", "hgb"], default=defaults.model)
    parser.add_argument("--fn-cost", type=float, default=defaults.fn_cost, help="cost of missing a good candidate")
    parser.add_argument("--fp-cost", type=float, default=defaults.fp_cost, help="cost of a wasted interview")
    parser.add_argument("--fairness-weight", type=float, default=defaults.fairness_weight)
    parser.add_argument("--min-impact-ratio", type=float, default=defaults.min_impact_ratio,
                        help="the winner must reach this for gender and age (0 = no gate)")
    parser.add_argument("--fairness-lambda", type=float, default=defaults.fairness_lambda)
    parser.add_argument("--threshold-target", choices=["equalized_odds", "fnr_parity"], default=defaults.threshold_target)
    parser.add_argument("--smote-backend", choices=["native", "imblearn"], default=defaults.smote_backend)
    parser.add_argument("--repeats", type=int, default=20, help="resamples used to choose the winner (at least 2)")
    parser.add_argument("--output", type=Path, default=ARTIFACTS_DIR)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    setup_logging(args.verbose)
    if min(args.fn_cost, args.fp_cost) <= 0:
        parser.error("costs must be positive")
    if args.repeats < 2:
        parser.error("--repeats must be at least 2")
    cfg = AuditConfig(seed=args.seed, model=args.model, fn_cost=args.fn_cost, fp_cost=args.fp_cost,
                      fairness_weight=args.fairness_weight,
                      min_impact_ratio=args.min_impact_ratio, fairness_lambda=args.fairness_lambda,
                      threshold_target=args.threshold_target, smote_backend=args.smote_backend)
    try:
        data = load_dataset(args.data, args.rows, args.seed, args.synthetic)
        run_benchmark(data, cfg, args.output, args.repeats)
    except ValueError as error:
        raise SystemExit(f"Cannot run the audit: {error}") from error
    print((args.output / "slide_table.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
