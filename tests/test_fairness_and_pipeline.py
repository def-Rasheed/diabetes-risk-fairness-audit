"""Tests for the metrics, each mitigation, winner selection, and the full pipeline."""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import PROTECTED, ROOT, TARGET, TRUE_MERIT, AuditConfig
from src.data.generate_dataset import generate_dataset
from src.data.load_data import Dataset, age_to_group, clean_categories, infer_features, load_dataset, standardize
from src.metrics.fairness import expected_cost, fairness_metrics, group_metrics, intersection, utility_metrics
from src.mitigations.in_cost_sensitive import FairLogisticRegression, cost_sensitive_weights, train_fair_regularized
from src.mitigations.post_thresholds import optimize_group_thresholds, threshold_audit_log, tune_single_threshold
from src.mitigations.pre_reweighing import reweighing_weights
from src.mitigations.pre_smote import distribution_check, smote_resample
from src.models.baseline import split_data, train_baseline
from src.models.explain import build_reference, explain_rows
from src.models.select_winner import select_winner
from src.service import BundleError, audit_batch, evaluate_candidate, group_what_if, load_bundle

CFG = AuditConfig()


def make_dataset(rows: int = 3000) -> Dataset:
    frame = generate_dataset(rows)
    numeric, categorical = infer_features(frame)
    return Dataset(clean_categories(frame, categorical), numeric, categorical, "test", True)


@pytest.fixture(scope="module")
def data() -> Dataset:
    return make_dataset()


@pytest.fixture(scope="module")
def parts(data: Dataset):
    splits = split_data(data.frame, CFG)
    return tuple(data.frame.iloc[i] for i in (splits.train, splits.val, splits.test))


@pytest.fixture(scope="module")
def artifacts(tmp_path_factory) -> Path:
    from src.experiments.run_benchmark import run_benchmark

    out = tmp_path_factory.mktemp("artifacts")
    run_benchmark(make_dataset(), CFG, out, repeats=2)
    return out


# ---------- data ----------

def test_generator_is_deterministic_imbalanced_and_biased():
    frame = generate_dataset(5000)
    pd.testing.assert_frame_equal(frame, generate_dataset(5000))
    assert 0.18 <= frame[TARGET].mean() <= 0.22
    assert frame["gender"].value_counts(normalize=True)["Female"] < 0.4
    qualified = frame[frame[TRUE_MERIT] == 1].groupby("gender")[TARGET].mean()
    assert qualified["Female"] < qualified["Male"] - 0.1  # biased even among the truly qualified


def test_forbidden_columns_are_never_features(data):
    assert not {*PROTECTED, TARGET, TRUE_MERIT, "age", "candidate_id"} & set(data.features)
    raw = pd.DataFrame({"skill": [1.0, 2, 3], "interview_score": [1, 2, 3], "constant": [1, 1, 1]})
    assert infer_features(raw) == (["skill"], [])


def test_age_groups_at_the_boundaries():
    assert age_to_group(pd.Series([29, 30, 44, 45, None])).tolist() == ["<30", "30-44", "30-44", "45+", "Unknown"]


def test_real_csv_with_other_names_and_mapping(tmp_path):
    pd.DataFrame({"Sex": [0, 1, 1, 0], "Age": [25, 50, 33, 41], "ExperienceYears": [1, 20, 5, 9],
                  "Decision": ["Selected", "Rejected", "Rejected", "Selected"]}).to_csv(tmp_path / "hr.csv", index=False)
    (tmp_path / "column_mapping.json").write_text(json.dumps({"values": {"gender": {"0": "Male", "1": "Female"}}}))
    loaded = load_dataset(tmp_path / "hr.csv")
    assert not loaded.is_synthetic and loaded.features == ["years_experience"]
    assert loaded.frame["gender"].tolist() == ["Male", "Female", "Female", "Male"]
    assert loaded.frame[TARGET].tolist() == [1, 0, 0, 1]


def test_missing_or_unreadable_target_is_reported():
    with pytest.raises(ValueError, match="Missing required"):
        standardize(pd.DataFrame({"gender": ["M"], "age": [30]}))
    with pytest.raises(ValueError, match="unrecognized"):
        standardize(pd.DataFrame({"gender": ["M", "F"], "age": [30, 31], "shortlisted": ["maybe", "yes"]}))


def test_splits_do_not_overlap_and_keep_the_base_rate(data):
    splits = split_data(data.frame, CFG)
    everything = np.concatenate([splits.train, splits.val, splits.test])
    assert len(everything) == len(set(everything)) == len(data.frame)
    for rows in (splits.train, splits.val, splits.test):
        assert abs(data.frame[TARGET].iloc[rows].mean() - data.frame[TARGET].mean()) < 0.01


def test_preprocessing_is_fitted_on_training_rows_only(data, parts):
    model = train_baseline(parts[0], data, CFG)
    medians = model.pipeline.named_steps["prepare"].named_transformers_["num"].named_steps["impute"].statistics_
    np.testing.assert_allclose(medians, parts[0][data.numeric].median().to_numpy())


# ---------- metrics ----------

def test_metrics_match_a_hand_worked_example():
    # Group a: selects 2 of 4 (1 of 2 positives). Group b: selects 1 of 4 (1 of 2 positives).
    y = np.array([1, 1, 0, 0, 1, 1, 0, 0])
    p = np.array([1, 0, 1, 0, 1, 0, 0, 0])
    g = np.array(list("aaaabbbb"))
    result = fairness_metrics(y, p, g, min_group_size=1)
    assert result["demographic_parity_difference"] == pytest.approx(0.25)
    assert result["disparate_impact_ratio"] == pytest.approx(0.5)
    assert result["passes_four_fifths"] is False
    assert result["equalized_odds_tpr_diff"] == pytest.approx(0.0)
    assert result["equalized_odds_fpr_diff"] == pytest.approx(0.5)
    assert result["fnr_parity_gap"] == pytest.approx(result["equalized_odds_tpr_diff"])
    utility = utility_metrics(y, p)
    assert utility["accuracy"] == pytest.approx(5 / 8)
    assert utility["precision"] == pytest.approx(2 / 3)
    assert utility["recall"] == pytest.approx(0.5)
    assert expected_cost(y, p, fn_cost=5, fp_cost=1) == pytest.approx((5 * 2 + 1) / 8)


def test_edge_cases_never_pass_by_accident():
    y, g = np.array([1, 0, 1, 0]), np.array(list("aabb"))
    nobody = fairness_metrics(y, np.zeros(4), g, min_group_size=1)
    assert np.isnan(nobody["disparate_impact_ratio"]) and nobody["passes_four_fifths"] is False
    assert fairness_metrics(y, y, g)["passes_four_fifths"] is False  # every group is too small
    assert np.isnan(group_metrics(np.array([0, 0]), np.array([1, 0]), None, np.array(["a", "a"])).at["a", "tpr"])


# ---------- mitigations ----------

def test_reweighing_makes_group_and_label_independent(parts):
    groups, labels = intersection(parts[0]), parts[0][TARGET]
    weights = pd.Series(reweighing_weights(groups, labels), index=parts[0].index)
    assert weights.mean() == pytest.approx(1.0)
    rates = (weights * labels).groupby(groups).sum() / weights.groupby(groups).sum()
    np.testing.assert_allclose(rates, labels.mean())


def test_smote_balances_classes_and_only_adds_shortlisted_rows(data, parts):
    train = parts[0]
    after = smote_resample(train, data, CFG, "class")
    assert after[TARGET].mean() == pytest.approx(0.5)
    new = after.iloc[len(train):]
    assert (new[TARGET] == 1).all() and not after[data.features].isna().any().any()
    positives = train[train[TARGET] == 1]
    assert new["skills_match_score"].between(positives["skills_match_score"].min(),
                                             positives["skills_match_score"].max()).all()
    assert set(new["education_level"]) <= set(train["education_level"])
    pd.testing.assert_frame_equal(after, smote_resample(train, data, CFG, "class"))


def test_group_smote_balances_every_cell(data, parts):
    table = distribution_check(parts[0], smote_resample(parts[0], data, CFG, "group"))
    np.testing.assert_allclose(table["after_rate"], 0.5)


def test_imblearn_backend(data, parts):
    pytest.importorskip("imblearn")
    after = smote_resample(parts[0], data, replace(CFG, smote_backend="imblearn"), "class")
    assert after[TARGET].mean() == pytest.approx(0.5)


def test_cost_weights_charge_more_for_missed_and_rare_groups():
    groups = pd.Series(["a"] * 8 + ["b"] * 2)
    labels = pd.Series([1, 1, 1, 1, 0, 0, 0, 0, 1, 0])
    weights = cost_sensitive_weights(groups, labels, fn_cost=5, fp_cost=1)
    assert weights.mean() == pytest.approx(1.0)
    assert weights[8] > weights[0] > weights[4]


def test_fair_regression_gradient_and_effect(data, parts):
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(400, 3)), rng.integers(0, 2, 400)
    groups = pd.DataFrame({"g": np.where(x[:, 0] > 0, "a", "b")})
    y = np.where(x[:, 0] > 0, 1, y)  # label tied to the group
    gaps = []
    for strength in (0.0, 50.0):
        p = FairLogisticRegression(strength).fit(x, y, groups).predict_proba(x)[:, 1]
        gaps.append(abs(p[x[:, 0] > 0].mean() - p[x[:, 0] <= 0].mean()))
    assert gaps[1] < 0.4 * gaps[0]
    model = train_fair_regularized(parts[0], data, CFG)
    assert np.isfinite(model.scores(parts[2])).all()


def test_fair_regression_without_penalty_matches_sklearn():
    from sklearn.linear_model import LogisticRegression

    rng = np.random.default_rng(1)
    x = rng.normal(size=(500, 4))
    y = (x @ [1, -1, 0.5, 0] + rng.normal(size=500) > 0).astype(int)
    ours = FairLogisticRegression(0.0, l2=1.0).fit(x, y, pd.DataFrame({"g": ["a"] * 500}))
    np.testing.assert_allclose(ours.coef_, LogisticRegression(C=1.0, max_iter=2000).fit(x, y).coef_, atol=0.01)


def test_single_threshold_has_the_lowest_cost():
    y, scores = np.array([0, 0, 1, 1]), np.array([0.1, 0.4, 0.35, 0.8])
    best = tune_single_threshold(y, scores, 5, 1)
    assert expected_cost(y, scores >= best, 5, 1) == min(expected_cost(y, scores >= t, 5, 1) for t in np.arange(0, 1, 0.01))


def test_parity_thresholds_shrink_the_gap_and_are_logged(data, parts):
    train, val, _ = parts
    single = train_baseline(train, data, CFG)
    single.threshold = tune_single_threshold(val[TARGET].to_numpy(), single.scores(val), CFG.fn_cost, CFG.fp_cost)
    tuned = optimize_group_thresholds(single, val, CFG, "demographic_parity")
    gaps = [np.mean([fairness_metrics(val[TARGET], m.decide(val), val[a])["demographic_parity_difference"]
                     for a in PROTECTED]) for m in (single, tuned)]
    assert gaps[1] < gaps[0]
    log = threshold_audit_log(single, tuned, val)
    assert len(log) == intersection(val).nunique()
    assert all(abs(e["threshold_after"] - e["threshold_before"] - e["shift"]) < 0.011 for e in log)
    stranger = val.head(1).assign(gender="Other", age_group="Unknown")
    assert tuned.thresholds(stranger)[0] == pytest.approx(tuned.threshold)


# ---------- winner and explanations ----------

def _metrics(**methods) -> pd.DataFrame:
    rows = {}
    for name, (f1, impact) in methods.items():
        rows[name] = {"f1": f1, "roc_auc": 0.8, "expected_cost": 0.4, "trivial_cost": 0.8}
        for a in PROTECTED:
            rows[name] |= {f"{a}_disparate_impact_ratio": impact, f"{a}_equalized_odds_tpr_diff": 0.1,
                           f"{a}_equalized_odds_fpr_diff": 0.1}
    return pd.DataFrame(rows).T


def test_winner_gate_weight_and_fallback():
    names = {"baseline": "Baseline", "smote": "SMOTE", "thresholds_dp": "Cutoffs"}
    table = _metrics(baseline=(0.9, 0.5), smote=(0.5, 0.85), thresholds_dp=(0.6, 0.95))
    assert select_winner(table, names, 0.0).winner == "thresholds_dp"  # the gate blocks the baseline
    assert select_winner(table, names, 0.0, min_impact_ratio=0).winner == "baseline"
    gated = select_winner(table, names)
    assert gated.group_blind_alternative == "smote" and "unlawful" in gated.justification
    nobody = select_winner(_metrics(baseline=(0.9, 0.5), smote=(0.5, 0.6)), names, 0.0)
    assert nobody.winner == "baseline" and "none reached" in nobody.justification


@pytest.mark.parametrize("kind", ["logreg", "hgb"])
def test_explanations_cover_all_features(data, parts, kind):
    model = train_baseline(parts[0], data, replace(CFG, model=kind))
    reference = build_reference(model, parts[0], data.numeric)
    rows = explain_rows(model, parts[2].head(20), reference)
    assert list(rows.columns) == data.features and np.isfinite(rows.to_numpy()).all()
    if kind == "logreg":  # linear contributions add up to the score exactly
        classifier = model.pipeline.named_steps["classifier"]
        base = float(reference["mean_vector"] @ classifier.coef_[0] + classifier.intercept_[0])
        p = model.scores(parts[2].head(20))
        np.testing.assert_allclose(rows.sum(axis=1) + base, np.log(p / (1 - p)), atol=1e-8)


# ---------- full pipeline and service ----------

def test_benchmark_exports_everything(artifacts):
    metrics = pd.read_csv(artifacts / "metrics_comparison.csv", index_col="method")
    assert {"baseline", "smote", "reweighing", "cost_sensitive", "fair_regularized", "thresholds_eo"} <= set(metrics.index)
    assert metrics["winner"].sum() == 1
    saved = json.loads((artifacts / "metrics_comparison.json").read_text())
    assert saved["winner"] == metrics.index[metrics["winner"]][0]
    charts = list((artifacts / "figures").glob("*.png"))
    assert len(charts) == 17 and all(c.stat().st_size > 5000 for c in charts)
    assert "## Winner" in (artifacts / "report_sections.md").read_text(encoding="utf-8")


def test_groups_too_small_to_audit_are_refused(tmp_path):
    from src.experiments.run_benchmark import run_benchmark

    with pytest.raises(ValueError, match="needs at least two groups"):
        run_benchmark(make_dataset(300), CFG, tmp_path, repeats=2)


def test_candidate_evaluation(artifacts):
    bundle = load_bundle(artifacts / "model_bundle.joblib")
    person = {n: s["default"] for n, s in bundle["schema"].items()} | {"gender": "Female", "age_group": "45+"}
    weak = evaluate_candidate({**person, "skills_match_score": 20}, bundle)
    strong = evaluate_candidate({**person, "skills_match_score": 98}, bundle)
    assert strong["mitigated"]["probability"] > weak["mitigated"]["probability"]
    assert strong["mitigated"]["decision"] == 1 and weak["mitigated"]["decision"] == 0
    assert strong["contributions"].index[0] == "skills_match_score"
    blind = group_what_if(person, bundle, "reweighing")
    assert len(blind) == 6 and blind["probability"].nunique() == 1 and blind["decision"].nunique() == 1


def test_batch_audit(artifacts):
    bundle = load_bundle(artifacts / "model_bundle.joblib")
    raw = generate_dataset(400, seed=7)
    result = audit_batch(raw, bundle)
    assert len(result["report"]) == 400 and result["utility"] is not None and not result["notes"]
    assert result["changed"] == (result["report"]["decision_changed"] == "yes").sum()
    thin = raw[["gender", "age", "skills_match_score"]].astype({"skills_match_score": object})
    thin.loc[0, "skills_match_score"] = "n/a?"
    partial = audit_batch(thin, bundle)
    assert partial["utility"] is None and any("not numbers" in n for n in partial["notes"])
    with pytest.raises(ValueError, match="Missing required"):
        audit_batch(raw.drop(columns="gender"), bundle)


def test_missing_bundle_is_explained(tmp_path):
    with pytest.raises(BundleError, match="Run the benchmark"):
        load_bundle(tmp_path / "none.joblib")


def test_streamlit_app_starts():
    testing = pytest.importorskip("streamlit.testing.v1")
    app = testing.AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=60).run()
    assert not app.exception
    if not app.error:  # models exist: submit the form too
        next(b for b in app.button if b.label == "Evaluate candidate").click().run()
        assert not app.exception and len(app.metric) == 4
