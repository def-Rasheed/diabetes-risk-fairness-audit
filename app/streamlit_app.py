"""Streamlit interface. Run from the project folder: ``streamlit run app/streamlit_app.py``"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src import plotting as pl  # noqa: E402
from src.config import ARTIFACTS_DIR, DISCLAIMER, AuditConfig  # noqa: E402
from src.service import BundleError, audit_batch, evaluate_candidate, group_what_if, load_bundle  # noqa: E402

FIGURES = ARTIFACTS_DIR / "figures"
MAIN_FIELDS = ["years_experience", "skills_match_score", "education_level", "prior_promotions", "interview_prep_score"]
METRIC_NAMES = {
    "label": "Method", "tier": "Tier", "accuracy": "Accuracy", "precision": "Precision", "recall": "Recall", "f1": "F1",
    "roc_auc": "ROC AUC", "expected_cost": "Cost", "gender_disparate_impact_ratio": "Impact ratio, gender",
    "age_group_disparate_impact_ratio": "Impact ratio, age", "equalized_odds_tpr_diff": "TPR gap",
    "equalized_odds_fpr_diff": "FPR gap", "passes_four_fifths": "Passes 4/5 rule",
}
CHARTS = {
    "Results": ["07_tradeoff", "08_fairness_metrics", "09_utility_metrics", "10_metric_heatmap", "11_group_change",
                "16_stability", "17_true_merit"],
    "How the methods work": ["12_threshold_shifts", "13_feature_importance", "14_lambda_sweep", "15_proxy_ablation"],
    "Data": ["01_class_balance", "02_group_representation", "03_selection_rates", "04_intersectional_selection",
             "05_missingness", "06_proxy_audit"],
}


def pretty(name: str) -> str:
    return name.replace("_", " ").capitalize()


@st.cache_resource
def get_bundle(modified: float) -> dict:
    """Cached until the bundle file changes."""
    return load_bundle()


def field(name: str, spec: dict):
    """The input control that suits one feature."""
    if spec["type"] == "categorical":
        options = [o for o in spec["options"] if o != "Missing"] or spec["options"]
        default = options.index(spec["default"]) if spec["default"] in options else 0
        return st.selectbox(pretty(name), options, index=default, key=f"in_{name}")
    if spec["integer"]:
        return st.number_input(pretty(name), int(spec["min"]), int(spec["max"]), int(spec["default"]), step=1,
                               key=f"in_{name}")
    return st.number_input(pretty(name), float(spec["min"]), float(spec["max"]), float(spec["default"]), step=0.5,
                           key=f"in_{name}")


def contribution_chart(parts: pd.Series):
    """Bars right of zero helped the candidate, bars left of zero did not."""
    parts = parts.iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.6 + 0.38 * len(parts)))
    ax.barh([pretty(n) for n in parts.index], parts, height=0.55, color=[pl.BLUE if v >= 0 else pl.ORANGE for v in parts])
    ax.axvline(0, color=pl.MUTED, linewidth=1)
    ax.set_xlabel("Effect on the score (log-odds, against an average candidate)")
    ax.grid(axis="x")
    fig.tight_layout()
    return fig


def candidate_tab(bundle: dict, method: str) -> None:
    schema, label = bundle["schema"], bundle["metadata"]["labels"][method]
    main = [f for f in MAIN_FIELDS if f in schema]
    others = [f for f in schema if f not in main]
    with st.form("candidate_form"):
        values, columns = {}, st.columns(3)
        for i, name in enumerate(main):
            with columns[i % 3]:
                values[name] = field(name, schema[name])
        with columns[len(main) % 3]:
            values["gender"] = st.selectbox("Gender (audit only)", bundle["groups"]["gender"], key="in_gender")
        with columns[(len(main) + 1) % 3]:
            values["age_group"] = st.selectbox("Age group (audit only)", bundle["groups"]["age_group"], key="in_age_group")
        if others:
            with st.expander("More details (typical values are filled in)"):
                extra = st.columns(3)
                for i, name in enumerate(others):
                    with extra[i % 3]:
                        values[name] = field(name, schema[name])
        submitted = st.form_submit_button("Evaluate candidate", type="primary")
    if submitted:
        st.session_state["candidate"] = values
    values = st.session_state.get("candidate")
    if not values:
        st.caption("Fill in the form and press Evaluate candidate.")
        return

    result = evaluate_candidate(values, bundle, method)
    for column, title, outcome in zip(st.columns(2), ("Raw baseline", label), (result["baseline"], result["mitigated"])):
        with column:
            st.markdown(f"**{title}**")
            (st.success if outcome["decision"] else st.warning)(outcome["text"])
            left, right = st.columns(2)
            left.metric("Score", f"{outcome['probability']:.1%}")
            right.metric("Cutoff", f"{outcome['threshold']:.0%}")
    if result["baseline"]["decision"] != result["mitigated"]["decision"]:
        st.info("The two models disagree on this candidate.")
    st.caption("Scores from different methods are on different scales. Compare each score with its own cutoff only.")

    st.subheader("Why this decision")
    st.write(result["reason"])
    figure = contribution_chart(result["contributions"])
    st.pyplot(figure)
    plt.close(figure)

    st.subheader("Would another gender or age group change it?")
    table = group_what_if(values, bundle, method)
    if table["decision"].nunique() == 1:
        st.write("No. The decision is the same for every group when everything else stays the same.")
    else:
        st.write("Yes. This method uses a different cutoff for each group, so the group label alone changes the decision.")
    st.dataframe(table.style.format({"probability": "{:.1%}", "cutoff": "{:.0%}"}), hide_index=True)
    st.caption("This changes only the group label. Bias through related features, such as career gaps, is not tested here.")


def dashboard_tab(bundle: dict) -> None:
    meta = bundle["metadata"]
    metrics = pd.read_csv(ARTIFACTS_DIR / "metrics_comparison.csv")
    st.subheader(f"Winner: {meta['labels'][meta['winner']]}")
    st.write(meta["justification"])
    cfg = meta["config"]
    st.caption(f"Test set of {meta['rows']['test']:,} candidates. Cost = {cfg['fn_cost']:g} per missed candidate and "
               f"{cfg['fp_cost']:g} per wasted interview, averaged over all candidates. Data: {meta['source']}.")
    table = metrics[list(METRIC_NAMES)].rename(columns=METRIC_NAMES)
    numbers = {c: "{:.3f}" for c in table.select_dtypes("number").columns}
    st.dataframe(table.style.format(numbers), hide_index=True)
    st.download_button("Download full metrics (CSV)", metrics.to_csv(index=False), "metrics_comparison.csv", "text/csv")

    framings = ARTIFACTS_DIR / "cost_framings.csv"
    if framings.exists():
        st.subheader("Which error is worse?")
        costs = pd.read_csv(framings)
        pairs = list(costs[["fn_cost", "fp_cost"]].drop_duplicates().itertuples(index=False, name=None))
        choice = st.radio("Cost of a missed candidate : cost of a wasted interview", pairs, horizontal=True,
                          format_func=lambda p: f"{p[0]:g} : {p[1]:g}")
        chosen = costs[(costs["fn_cost"] == choice[0]) & (costs["fp_cost"] == choice[1])]
        chosen = chosen.drop(columns=["method", "fn_cost", "fp_cost"]).rename(columns={
            **METRIC_NAMES, "threshold": "Cutoff", "selection_rate": "Shortlist rate"})
        st.dataframe(chosen.style.format({c: "{:.3f}" for c in chosen.select_dtypes("number").columns}), hide_index=True)

    for section, names in CHARTS.items():
        with st.expander(section, expanded=section == "Results"):
            for name in names:
                if (FIGURES / f"{name}.png").exists():
                    st.image(str(FIGURES / f"{name}.png"))


def batch_tab(bundle: dict, method: str) -> None:
    st.write("Upload a CSV with one candidate per row. It needs a gender column and an age or age group column. "
             "Add a `shortlisted` column to also get accuracy.")
    schema = bundle["schema"]
    example = pd.DataFrame([{**{n: s["default"] for n, s in schema.items()}, "gender": g, "age_group": a}
                            for g in bundle["groups"]["gender"] for a in bundle["groups"]["age_group"]])
    st.download_button("Download a template", example.to_csv(index=False), "candidates_template.csv", "text/csv")
    upload = st.file_uploader("Candidate CSV", type="csv")
    if upload is None:
        return
    try:
        result = audit_batch(pd.read_csv(upload), bundle, method)
    except (ValueError, UnicodeDecodeError) as error:  # pandas parser errors are ValueErrors
        st.error(f"This file could not be audited: {error}")
        return
    for note in result["notes"]:
        st.warning(note)
    st.write(f"{len(result['report']):,} candidates audited. {result['changed']:,} decisions differ from the baseline.")
    if result["fairness"]["impact_ratio"].isna().any():
        st.caption("An empty impact ratio means that too few people were in a group, or nobody was shortlisted.")
    st.dataframe(result["fairness"], hide_index=True)
    st.dataframe(result["groups"], hide_index=True)
    if result["utility"] is not None:
        st.dataframe(result["utility"][["accuracy", "precision", "recall", "f1", "roc_auc"]])
    st.dataframe(result["report"].head(200), hide_index=True)
    st.download_button("Download the audited report (CSV)", result["report"].to_csv(index=False),
                       "audited_shortlist.csv", "text/csv", type="primary")


def main() -> None:
    st.set_page_config(page_title="Shortlisting audit", layout="wide")
    st.title("Resume shortlisting audit")
    st.warning(DISCLAIMER)
    path = ARTIFACTS_DIR / "model_bundle.joblib"
    try:
        bundle = get_bundle(path.stat().st_mtime if path.exists() else 0.0)
    except BundleError as error:
        st.error(str(error))
        if st.button("Run the benchmark now (about a minute)", type="primary"):
            from src.data.load_data import load_dataset
            from src.experiments.run_benchmark import run_benchmark

            with st.spinner("Training and comparing all methods"):
                run_benchmark(load_dataset(), AuditConfig())
            st.cache_resource.clear()
            st.rerun()
        st.stop()
        return

    meta = bundle["metadata"]
    names = [n for n in meta["labels"] if n != "baseline"]
    method = st.sidebar.selectbox("Method compared with the baseline", names, index=max(0, names.index(meta["winner"])
                                  if meta["winner"] in names else 0), format_func=meta["labels"].get)
    st.sidebar.caption(f"Winner: {meta['labels'][meta['winner']]}")
    if bundle["models"][method].uses_group_thresholds:
        st.sidebar.warning("This method sets different cutoffs by gender and age. That can be unlawful in real hiring.")
    candidate, dashboard, batch = st.tabs(["Evaluate a candidate", "Audit dashboard", "Batch CSV audit"])
    with candidate:
        candidate_tab(bundle, method)
    with dashboard:
        dashboard_tab(bundle)
    with batch:
        batch_tab(bundle, method)


main()
