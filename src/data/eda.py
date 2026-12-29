"""Stage A: class imbalance, missingness, representation, selection rates, proxies.

CLI: ``python -m src.data.eda [--data file.csv]``
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

from src import plotting as pl
from src.config import (AGE_LABELS, ARTIFACTS_DIR, FOUR_FIFTHS, MIN_GROUP_SIZE, PROTECTED, SEED, TARGET,
                        setup_logging)
from src.data.load_data import Dataset, load_dataset

logger = logging.getLogger(__name__)


def group_summary(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Count, share, selection rate and impact ratio of each group (or intersection)."""
    table = frame.groupby(columns, observed=True)[TARGET].agg(n="size", shortlisted="sum", selection_rate="mean")
    table = table.reset_index()
    table["share"] = table["n"] / len(frame)
    reference = table.loc[table["n"] >= MIN_GROUP_SIZE, "selection_rate"].max()
    table["ratio_to_best"] = table["selection_rate"] / reference
    table["below_four_fifths"] = table["ratio_to_best"] < FOUR_FIFTHS
    return table


def missingness(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Share of missing values per column, overall and per age group."""
    absent = frame[columns].isna() | (frame[columns].astype(object) == "Missing")
    table = absent.groupby(frame["age_group"]).mean().T
    table.insert(0, "overall", absent.mean())
    return table.rename_axis("column").reset_index()


def proxy_audit(data: Dataset, seed: int = SEED) -> pd.DataFrame:
    """How well each feature alone predicts a protected attribute (AUC, 0.5 = not at all)."""
    folds = StratifiedKFold(5, shuffle=True, random_state=seed)
    rows = []
    for attribute in PROTECTED:
        counts = data.frame[attribute].value_counts()
        frame = data.frame[data.frame[attribute].isin(counts[counts >= MIN_GROUP_SIZE].index)]
        if frame[attribute].nunique() < 2:
            continue
        scoring = "roc_auc" if frame[attribute].nunique() == 2 else "roc_auc_ovr"
        for name, columns in [("ALL FEATURES", data.features), *[(c, [c]) for c in data.features]]:
            prepare = make_column_transformer(
                (SimpleImputer(strategy="median"), [c for c in columns if c in data.numeric]),
                (OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                 [c for c in columns if c in data.categorical]))
            tree = DecisionTreeClassifier(max_depth=4, min_samples_leaf=25, random_state=seed)
            auc = cross_val_score(make_pipeline(prepare, tree), frame[columns], frame[attribute],
                                  cv=folds, scoring=scoring).mean()
            rows.append({"attribute": attribute, "feature": name, "auc": auc})
    return pd.DataFrame(rows)


def _plot_class_balance(data: Dataset, out: Path) -> None:
    counts = data.frame[TARGET].value_counts().reindex([0, 1])
    fig, ax = plt.subplots(figsize=(8, 3))
    bars = ax.barh(["Rejected (0)", "Shortlisted (1)"], counts / len(data.frame), color=[pl.GRAY, pl.BLUE], height=0.5)
    ax.set_xlim(0, 1)
    pl.label_bars(ax, bars, "{:.1%}")
    ax.xaxis.set_visible(False)
    ax.spines["bottom"].set_visible(False)
    pl.title(fig, f"Only {counts[1] / len(data.frame):.0%} of candidates were shortlisted",
             f"Share of {len(data.frame):,} candidates by historical decision")
    pl.save(fig, out / "01_class_balance.png", data.source)


def _bars_by_attribute(data: Dataset, tables: dict[str, pd.DataFrame], column: str, path: Path,
                       heading: str, subtitle: str, limit: float, highlight: bool = False) -> None:
    fig, axes = plt.subplots(1, len(tables), figsize=(10, 3.6), sharex=True)
    for ax, (attribute, table) in zip(np.atleast_1d(axes), tables.items()):
        table = table.iloc[::-1]
        colors = [pl.ORANGE if flag and highlight else pl.BLUE for flag in table["below_four_fifths"]]
        bars = ax.barh(table[attribute], table[column], color=colors, height=0.5)
        ax.set_xlim(0, limit)
        pl.label_bars(ax, bars, "{:.1%}")
        ax.set_title(attribute.replace("_", " ").capitalize(), loc="left", fontsize=11, color=pl.MUTED)
        ax.xaxis.set_visible(False)
        ax.spines["bottom"].set_visible(False)
    pl.title(fig, heading, subtitle)
    pl.save(fig, path, data.source)


def _plot_intersections(data: Dataset, table: pd.DataFrame, out: Path) -> None:
    rate = table.pivot(index="gender", columns="age_group", values="selection_rate")
    size = table.pivot(index="gender", columns="age_group", values="n")
    fig, ax = plt.subplots(figsize=(8, 1.9 + 0.95 * len(rate)))
    top = float(np.nanmax(rate.to_numpy()))
    ax.imshow(rate, cmap=pl.SEQUENTIAL, vmin=0, vmax=top, aspect="auto")
    for i, j in np.ndindex(rate.shape):
        value = rate.iat[i, j]
        if np.isfinite(value):
            ax.text(j, i, f"{value:.1%}\nn = {size.iat[i, j]:,.0f}", ha="center", va="center",
                    color="white" if value > 0.5 * top else pl.INK)
    ax.set_xticks(range(rate.shape[1]), rate.columns)
    ax.set_yticks(range(rate.shape[0]), rate.index)
    ax.set_xticks(np.arange(rate.shape[1] - 1) + 0.5, minor=True)
    ax.set_yticks(np.arange(rate.shape[0] - 1) + 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=3)
    ax.tick_params(which="minor", length=0)
    ax.spines[:].set_visible(False)
    worst = table.loc[table["selection_rate"].idxmin()]
    pl.title(fig, f"{worst['gender']} candidates aged {worst['age_group']} have the lowest shortlist rate",
             "Historical shortlist rate by gender and age group together")
    pl.save(fig, out / "04_intersectional_selection.png", data.source)


def _plot_missingness(data: Dataset, table: pd.DataFrame, out: Path) -> None:
    table = table[table["overall"] > 0].sort_values("overall")
    fig, ax = plt.subplots(figsize=(8, 2 + 0.45 * max(len(table), 1)))
    if table.empty:
        ax.text(0.5, 0.5, "No missing values", ha="center")
        ax.axis("off")
    else:
        bars = ax.barh(table["column"], table["overall"], color=pl.BLUE, height=0.5)
        ax.set_xlim(0, table["overall"].max() * 1.2)
        pl.label_bars(ax, bars, "{:.1%}")
        ax.xaxis.set_visible(False)
        ax.spines["bottom"].set_visible(False)
    pl.title(fig, "Missing values by feature", "Imputed inside the pipeline using training data only")
    pl.save(fig, out / "05_missingness.png", data.source)


def _plot_proxies(data: Dataset, table: pd.DataFrame, out: Path) -> None:
    attributes = list(table["attribute"].unique())
    fig, axes = plt.subplots(1, len(attributes), figsize=(11, 1.8 + 0.34 * (len(data.features) + 1)))
    for ax, attribute in zip(np.atleast_1d(axes), attributes):
        part = table[table["attribute"] == attribute].sort_values("auc")
        colors = [pl.GRAY if name == "ALL FEATURES" else pl.BLUE for name in part["feature"]]
        ax.barh(part["feature"], part["auc"] - 0.5, left=0.5, color=colors, height=0.55)
        for y, auc in enumerate(part["auc"]):
            ax.text(max(auc, 0.5) + 0.008, y, f"{auc:.2f}", va="center", fontsize=10)
        ax.set_xlim(0.45, 1.05)
        ax.set_title(f"Predicting {attribute}", loc="left", fontsize=11, color=pl.MUTED)
        ax.set_xticks([0.5, 0.75, 1.0])
        ax.grid(axis="x")
    pl.title(fig, "How much the other columns reveal about gender and age",
             "Cross-validated AUC of a small tree using one column (gray: all columns). 0.5 = reveals nothing")
    pl.save(fig, out / "06_proxy_audit.png", data.source)


def run_eda(data: Dataset, out_dir: Path = ARTIFACTS_DIR) -> dict[str, pd.DataFrame]:
    """Compute every Stage A table and save the tables and charts."""
    figures = out_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    present = set(data.frame["age_group"])
    age_order = [g for g in AGE_LABELS if g in present] + sorted(present - set(AGE_LABELS))
    frame = data.frame.assign(age_group=pd.Categorical(data.frame["age_group"], age_order, ordered=True))
    marginal = {a: group_summary(frame, [a]) for a in PROTECTED}
    crossed = group_summary(frame, list(PROTECTED))
    gaps, proxies = missingness(data.frame, data.features), proxy_audit(data)

    _plot_class_balance(data, figures)
    _bars_by_attribute(data, marginal, "share", figures / "02_group_representation.png",
                       "Who is in the applicant pool", "Share of all candidates",
                       max(t["share"].max() for t in marginal.values()) * 1.2)
    _bars_by_attribute(data, marginal, "selection_rate", figures / "03_selection_rates.png",
                       "Historical shortlist rates differ by group",
                       "Orange: below four-fifths of the best group's rate",
                       max(t["selection_rate"].max() for t in marginal.values()) * 1.2, highlight=True)
    _plot_intersections(data, crossed, figures)
    _plot_missingness(data, gaps, figures)
    _plot_proxies(data, proxies, figures)

    combined = pd.concat([t.rename(columns={a: "group"}).assign(attribute=a) for a, t in marginal.items()])
    combined.to_csv(out_dir / "eda_groups.csv", index=False)
    crossed.to_csv(out_dir / "eda_intersections.csv", index=False)
    gaps.to_csv(out_dir / "eda_missingness.csv", index=False)
    proxies.to_csv(out_dir / "eda_proxies.csv", index=False)
    logger.info("EDA done: 6 charts in %s", figures)
    return {"groups": combined, "intersections": crossed, "missingness": gaps, "proxies": proxies}


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage A: EDA and imbalance analysis.")
    parser.add_argument("--data", type=Path, help="CSV to audit (default: data/raw/, then synthetic)")
    parser.add_argument("--synthetic", action="store_true", help="ignore data/raw/ and use synthetic data")
    parser.add_argument("--output", type=Path, default=ARTIFACTS_DIR)
    args = parser.parse_args()
    setup_logging()
    for name, table in run_eda(load_dataset(args.data, force_synthetic=args.synthetic), args.output).items():
        print(f"\n== {name} ==\n{table.round(3).to_string(index=False)}")


if __name__ == "__main__":
    main()
