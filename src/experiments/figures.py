"""Result charts for slides 7-10 and the report."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import plotting as pl
from src.config import FOUR_FIFTHS

TIER_COLORS = {"Baseline": pl.GRAY, "Pre-processing": pl.BLUE, "In-processing": pl.ORANGE,
               "Post-processing": pl.AQUA}


def tradeoff(metrics: pd.DataFrame, winner: str, path: Path, source: str) -> None:
    """Numbered scatter: cost against the worse impact ratio."""
    fig, (ax, key) = plt.subplots(1, 2, figsize=(11, 5.4), width_ratios=[2.3, 1])
    ax.axhline(FOUR_FIFTHS, color=pl.MUTED, linewidth=1.5, linestyle=(0, (6, 4)))
    ax.text(0.995, FOUR_FIFTHS, "four-fifths rule: 0.80 ", transform=ax.get_yaxis_transform(), ha="right",
            va="bottom", fontsize=9.5, color=pl.MUTED)
    key.axis("off")
    # Nudge dots that would cover each other's number; positions stay readable to about 0.01.
    placed: list[tuple[float, float]] = []
    x_all, y_all = metrics["expected_cost"], metrics["disparate_impact_ratio"]
    x_pad, y_pad = max(np.ptp(x_all), 0.05) * 0.08, 0.05
    ax.set_xlim(x_all.min() - x_pad, x_all.max() + x_pad)
    ax.set_ylim(max(0, min(y_all.min(), FOUR_FIFTHS) - y_pad), min(1.05, max(y_all.max(), FOUR_FIFTHS) + y_pad))
    step_x, step_y = 0.042 * np.ptp(ax.get_xlim()), 0.062 * np.ptp(ax.get_ylim())
    for number, (name, row) in enumerate(metrics.iterrows(), start=1):
        x, y = row["expected_cost"], row["disparate_impact_ratio"]
        spots = [(x + i * step_x, y + j * step_y) for i, j in
                 sorted(((i, j) for i in range(-4, 5) for j in range(-4, 5)), key=lambda p: p[0] ** 2 + p[1] ** 2)]
        spot = next((s for s in spots if all(abs(s[0] - a) >= step_x * 0.95 or abs(s[1] - b) >= step_y * 0.95
                                             for a, b in placed)), (x, y))
        placed.append(spot)
        if spot != (x, y):
            ax.plot([x, spot[0]], [y, spot[1]], color=pl.MUTED, linewidth=0.8, zorder=2)
            ax.scatter([x], [y], s=16, color=TIER_COLORS[row["tier"]], zorder=2)
        ax.scatter(*spot, s=330, color=TIER_COLORS[row["tier"]], edgecolor=pl.INK if name == winner else "white",
                   linewidth=2, zorder=3)
        ax.text(*spot, str(number), ha="center", va="center_baseline", fontsize=10, fontweight="bold", zorder=4,
                color="white" if row["tier"] == "Pre-processing" else pl.INK)
        height = 0.97 - (number - 1) * 0.105
        key.scatter(0.03, height, s=60, color=TIER_COLORS[row["tier"]], transform=key.transAxes, clip_on=False)
        key.text(0.09, height, f"{number}  {row['label']}" + ("  (winner)" if name == winner else ""),
                 transform=key.transAxes, va="center", fontsize=10.5,
                 fontweight="bold" if name == winner else "normal")
    ax.set_xlabel("Expected cost per candidate (lower is better)")
    ax.set_ylabel("Worse impact ratio, gender or age")
    ax.grid()
    pl.title(fig, "Cost against fairness on the test set",
             "Up and to the left is better. Gray: baselines, blue: pre-, orange: in-, green: post-processing")
    pl.save(fig, path, source)


def metric_bars(metrics: pd.DataFrame, columns: dict[str, str], winner: str, path: Path, source: str,
                heading: str, subtitle: str, rule: tuple[str, ...] = ()) -> None:
    """One panel per metric, one bar per method, the winner in blue."""
    table = metrics.iloc[::-1]
    fig, axes = plt.subplots(1, len(columns), figsize=(13, 5), sharey=True)
    for ax, (column, label) in zip(axes, columns.items()):
        values = table[column].astype(float)
        bars = ax.barh(table["label"], values, height=0.55,
                       color=[pl.BLUE if name == winner else pl.GRAY for name in table.index])
        ax.set_xlim(0, max(values.max(), FOUR_FIFTHS if column in rule else 0.01) * 1.22)
        if column in rule:
            ax.axvline(FOUR_FIFTHS, color=pl.MUTED, linewidth=1.5, linestyle=(0, (6, 4)))
        for bar in bars:
            ax.text(bar.get_width() + ax.get_xlim()[1] * 0.02, bar.get_y() + bar.get_height() / 2,
                    f"{bar.get_width():.2f}", va="center", fontsize=9.5,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8})
        ax.set_title(label, loc="left", fontsize=10.5, color=pl.MUTED)
        ax.xaxis.set_visible(False)
        ax.spines["bottom"].set_visible(False)
    pl.title(fig, heading, subtitle)
    pl.save(fig, path, source)


def heatmap(metrics: pd.DataFrame, columns: dict[str, tuple[str, bool]], path: Path, source: str) -> None:
    """All methods by all metrics, colored from worst (red) to best (blue) in each column."""
    values = metrics[list(columns)].astype(float)
    spread = (values.max() - values.min()).replace(0, 1.0)
    colors = (values - values.min()) / spread
    for column, (_, higher_is_better) in columns.items():
        if not higher_is_better:
            colors[column] = 1 - colors[column]
    fig, ax = plt.subplots(figsize=(13, 5.6))
    ax.imshow(colors, cmap=pl.DIVERGING, vmin=0, vmax=1, aspect="auto")
    for i, j in np.ndindex(values.shape):
        shade = colors.iat[i, j]
        ax.text(j, i, f"{values.iat[i, j]:.2f}", ha="center", va="center", fontsize=10,
                color="white" if shade > 0.85 else pl.INK)
    ax.set_xticks(range(len(columns)), [f"{label}\n({'higher' if up else 'lower'})" for label, up in columns.values()],
                  fontsize=9.5)
    ax.set_yticks(range(len(metrics)), metrics["label"])
    ax.xaxis.tick_top()
    ax.set_xticks(np.arange(len(columns) - 1) + 0.5, minor=True)
    ax.set_yticks(np.arange(len(metrics) - 1) + 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0, top=False)
    ax.spines[:].set_visible(False)
    pl.title(fig, "All methods on all metrics",
             "Test set. Blue: best in the column, red: worst. In brackets: which direction is better")
    pl.save(fig, path, source)


def dumbbell(ax: plt.Axes, names: list[str], before: np.ndarray, after: np.ndarray, fmt: str) -> None:
    """Gray dot (before) joined to blue dot (after) for each row."""
    y = np.arange(len(names))[::-1]
    span = max(np.nanmax(np.concatenate([before, after])), 0.01)
    ax.hlines(y, before, after, color=pl.GRID, linewidth=3, zorder=1)
    ax.scatter(before, y, s=75, color=pl.GRAY, edgecolor="white", linewidth=1.5, zorder=2)
    ax.scatter(after, y, s=75, color=pl.BLUE, edgecolor="white", linewidth=1.5, zorder=3)
    for row, old, new in zip(y, before, after):
        if np.isfinite(old) and abs(new - old) > 0.004 * span:
            ax.text(old + (0.035 if old > new else -0.035) * span, row, fmt.format(old), va="center",
                    ha="left" if old > new else "right", fontsize=9.5, color=pl.MUTED)
        if np.isfinite(new):
            ax.text(new + (0.035 if new >= old else -0.035) * span, row, fmt.format(new), va="center",
                    ha="left" if new >= old else "right", fontsize=9.5)
    ax.set_yticks(y, names)
    ax.set_ylim(-0.6, len(names) - 0.4)
    ax.set_xlim(-0.12 * span, span * 1.18)
    ax.xaxis.set_visible(False)
    ax.spines["bottom"].set_visible(False)


def group_change(before: pd.DataFrame, after: pd.DataFrame, winner_label: str, path: Path, source: str) -> None:
    """Shortlist rate and miss rate per gender x age cell, baseline against winner."""
    names = [f"{g}  (n={int(n)}, {int(p)} pos.)" for g, n, p in zip(before.index, before["n"], before["positives"])]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for ax, column, label in zip(axes, ("selection_rate", "fnr"), ("Shortlist rate", "Miss rate (FNR)")):
        dumbbell(ax, names, before[column].to_numpy(float), after[column].to_numpy(float), "{:.0%}")
        ax.set_title(label, loc="left", fontsize=11, color=pl.MUTED)
    pl.title(fig, "What changes for each group", f"Gray: raw baseline. Blue: {winner_label}. Test set; small groups are noisy")
    pl.save(fig, path, source)


def threshold_shifts(logs: dict[str, list[dict]], labels: dict[str, str], path: Path, source: str) -> None:
    """Cutoff of each cell compared with the single tuned cutoff."""
    fig, axes = plt.subplots(1, len(logs), figsize=(12, 4.2), sharey=True)
    for ax, (name, log) in zip(np.atleast_1d(axes), logs.items()):
        table = pd.DataFrame(log)
        dumbbell(ax, table["group"].tolist(), table["threshold_before"].to_numpy(), table["threshold_after"].to_numpy(),
                 "{:.2f}")
        ax.set_title(labels[name], loc="left", fontsize=11, color=pl.MUTED)
    pl.title(fig, "How far each group's cutoff moved", "Gray: single tuned cutoff. Blue: group cutoff. Lower is easier to pass")
    pl.save(fig, path, source)


def simple_bars(names: list[str], values: np.ndarray, path: Path, source: str, heading: str, subtitle: str,
                fmt: str = "{:.2f}", rule: float | None = None, errors: np.ndarray | None = None) -> None:
    """Horizontal bars in the given order, first item on top."""
    fig, ax = plt.subplots(figsize=(9.5, 1.7 + 0.42 * len(names)))
    y = np.arange(len(names))[::-1]
    if errors is None:
        bars = ax.barh(y, values, color=pl.BLUE, height=0.55)
        ax.set_xlim(min(0, values.min() * 1.3), max(values.max(), rule or 0) * 1.15)
        for bar, value in zip(bars, values):
            ax.text(max(value, 0) + np.ptp(ax.get_xlim()) * 0.012, bar.get_y() + bar.get_height() / 2,
                    fmt.format(value).replace("-0.000", "0.000"), va="center", fontsize=10,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8})
        ax.xaxis.set_visible(False)
        ax.spines["bottom"].set_visible(False)
    else:
        ax.errorbar(values, y, xerr=errors, fmt="o", color=pl.BLUE, markersize=8, linewidth=2)
        ax.grid(axis="x")
    if rule is not None:
        ax.axvline(rule, color=pl.MUTED, linewidth=1.5, linestyle=(0, (6, 4)))
    ax.set_yticks(y, names)
    pl.title(fig, heading, subtitle)
    pl.save(fig, path, source)


def lambda_sweep(sweep: pd.DataFrame, chosen: float, path: Path, source: str) -> None:
    """Fairness and cost as the penalty grows, in two panels."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    x = np.arange(len(sweep))
    for ax, column, label in zip(axes, ("disparate_impact_ratio", "expected_cost"),
                                 ("Worse impact ratio, gender or age (higher is better)",
                                  "Expected cost per candidate (lower is better)")):
        ax.plot(x, sweep[column], color=pl.BLUE, linewidth=2, marker="o", markersize=7)
        ax.set_xticks(x, [f"{v:g}" for v in sweep["fairness_lambda"]])
        position = int(np.argmin(np.abs(sweep["fairness_lambda"] - chosen)))
        ax.axvline(position, color=pl.MUTED, linewidth=1.5, linestyle=(0, (6, 4)))
        ax.set_ylim(0, sweep[column].max() * 1.2)
        ax.text(position + 0.08, sweep[column].max() * 1.12, f"used: {chosen:g}", color=pl.MUTED, fontsize=9.5)
        ax.set_title(label, loc="left", fontsize=11, color=pl.MUTED)
        ax.set_xlabel("Penalty strength (lambda)")
        ax.grid(axis="y")
    pl.title(fig, "Turning up the fairness penalty", "Validation set, fairness-regularized model with a tuned cutoff")
    pl.save(fig, path, source)


def true_merit(table: pd.DataFrame, path: Path, source: str) -> None:
    """Share of truly qualified people who are shortlisted, by group and decision maker."""
    makers = list(table.columns)
    fig, axes = plt.subplots(1, len(makers), figsize=(12, 3.9), sharey=True, sharex=True)
    for ax, maker in zip(np.atleast_1d(axes), makers):
        bars = ax.barh(table.index[::-1], table[maker][::-1], color=pl.BLUE, height=0.55)
        ax.set_xlim(0, 1.18)
        pl.label_bars(ax, bars, "{:.0%}")
        ax.set_title(maker, loc="left", fontsize=11, color=pl.MUTED)
        ax.xaxis.set_visible(False)
        ax.spines["bottom"].set_visible(False)
    pl.title(fig, "Who gets through among truly qualified candidates",
             "Test set. Only synthetic data has this unbiased ground truth; no model was trained on it")
    pl.save(fig, path, source)
