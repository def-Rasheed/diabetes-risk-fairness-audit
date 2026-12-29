"""Shared chart style, so every figure in the deck looks like one set."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GRAY, INK, MUTED, GRID = "#a8a8a8", "#191919", "#666666", "#e6e6e6"
SEQUENTIAL = LinearSegmentedColormap.from_list("blues", ["#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"])
DIVERGING = LinearSegmentedColormap.from_list("worse_better", ["#ec4647", "#efefef", "#257de0"])

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "text.color": INK, "axes.labelcolor": MUTED,
    "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "axes.grid": False, "grid.color": GRID, "grid.linewidth": 0.8, "xtick.color": MUTED, "ytick.color": INK,
    "xtick.major.size": 0, "ytick.major.size": 0, "figure.facecolor": "white", "legend.frameon": False,
})


def title(fig: Figure, text: str, subtitle: str = "") -> None:
    """Left-aligned headline with a quieter line under it."""
    height = fig.get_size_inches()[1]
    fig.text(0.02, 1 - 0.18 / height, text, fontsize=15, fontweight="bold", va="top")
    if subtitle:
        fig.text(0.02, 1 - 0.52 / height, subtitle, fontsize=10.5, color=MUTED, va="top")


def save(fig: Figure, path: Path, source: str) -> Path:
    """Add the data source, lay out below the title block and write the PNG."""
    height = fig.get_size_inches()[1]
    fig.text(0.02, 0.10 / height, f"Data: {source}", fontsize=8.5, color=MUTED, va="bottom")
    fig.tight_layout(rect=(0.01, 0.32 / height, 0.99, 1 - 0.85 / height))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def label_bars(ax: Axes, bars, fmt: str = "{:.0%}") -> None:
    """Write each horizontal bar's value just past its end."""
    span = ax.get_xlim()[1] - ax.get_xlim()[0]
    for bar in bars:
        ax.text(bar.get_width() + span * 0.012, bar.get_y() + bar.get_height() / 2, fmt.format(bar.get_width()),
                va="center", fontsize=10)
