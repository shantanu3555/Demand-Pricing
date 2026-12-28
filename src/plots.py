"""Shared chart style, so every figure in the project looks like one system."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Validated categorical slots, always used in this order. Chrome and ink colors.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, INK_2, GRID, AXIS, NEUTRAL = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#efefef"

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"],
    "font.size": 10,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK_2,
    "axes.titlecolor": INK,
    "axes.titleweight": "bold",
    "axes.titlesize": 12,
    "axes.titlelocation": "left",
    "xtick.color": INK_2,
    "ytick.color": INK_2,
    "figure.facecolor": "white",
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
})


def style(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def head(ax: plt.Axes, title: str, subtitle: str, source: str, lift: float = 0) -> None:
    """Title, then subtitle, then room for a legend row, above the plot.

    Offsets are in points so the spacing is the same whatever the figure height.
    """
    if source == "synthetic":
        subtitle += "   ·   SYNTHETIC DATA (pipeline test, not real sales)"
    ax.annotate(title, (0, 1), xycoords="axes fraction", xytext=(0, 44 + lift),
                textcoords="offset points", ha="left", va="bottom",
                fontsize=12, fontweight="bold", color=INK)
    ax.annotate(subtitle, (0, 1), xycoords="axes fraction", xytext=(0, 28 + lift),
                textcoords="offset points", ha="left", va="bottom", fontsize=9, color=INK_2)


def legend_row(ax: plt.Axes, n: int) -> None:
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=n,
              fontsize=9, borderaxespad=0.3, handlelength=1.6)


def spread(values: dict[str, float], min_gap: float) -> dict[str, float]:
    """Nudge end-of-line label positions apart so they never overlap."""
    placed: dict[str, float] = {}
    for name in sorted(values, key=values.get):
        y = values[name]
        if placed:
            y = max(y, max(placed.values()) + min_gap)
        placed[name] = y
    return placed
