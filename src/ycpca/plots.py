"""All matplotlib chart functions. Each one saves a PNG to outputs/ and returns the path.

Style choices (kept consistent across the project):
  - Thin 2px lines, light gray grid, no top/right frame.
  - A fixed color order for series (blue, orange, aqua, ...), so the same maturity
    or factor always gets the same color across charts.
  - Lines are labeled directly at their right end instead of only in a legend.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files, no window needed
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from ycpca.config import OUTPUTS_DIR  # noqa: E402

# Categorical colors in fixed order (validated colorblind-safe palette, light mode).
SERIES_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
TEXT = "#191919"
TEXT_MUTED = "#666666"
GRID = "#e5e5e5"
NEGATIVE_FILL = "#ec4647"


def _style(ax, title: str, ylabel: str) -> None:
    ax.set_title(title, loc="left", fontsize=12, color=TEXT, pad=10)
    ax.set_ylabel(ylabel, color=TEXT_MUTED)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bbbbbb")
    ax.tick_params(colors=TEXT_MUTED)


def _save(fig, name: str, out_dir: Path | None = None) -> Path:
    out_dir = Path(out_dir or OUTPUTS_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def plot_levels(yields: pd.DataFrame, maturities=("2Y", "10Y", "30Y"), out_dir=None) -> Path:
    """Yield levels over time for a few maturities (percent)."""
    fig, ax = plt.subplots(figsize=(10, 4.8))
    for i, m in enumerate(maturities):
        ax.plot(yields.index, yields[m].values, color=SERIES_COLORS[i], linewidth=1.6, label=m)
    # Direct labels at the right end, nudged apart so they never overlap.
    last = yields[list(maturities)].iloc[-1].sort_values()
    label_y, min_gap = [], 0.28  # min_gap in percent units on the y-axis
    for v in last.values:
        label_y.append(max(v, label_y[-1] + min_gap) if label_y else v)
    for (m, v), y_text in zip(last.items(), label_y, strict=True):
        ax.annotate(
            f"{m}  {v:.2f}%",
            xy=(yields.index[-1], v),
            xytext=(yields.index[-1] + pd.Timedelta(days=60), y_text),
            va="center",
            fontsize=9,
            color=TEXT,
        )
    _style(
        ax,
        f"Treasury constant-maturity yields, {yields.index[0].date()} to {yields.index[-1].date()}",
        "Yield (%)",
    )
    ax.legend(frameon=False, loc="upper left", ncols=len(maturities))
    ax.text(
        0,
        -0.12,
        "Source: FRED (DGS2, DGS10, DGS30). Complete-curve days only.",
        transform=ax.transAxes,
        fontsize=8,
        color=TEXT_MUTED,
    )
    return _save(fig, "levels.png", out_dir)


def plot_2s10s(yields: pd.DataFrame, out_dir=None) -> Path:
    """The 2s10s spread (10Y minus 2Y) in bp, with a zero line and inverted periods shaded."""
    spread_bp = (yields["10Y"] - yields["2Y"]) * 100
    fig, ax = plt.subplots(figsize=(10, 4.4))
    ax.plot(spread_bp.index, spread_bp.values, color=SERIES_COLORS[0], linewidth=1.4)
    ax.axhline(0, color=TEXT, linewidth=1)
    ax.fill_between(
        spread_bp.index,
        spread_bp.values,
        0,
        where=spread_bp.values < 0,
        color=NEGATIVE_FILL,
        alpha=0.25,
        linewidth=0,
        label="Inverted (10Y below 2Y)",
    )
    _style(ax, "2s10s spread: 10Y yield minus 2Y yield", "Spread (bp)")
    ax.legend(frameon=False, loc="lower left")
    ax.annotate(
        f"latest {spread_bp.iloc[-1]:+.0f} bp",
        xy=(spread_bp.index[-1], spread_bp.iloc[-1]),
        xytext=(6, 0),
        textcoords="offset points",
        va="center",
        fontsize=9,
        color=TEXT,
    )
    return _save(fig, "2s10s.png", out_dir)
