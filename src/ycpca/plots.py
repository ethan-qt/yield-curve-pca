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


# ---------------------------------------------------------------------------
# Milestone 2: PCA charts
# ---------------------------------------------------------------------------


def _window_label(result) -> str:
    return f"{result.window_start.date()} to {result.window_end.date()}"


def _maturity_axis(ax, maturities, compact: bool = False) -> None:
    """x-axis spaced by real maturity in years, ticked at each maturity."""
    from ycpca.data import MATURITY_YEARS

    years = [MATURITY_YEARS[m] for m in maturities]
    ax.set_xticks(years)
    # 3M/6M/1Y/2Y/3Y sit close together, so only label from 2Y up plus 3M.
    shown = {"3M", "5Y", "10Y", "20Y", "30Y"} if compact else None

    def show(m):
        return m in shown if compact else (m == "3M" or MATURITY_YEARS[m] >= 2)

    ax.set_xticklabels([m if show(m) else "" for m in maturities])
    ax.set_xlabel("Maturity (years, to scale)", color=TEXT_MUTED)


def plot_loadings(result, k: int = 3, filename: str = "loadings.png", out_dir=None) -> Path:
    """PC1..PCk loadings against maturity, labeled Level / Slope / Curvature."""
    from ycpca.data import MATURITY_YEARS
    from ycpca.pca import FACTOR_NAMES

    years = [MATURITY_YEARS[m] for m in result.maturities]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.axhline(0, color="#999999", linewidth=0.8)
    for i in range(k):
        pc = f"PC{i + 1}"
        name = FACTOR_NAMES.get(pc, pc)
        pct = 100 * result.explained_ratio[pc]
        vals = result.loadings[pc].to_numpy()
        ax.plot(
            years,
            vals,
            color=SERIES_COLORS[i],
            linewidth=2,
            marker="o",
            markersize=5,
            label=f"{pc} {name} ({pct:.1f}%)",
        )
        ax.annotate(
            f"{name}",
            xy=(years[-1], vals[-1]),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
            color=TEXT,
        )
    _style(ax, f"PCA loadings of daily yield changes, {_window_label(result)}", "Loading")
    _maturity_axis(ax, result.maturities)
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    ax.text(
        0,
        -0.2,
        f"{result.matrix.capitalize()} matrix, {result.n_obs} days. Signs fixed: "
        "+Level = yields up, +Slope = steeper, +Curvature = belly (5Y) up vs. wings.",
        transform=ax.transAxes,
        fontsize=8,
        color=TEXT_MUTED,
    )
    return _save(fig, filename, out_dir)


def plot_explained_variance(
    result, n: int | None = None, filename="explained_variance.png", out_dir=None
) -> Path:
    """Bars: % of variance explained by each PC. Line: cumulative %. One shared 0-100% axis."""
    ratio = 100 * result.explained_ratio
    n = n or len(ratio)
    ratio = ratio.iloc[:n]
    cum = ratio.cumsum()
    x = range(1, n + 1)
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.bar(x, ratio.to_numpy(), color=SERIES_COLORS[0], width=0.6, label="This PC")
    ax.plot(
        x,
        cum.to_numpy(),
        color=SERIES_COLORS[1],
        linewidth=2,
        marker="o",
        markersize=5,
        label="Cumulative",
    )
    for xi, (r, c) in zip(x, zip(ratio, cum, strict=True), strict=True):
        if xi <= 3:
            ax.annotate(
                f"{r:.1f}%",
                xy=(xi, r),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                fontsize=9,
                color=TEXT,
            )
            if xi > 1:  # at PC1 the cumulative equals the bar, so one label is enough
                ax.annotate(
                    f"{c:.1f}%",
                    xy=(xi, c),
                    xytext=(0, 8),
                    textcoords="offset points",
                    ha="center",
                    fontsize=9,
                    color=TEXT,
                )
    ax.set_xticks(list(x))
    ax.set_xticklabels([f"PC{i}" for i in x])
    ax.set_ylim(0, 108)
    _style(
        ax,
        f"Variance of daily yield changes explained by each PC, {_window_label(result)}",
        "% of total variance",
    )
    ax.legend(frameon=False, loc="center right")
    return _save(fig, filename, out_dir)


def plot_loadings_by_window(
    results: dict, k: int = 3, filename="loadings_by_window.png", out_dir=None
) -> Path:
    """Small multiples: one panel per PC, one line per sample window."""
    from ycpca.data import MATURITY_YEARS
    from ycpca.pca import FACTOR_NAMES

    fig, axes = plt.subplots(1, k, figsize=(13, 4.2), sharey=True)
    for i, ax in enumerate(axes):
        pc = f"PC{i + 1}"
        ax.axhline(0, color="#999999", linewidth=0.8)
        for j, (label, res) in enumerate(results.items()):
            years = [MATURITY_YEARS[m] for m in res.maturities]
            ax.plot(
                years,
                res.loadings[pc],
                color=SERIES_COLORS[j],
                linewidth=2,
                marker="o",
                markersize=4,
                label=f"{label} ({100 * res.explained_ratio[pc]:.0f}%)",
            )
        _style(ax, f"{pc} {FACTOR_NAMES.get(pc, '')}", "Loading" if i == 0 else "")
        _maturity_axis(ax, results[next(iter(results))].maturities, compact=True)
        ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle(
        "Loadings by sample window (legend: % of variance explained)",
        x=0.01,
        ha="left",
        fontsize=12,
        color=TEXT,
    )
    fig.tight_layout()
    return _save(fig, filename, out_dir)


# ---------------------------------------------------------------------------
# Milestone 3: attribution chart
# ---------------------------------------------------------------------------


def plot_recent_attribution(
    attr: pd.DataFrame, n_days: int = 60, filename="recent_attribution.png", out_dir=None
) -> Path:
    """Last n days of level / slope / curvature (bp), one panel each, sharing the date axis.

    Three panels instead of stacked bars: the three measures are different spreads,
    so adding them on top of each other would not mean anything.
    """
    recent = attr.iloc[-n_days:]
    panels = [
        ("level_bp", "Level: average change across maturities (bp)"),
        ("slope_bp", "Slope: change in 2s10s, 10Y minus 2Y (bp)"),
        ("curvature_bp", "Curvature: change in 2 x 5Y - 2Y - 10Y (bp)"),
    ]
    fig, axes = plt.subplots(3, 1, figsize=(11, 7.5), sharex=True)
    x = range(len(recent))
    for i, (ax, (col, title)) in enumerate(zip(axes, panels, strict=True)):
        ax.axhline(0, color="#999999", linewidth=0.8)
        ax.bar(x, recent[col].to_numpy(), color=SERIES_COLORS[i], width=0.75)
        _style(ax, title, "bp")
        ax.title.set_fontsize(10)
    # Tick every ~5 trading days with the date.
    ticks = list(range(0, len(recent), 5))
    axes[-1].set_xticks(ticks)
    axes[-1].set_xticklabels([recent.index[t].strftime("%b %d") for t in ticks], fontsize=8)
    fig.suptitle(
        f"Daily curve moves, last {n_days} trading days "
        f"({recent.index[0].date()} to {recent.index[-1].date()})",
        x=0.01,
        ha="left",
        fontsize=12,
        color=TEXT,
    )
    fig.tight_layout()
    return _save(fig, filename, out_dir)
