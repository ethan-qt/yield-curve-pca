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


# ---------------------------------------------------------------------------
# Milestone 4: rolling PCA and event charts
# ---------------------------------------------------------------------------


def _shade_zero_rates(ax, yields: pd.DataFrame | None, threshold_pct: float = 0.25) -> None:
    """Shade periods when the 3M yield was below `threshold_pct` (data-driven 'zero rates')."""
    if yields is None:
        return
    low = yields["3M"] < threshold_pct
    # Find start/end of each run of True values.
    runs = (low != low.shift()).cumsum()
    first = True
    for _, block in low[low].groupby(runs[low]):
        if len(block) < 21:
            continue  # ignore blips shorter than a month
        ax.axvspan(
            block.index[0],
            block.index[-1],
            color="#eeeeee",
            zorder=0,
            label=f"3M yield < {threshold_pct}%" if first else None,
        )
        first = False


def plot_rolling_explained(
    roll, yields=None, filename="rolling_explained.png", out_dir=None
) -> Path:
    """Top: % explained by PC1-3 per rolling window. Bottom: shape stability vs previous window."""
    from ycpca.pca import FACTOR_NAMES

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(11, 7), sharex=True, gridspec_kw={"height_ratios": [3, 2]}
    )
    for ax in (ax1, ax2):
        _shade_zero_rates(ax, yields)
    for i, pc in enumerate(roll.explained.columns):
        s = 100 * roll.explained[pc]
        ax1.plot(
            s.index,
            s.values,
            color=SERIES_COLORS[i],
            linewidth=2,
            label=f"{pc} {FACTOR_NAMES.get(pc, '')}",
        )
        st = roll.stability[pc]
        ax2.plot(st.index, st.values, color=SERIES_COLORS[i], linewidth=1.5, label=pc)
    _style(
        ax1,
        f"Rolling PCA: % of daily-change variance explained "
        f"({roll.window_days}-day windows, stepped every {roll.step_days} days)",
        "% explained",
    )
    ax1.set_ylim(0, 100)
    ax1.legend(frameon=False, loc="center left", ncols=4, fontsize=9)
    _style(
        ax2,
        "Shape stability: |cosine| between each window's loadings and the previous "
        "window's (1 = same shape)",
        "|cosine|",
    )
    ax2.title.set_fontsize(10)
    ax2.set_ylim(0, 1.05)
    ax2.legend(frameon=False, loc="lower left", ncols=3, fontsize=9)
    fig.tight_layout()
    return _save(fig, filename, out_dir)


def plot_rolling_loadings_heatmap(
    roll, pc: str = "PC2", filename="rolling_loadings_heatmap.png", out_dir=None
) -> Path:
    """Heatmap of one PC's loadings: rows = maturities, columns = window end dates."""
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    from ycpca.pca import FACTOR_NAMES

    L = roll.loadings[pc]
    # Diverging: blue (negative) -> neutral gray (0) -> orange (positive).
    cmap = LinearSegmentedColormap.from_list("div", ["#1c5fae", "#e8e8e8", "#c4511a"])
    lim = float(abs(L.to_numpy()).max())
    fig, ax = plt.subplots(figsize=(11, 4.6))
    dates = mdates_num(L.index)
    mesh = ax.pcolormesh(
        dates,
        range(len(L.columns)),
        L.T.to_numpy(),
        cmap=cmap,
        norm=TwoSlopeNorm(0, -lim, lim),
        shading="nearest",
    )
    ax.set_yticks(range(len(L.columns)))
    ax.set_yticklabels(L.columns)
    ax.xaxis_date()
    cbar = fig.colorbar(mesh, ax=ax, pad=0.01)
    cbar.set_label("Loading", color=TEXT_MUTED)
    _style(
        ax,
        f"{pc} ({FACTOR_NAMES.get(pc, '')}) loadings by maturity, rolling "
        f"{roll.window_days}-day windows",
        "Maturity",
    )
    ax.grid(False)
    ax.text(
        0,
        -0.14,
        "Each column is one window, dated by its last day. Blue = yield moves "
        "down when the PC score is positive; orange = up.",
        transform=ax.transAxes,
        fontsize=8,
        color=TEXT_MUTED,
    )
    return _save(fig, filename, out_dir)


def mdates_num(index):
    import matplotlib.dates as mdates

    return mdates.date2num(pd.DatetimeIndex(index).to_pydatetime())


def plot_event_impact(tables: dict, filename="event_impact.png", out_dir=None) -> Path:
    """Grouped bars: x = factor, one bar per event type, y = ratio of mean |score| vs
    no-event days, with bootstrap 95% intervals. One panel per sample window."""
    import numpy as np

    from ycpca.pca import FACTOR_NAMES

    fig, axes = plt.subplots(1, len(tables), figsize=(6 * len(tables), 4.6), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (title, tab) in zip(axes, tables.items(), strict=True):
        factors = list(dict.fromkeys(tab["factor"]))
        events = list(dict.fromkeys(tab["event"]))
        width = 0.8 / len(events)
        ax.axhline(1, color=TEXT, linewidth=1)
        for j, ev in enumerate(events):
            sub = tab[tab["event"] == ev].set_index("factor").loc[factors]
            x = np.arange(len(factors)) + (j - (len(events) - 1) / 2) * width
            err = np.vstack([sub["ratio"] - sub["ci_low"], sub["ci_high"] - sub["ratio"]])
            ax.bar(x, sub["ratio"], width=width * 0.92, color=SERIES_COLORS[j], label=ev)
            ax.errorbar(
                x, sub["ratio"], yerr=err, fmt="none", ecolor="#555555", elinewidth=1, capsize=3
            )
        ax.set_xticks(range(len(factors)))
        ax.set_xticklabels([f"{f}\n{FACTOR_NAMES.get(f, '')}" for f in factors])
        _style(ax, title, "Mean |score| on event days / no-event days" if ax is axes[0] else "")
        ax.title.set_fontsize(11)
        ax.legend(frameon=False, fontsize=9, loc="upper right")
    fig.suptitle(
        "Factor moves on event days vs. days with no FOMC/CPI/jobs release "
        "(bars = ratio, whiskers = bootstrap 95% interval; 1.0 = no difference)",
        x=0.01,
        ha="left",
        fontsize=11,
        color=TEXT,
    )
    fig.tight_layout()
    return _save(fig, filename, out_dir)


# ---------------------------------------------------------------------------
# Milestone 5: hedge comparison
# ---------------------------------------------------------------------------


def plot_hedge_comparison(
    periods: dict, pnls, S, filename="hedge_comparison.png", out_dir=None
) -> Path:
    """Left: daily P&L std of each trade in several periods.
    Middle: does the level-neutral steepener track slope (PC2)?
    Right: which butterfly actually tracks curvature (PC3)?"""
    import numpy as np

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.6), gridspec_kw={"width_ratios": [1.7, 1, 1]})
    ax = axes[0]
    names = list(next(iter(periods.values())).index)
    x = np.arange(len(names))
    w = 0.8 / len(periods)
    for j, (lab, tab) in enumerate(periods.items()):
        vals = tab.loc[names, "daily P&L std ($)"].to_numpy() / 1000
        ax.bar(
            x + (j - (len(periods) - 1) / 2) * w,
            vals,
            width=w * 0.92,
            color=SERIES_COLORS[j],
            label=lab,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(
        [n.replace("-neutral ", "-neutral\n").replace(" fly", "\nfly") for n in names],
        fontsize=7.5,
    )
    _style(ax, "Daily P&L volatility per trade ($10mm leg)", "Std of daily P&L ($ thousands)")
    ax.legend(frameon=False, fontsize=8, loc="upper left")

    ax = axes[1]
    name = next(n for n in pnls if n.startswith("2."))
    p, s = pnls[name], S.loc[pnls[name].index, "PC2"]
    ax.axhline(0, color="#999999", linewidth=0.8)
    ax.axvline(0, color="#999999", linewidth=0.8)
    ax.scatter(s, p / 1000, s=9, color=SERIES_COLORS[0], alpha=0.5, linewidths=0)
    _style(
        ax,
        f"{name.split('. ', 1)[1]}, 2021-now\nvs. its target factor PC2 (slope)",
        "Daily P&L ($ thousands)",
    )
    ax.title.set_fontsize(10)
    ax.set_xlabel("PC2 score that day", color=TEXT_MUTED)
    ax.text(
        0.03,
        0.95,
        f"corr = {p.corr(s):.2f}",
        transform=ax.transAxes,
        va="top",
        fontsize=10,
        color=TEXT,
    )

    ax = axes[2]
    ax.axhline(0, color="#999999", linewidth=0.8)
    ax.axvline(0, color="#999999", linewidth=0.8)
    for j, key in enumerate(("3.", "5.")):
        name = next(n for n in pnls if n.startswith(key))
        p, s = pnls[name], S.loc[pnls[name].index, "PC3"]
        label = name.split(". ", 1)[1].replace("PC1/PC2-neutral ", "")
        ax.scatter(
            s,
            p / 1000,
            s=9,
            color=SERIES_COLORS[j + 1],
            alpha=0.45,
            linewidths=0,
            label=f"{label} (corr {p.corr(s):.2f})",
        )
    _style(
        ax,
        "PC1/PC2-neutral flies, 2021-now,\nvs. the curvature factor PC3",
        "Daily P&L ($ thousands)",
    )
    ax.title.set_fontsize(10)
    ax.set_xlabel("PC3 score that day", color=TEXT_MUTED)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle(
        "Hedge risk check: naive vs. factor-neutral trades (P&L from actual daily "
        "yield changes; DV01s held fixed; no carry/roll-down)",
        x=0.01,
        ha="left",
        fontsize=12,
        color=TEXT,
    )
    fig.tight_layout()
    return _save(fig, filename, out_dir)


# ---------------------------------------------------------------------------
# Milestone 6: relative value charts
# ---------------------------------------------------------------------------

CHEAP = "#c4511a"  # orange-red: yield above model
RICH = "#1c5fae"  # blue: yield below model


def plot_rich_cheap_today(
    resid_row: pd.Series,
    z_row: pd.Series,
    date,
    fit_label: str,
    filename="rich_cheap_today.png",
    out_dir=None,
) -> Path:
    """Residual (actual minus 3-factor model, bp) by maturity for one date, z-scores labeled."""
    fig, ax = plt.subplots(figsize=(10, 4.8))
    x = range(len(resid_row))
    colors = [CHEAP if v > 0 else RICH for v in resid_row]
    ax.axhline(0, color=TEXT, linewidth=1)
    ax.bar(x, resid_row.to_numpy(), color=colors, width=0.6)
    for xi, (v, z) in enumerate(zip(resid_row, z_row, strict=True)):
        ax.annotate(
            f"{v:+.1f} bp\nz {z:+.1f}",
            xy=(xi, v),
            xytext=(0, 4 if v >= 0 else -4),
            textcoords="offset points",
            ha="center",
            va="bottom" if v >= 0 else "top",
            fontsize=8,
            color=TEXT,
        )
    ax.set_xticks(list(x))
    ax.set_xticklabels(resid_row.index)
    lim = max(abs(resid_row).max() * 1.45, 1)
    ax.set_ylim(-lim, lim)
    _style(ax, f"Rich/cheap vs. the 3-factor model on {date}", "Actual minus model (bp)")
    ax.text(
        0.01,
        0.97,
        "Above 0 = yield higher than model = CHEAP",
        transform=ax.transAxes,
        fontsize=9,
        color=CHEAP,
        va="top",
    )
    ax.text(
        0.01,
        0.03,
        "Below 0 = yield lower than model = RICH",
        transform=ax.transAxes,
        fontsize=9,
        color=RICH,
        va="bottom",
    )
    ax.text(
        0,
        -0.13,
        f"Model = window-average curve + projection on PC1-PC3 ({fit_label}). "
        "z = residual vs. its own last 60 days.",
        transform=ax.transAxes,
        fontsize=8,
        color=TEXT_MUTED,
    )
    return _save(fig, filename, out_dir)


def plot_rv_backtest(
    dailies: dict, split_date, summaries: dict, filename="rv_backtest.png", out_dir=None
) -> Path:
    """One panel per strategy variant: cumulative P&L with and without costs; OOS shaded."""
    fig, axes = plt.subplots(len(dailies), 1, figsize=(11, 4.2 * len(dailies)), sharex=True)
    for ax, (name, daily) in zip(axes, dailies.items(), strict=True):
        ax.axvspan(
            split_date, daily.index[-1], color="#eeeeee", zorder=0, label="Out-of-sample (last 30%)"
        )
        ax.axhline(0, color="#999999", linewidth=0.8)
        for col, label, color in [
            ("gross", "Without costs", SERIES_COLORS[0]),
            ("net", "With costs", SERIES_COLORS[1]),
        ]:
            cum = daily[col].cumsum() / 1000
            ax.plot(cum.index, cum.to_numpy(), color=color, linewidth=2, label=label)
            ax.annotate(
                f"${cum.iloc[-1]:,.0f}k",
                xy=(cum.index[-1], cum.iloc[-1]),
                xytext=(6, 0),
                textcoords="offset points",
                va="center",
                fontsize=9,
                color=TEXT,
            )
        sh = summaries[name]["Sharpe (annualized)"]
        _style(
            ax,
            f"{name}: Sharpe with costs in-sample {sh[('in-sample', 'with costs')]:.2f}, "
            f"out-of-sample {sh[('out-of-sample', 'with costs')]:.2f}",
            "Cumulative P&L ($ thousands)",
        )
        ax.title.set_fontsize(10)
        ax.legend(frameon=False, loc="lower left", fontsize=9)
    fig.suptitle(
        "Rich/cheap mean-reversion backtest, 2021-now ($10mm belly per trade, "
        "walk-forward PCA, no look-ahead)",
        x=0.01,
        ha="left",
        fontsize=12,
        color=TEXT,
    )
    axes[-1].text(
        0,
        -0.16,
        "Research test only: P&L from yield changes with fixed DV01s; "
        "no carry, roll-down or financing; costs = 0.25 bp x leg DV01 at entry and "
        "exit.",
        transform=axes[-1].transAxes,
        fontsize=8,
        color=TEXT_MUTED,
    )
    fig.tight_layout()
    return _save(fig, filename, out_dir)
