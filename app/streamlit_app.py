"""Yield curve PCA dashboard (Milestone 7).

Run with:  make app     (or: .venv/bin/streamlit run app/streamlit_app.py)

How it's built (plain language)
-------------------------------
The app never downloads anything on its own. It reads the cleaned data that `make data` saved in
data/processed/, and every number comes from the same functions the scripts use
(ycpca.pca, ycpca.attribution, ycpca.hedging, ...). This file only wires widgets to those
functions and draws interactive Plotly charts. If you see a number here, the same number
comes out of the scripts for the same settings.

Slow steps (PCA fits, rolling PCA, the backtest) are cached with st.cache_data, keyed by the
sidebar settings, so changing tabs is instant and changing a setting recomputes only once.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from ycpca.attribution import compute_attribution, explain_day
from ycpca.config import load_config
from ycpca.data import DataError, build_dataset, load_processed
from ycpca.events import align, event_impact, load_events
from ycpca.hedging import (
    factor_exposures,
    leg_dv01s,
    neutral_butterfly,
    neutral_pair,
    total_dv01,
    trade_pnl,
)
from ycpca.pca import fit_pca, scores, window
from ycpca.plots import SERIES_COLORS
from ycpca.relative_value import (
    backtest,
    dv01_vector,
    residuals_from_fit,
    rolling_zscore,
    split_performance,
    walk_forward,
)
from ycpca.rolling import rolling_pca

st.set_page_config(page_title="Yield Curve PCA", layout="wide")

CFG = load_config()
CHEAP, RICH = "#c4511a", "#1c5fae"
TEMPLATE = dict(
    margin=dict(l=10, r=10, t=50, b=10),
    font=dict(size=13),
    legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0),
)


# ---------------------------------------------------------------------------
# Cached data and computations (all call the package functions)
# ---------------------------------------------------------------------------


@st.cache_data(show_spinner=False)
def get_data():
    return load_processed()


@st.cache_data(show_spinner="Fitting PCA...")
def get_pca(start, end, matrix):
    _, changes = get_data()
    return fit_pca(window(changes, start, end), matrix)


@st.cache_data(show_spinner=False)
def get_attribution(start, end, matrix, k):
    _, changes = get_data()
    return compute_attribution(
        window(changes, start, end),
        get_pca(start, end, matrix),
        k,
        CFG["attribution"]["quiet_threshold_bp"],
    )


@st.cache_data(show_spinner="Running rolling PCA over the full history...")
def get_rolling(matrix, k):
    _, changes = get_data()
    return rolling_pca(
        changes, CFG["rolling"]["window_days"], CFG["rolling"]["step_days"], k, matrix
    )


@st.cache_data(show_spinner="Comparing event days with other days (bootstrap)...")
def get_event_impact(start, end, matrix, k):
    _, changes = get_data()
    w = window(changes, start, end)
    S = scores(get_pca(start, end, matrix), w, k)
    events = {name: align(d, S.index)[0] for name, d in load_events().items()}
    return event_impact(S, events)


@st.cache_data(show_spinner=False)
def get_all_events():
    return load_events(types=("scheduled", "unscheduled"))


@st.cache_data(show_spinner="Computing rich/cheap residuals...")
def get_rich_cheap(start, end, k):
    yields, changes = get_data()
    w = window(changes, start, end)
    pca = get_pca(start, end, "covariance")
    resid = residuals_from_fit(yields.loc[w.index], pca, w.index, k)
    return resid, rolling_zscore(resid, CFG["relative_value"]["zscore_lookback_days"])


@st.cache_data(show_spinner="Running the walk-forward backtest (a few seconds)...")
def get_backtest(start, end, k, leverage_limit):
    yields, changes = get_data()
    rv = CFG["relative_value"]
    wf = walk_forward(
        yields,
        changes,
        start,
        end,
        CFG["rolling"]["window_days"],
        CFG["rolling"]["step_days"],
        rv["zscore_lookback_days"],
        k,
    )
    trades, daily = backtest(
        yields,
        changes,
        wf,
        rv["entry_z"],
        rv["exit_z"],
        20,
        rv["cost_bp_per_trade"],
        CFG["hedging"]["default_notional"],
        max_wing_ratio=rv["max_wing_dv01_ratio"] if leverage_limit else None,
    )
    split = daily.index[int(len(daily) * 0.70)]
    return trades, daily, split, split_performance(trades, daily, split)


# ---------------------------------------------------------------------------
# Small display helpers (formatting and charts only, no math)
# ---------------------------------------------------------------------------


def fig_layout(fig, title, ytitle=None, height=420):
    fig.update_layout(title=title, height=height, **TEMPLATE)
    if ytitle:
        fig.update_yaxes(title=ytitle)
    return fig


def curve_fig(curves: dict, title):
    fig = go.Figure()
    for i, (label, row) in enumerate(curves.items()):
        fig.add_scatter(
            x=list(row.index),
            y=row.to_numpy(),
            name=label,
            mode="lines+markers",
            line=dict(color=SERIES_COLORS[i], width=3 if i == 0 else 2),
        )
    return fig_layout(fig, title, "Yield (%)")


def date_on_or_before(index, d):
    return index[index.get_indexer([pd.Timestamp(d)], method="pad")[0]]


def money(x):
    x = round(x)  # avoid "-$0"
    return f"-${-x:,.0f}" if x < 0 else f"${x:,.0f}"


FACTOR_TEXT = {
    "PC1": "**Level.** All maturities move the same direction by similar amounts: the whole curve "
    "shifts up or down. It's the market repricing the general path of interest rates (Fed "
    "expectations, inflation, growth). It is by far the biggest factor.",
    "PC2": "**Slope.** Short and long maturities move in opposite directions: the curve steepens "
    "or flattens. Typically the front end moves on Fed news while the long end moves on "
    "inflation and term premium. Positive = steeper (30Y up relative to 3M).",
    "PC3": "**Curvature.** The middle moves against both ends: the belly cheapens or richens "
    "versus the wings. In the recent regime this shape is driven mostly by T-bills (3M) moving "
    "against 2Y-3Y. Positive = belly (5Y) up relative to the ends.",
    "PC4": "**Higher-order shape.** Small, often unstable wiggles in the curve. Usually treated as "
    "noise or as a single maturity moving on its own (supply, liquidity, bill-specific news).",
    "PC5": "**Higher-order shape.** Even smaller than PC4; mostly idiosyncratic moves in one or "
    "two maturities. Not stable across time windows, so don't read much into its shape.",
}


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

st.sidebar.title("Settings")
try:
    yields, changes = get_data()
except DataError as exc:
    st.error(f"No cached data: {exc}  Run `make data` in a terminal, or press Refresh below.")
    yields = changes = None

if st.sidebar.button("Refresh data from FRED", help="Re-download every series and rebuild."):
    with st.spinner("Downloading from FRED..."):
        try:
            build_dataset(CFG, refresh=True)
            st.cache_data.clear()
            st.sidebar.success("Data refreshed.")
            st.rerun()
        except Exception as exc:  # any network or parsing failure: keep the cached data
            st.sidebar.error(f"Download failed, still using the cached data. ({exc})")

if yields is None:
    st.stop()

first, last = changes.index[0].date(), changes.index[-1].date()
default_start = max(CFG["pca"]["main_window"][0].date(), first)
picked = st.sidebar.date_input(
    "PCA window", value=(default_start, last), min_value=first, max_value=last
)
if not isinstance(picked, tuple) or len(picked) != 2:
    st.sidebar.info("Pick an end date too.")
    st.stop()
start, end = (pd.Timestamp(d) for d in picked)
if len(window(changes, start, end)) < 60:
    st.sidebar.error("Pick a window with at least 60 trading days.")
    st.stop()
matrix = st.sidebar.radio(
    "PCA on",
    ["covariance", "correlation"],
    help="Covariance keeps bp units (big-moving maturities count more). "
    "Correlation gives every maturity equal weight.",
)
k = st.sidebar.slider("Number of factors", 2, 5, CFG["pca"]["n_factors"])
st.sidebar.caption(
    f"Data: FRED constant-maturity Treasury yields, {first} to {last} "
    f"({len(changes):,} days). Cached; nothing is downloaded unless you press Refresh."
)
S_KEY = (str(start.date()), str(end.date()))
pca = get_pca(*S_KEY, matrix)
pcs = [f"PC{i + 1}" for i in range(k)]
win_label = f"{start.date()} to {end.date()}"

st.title("Treasury Yield Curve PCA")
tabs = st.tabs(
    [
        "Today's Curve",
        "Factors",
        "Day Explorer",
        "Regimes",
        "Event Impact",
        "Hedge Builder",
        "Rich / Cheap",
    ]
)

# ---------------------------------------------------------------------------
# 1. Today's curve
# ---------------------------------------------------------------------------
with tabs[0]:
    today = yields.index[-1]
    week = date_on_or_before(yields.index, today - pd.Timedelta(days=7))
    month = date_on_or_before(yields.index, today - pd.DateOffset(months=1))
    st.plotly_chart(
        curve_fig(
            {
                f"{today.date()} (latest)": yields.loc[today],
                f"{week.date()} (1 week ago)": yields.loc[week],
                f"{month.date()} (1 month ago)": yields.loc[month],
            },
            "The curve today vs. 1 week and 1 month ago",
        )
    )
    # Attribution for the latest day always uses a window ending on the latest day.
    att_today = get_attribution(S_KEY[0], str(today.date()), matrix, k)
    info = explain_day(today, att_today, k)
    st.subheader(f"Today: {info['label']}")
    st.write(info["summary"])
    c1, c2, c3 = st.columns(3)
    c1.metric("Level (avg change)", f"{info['level_bp']:+.1f} bp")
    c2.metric("Slope (10Y-2Y change)", f"{info['slope_bp']:+.1f} bp")
    c3.metric("Curvature (2x5Y-2Y-10Y)", f"{info['curvature_bp']:+.1f} bp")
    last20 = att_today.tail(20)
    fig = go.Figure()
    for i, (col, name) in enumerate(
        [("level_bp", "Level"), ("slope_bp", "Slope"), ("curvature_bp", "Curvature")]
    ):
        fig.add_bar(x=last20.index, y=last20[col], name=name, marker_color=SERIES_COLORS[i])
    fig.update_layout(barmode="group")
    st.plotly_chart(fig_layout(fig, "Level, slope and curvature, last 20 trading days", "bp"))
    if end != today:
        st.caption(
            f"Today's attribution uses the PCA fitted from {start.date()} to the latest "
            "day, regardless of the window's end date."
        )

# ---------------------------------------------------------------------------
# 2. Factors
# ---------------------------------------------------------------------------
with tabs[1]:
    st.caption(f"PCA on daily yield changes ({matrix} matrix), {win_label}, {pca.n_obs:,} days.")
    left, right = st.columns([3, 2])
    fig = go.Figure()
    for i, pc in enumerate(pcs):
        fig.add_scatter(
            x=pca.maturities,
            y=pca.loadings[pc],
            name=pc,
            mode="lines+markers",
            line=dict(color=SERIES_COLORS[i], width=3 if i < 3 else 1.5),
        )
    fig.add_hline(y=0, line_color="#999999", line_width=1)
    left.plotly_chart(fig_layout(fig, "Loadings: how each maturity moves per factor", "Loading"))
    ev = pca.explained_ratio.iloc[: max(k, 5)]
    fig = go.Figure(
        go.Bar(
            x=list(ev.index),
            y=ev.to_numpy() * 100,
            marker_color=[SERIES_COLORS[0] if pc in pcs else "#bbbbbb" for pc in ev.index],
            text=[f"{v:.1%}" for v in ev],
            textposition="outside",
        )
    )
    right.plotly_chart(
        fig_layout(
            fig, f"Variance explained (first {k}: {pca.explained_ratio.iloc[:k].sum():.1%})", "%"
        )
    )
    for pc in pcs:
        st.markdown(f"{pc} ({pca.explained_ratio[pc]:.1%}): {FACTOR_TEXT[pc]}")

# ---------------------------------------------------------------------------
# 3. Day explorer
# ---------------------------------------------------------------------------
with tabs[2]:
    att = get_attribution(*S_KEY, matrix, k)
    d = st.date_input(
        "Pick a date",
        value=att.index[-1].date(),
        min_value=att.index[0].date(),
        max_value=att.index[-1].date(),
        key="day_pick",
    )
    info = explain_day(d, att, k)
    used = pd.Timestamp(info["date"])
    if "note" in info:
        st.info(info["note"])
    prev = yields.index[yields.index.get_loc(used) - 1]
    events_today = [name for name, dates in get_all_events().items() if used in dates]
    st.subheader(f"{used.date()}: {info['label']}")
    st.write(info["summary"])
    st.write(
        "**Scheduled release / Fed decision that day:** "
        + (", ".join(events_today) if events_today else "none (FOMC, CPI, jobs report)")
    )
    left, right = st.columns(2)
    left.plotly_chart(
        curve_fig(
            {f"{used.date()}": yields.loc[used], f"{prev.date()} (day before)": yields.loc[prev]},
            "The curve before and after",
        )
    )
    sc = pd.Series({pc: info[f"{pc.lower()}_score"] for pc in pcs})
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Change by maturity (bp)", "Factor scores"))
    chg = changes.loc[used, pca.maturities]
    fig.add_bar(
        x=list(chg.index),
        y=chg.to_numpy(),
        marker_color=SERIES_COLORS[0],
        showlegend=False,
        row=1,
        col=1,
    )
    fig.add_bar(
        x=list(sc.index),
        y=sc.to_numpy(),
        marker_color=SERIES_COLORS[1],
        showlegend=False,
        row=1,
        col=2,
    )
    right.plotly_chart(fig_layout(fig, "Decomposition"))
    st.caption(
        f"{k} factors explain {info[f'r2_{k}factor']:.0%} of this day's move. Scores "
        f"are in the PCA's units ({matrix}); see the Factors tab for each shape."
    )

# ---------------------------------------------------------------------------
# 4. Regimes
# ---------------------------------------------------------------------------
with tabs[3]:
    roll = get_rolling(matrix, k)
    st.caption(
        f"PCA refit on every {roll.window_days}-day window, stepping "
        f"{roll.step_days} days, over the full history. Each point uses only data up "
        "to its date."
    )
    fig = go.Figure()
    for i, pc in enumerate(pcs):
        fig.add_scatter(
            x=roll.explained.index,
            y=roll.explained[pc] * 100,
            name=pc,
            line=dict(color=SERIES_COLORS[i]),
        )
    st.plotly_chart(fig_layout(fig, "Share of variance explained, rolling 1-year window", "%"))
    pc_pick = (
        st.segmented_control("Loadings heatmap for", pcs, default="PC1", key="heat_pc") or "PC1"
    )
    L = roll.loadings[pc_pick]
    lim = float(np.abs(L.to_numpy()).max())
    fig = go.Figure(
        go.Heatmap(
            z=L.T.to_numpy(),
            x=L.index,
            y=list(L.columns),
            zmin=-lim,
            zmax=lim,
            zmid=0,
            colorscale=[[0, "#1c5fae"], [0.5, "#f2f2f2"], [1, "#c4511a"]],
            colorbar=dict(title="Loading"),
        )
    )
    st.plotly_chart(
        fig_layout(fig, f"{pc_pick} loadings over time (rows = maturities)", height=380)
    )
    st.caption(
        "Stability = |cosine| between each window's shape and the previous window's "
        "(1 = identical). Consecutive windows share 92% of their days, so it is usually "
        "near 1; watch the dips. Minimum: "
        + ", ".join(
            f"{pc} {roll.stability[pc].min():.2f} ({roll.stability[pc].idxmin().date()})"
            for pc in pcs
        )
        + "."
    )

# ---------------------------------------------------------------------------
# 5. Event impact
# ---------------------------------------------------------------------------
with tabs[4]:
    ei = get_event_impact(*S_KEY, matrix, k)
    st.caption(
        f"{win_label}. Ratio = average |factor score| on event days / on days with no "
        "FOMC, CPI or jobs release. 1.0 = no different. Scheduled events only; dates "
        "from federalreserve.gov and bls.gov."
    )
    fig = go.Figure()
    for i, (name, g) in enumerate(ei.groupby("event", sort=False)):
        fig.add_bar(
            x=g["factor"],
            y=g["ratio"],
            name=f"{name} ({g['n_event_days'].iloc[0]} days)",
            marker_color=SERIES_COLORS[i],
            error_y=dict(
                type="data",
                symmetric=False,
                array=g["ci_high"] - g["ratio"],
                arrayminus=g["ratio"] - g["ci_low"],
            ),
        )
    fig.add_hline(y=1, line_dash="dash", line_color="#666666")
    fig.update_layout(barmode="group")
    st.plotly_chart(
        fig_layout(
            fig,
            "How much bigger factor moves are on event days (bars = 95% bootstrap interval)",
            "Ratio",
        )
    )
    show = ei[
        [
            "event",
            "factor",
            "n_event_days",
            "mean_abs_event",
            "mean_abs_other",
            "ratio",
            "ci_low",
            "ci_high",
            "p_value",
        ]
    ]
    st.dataframe(
        show.style.format({c: "{:.2f}" for c in show.columns[3:8]} | {"p_value": "{:.3f}"}),
        hide_index=True,
    )

# ---------------------------------------------------------------------------
# 6. Hedge builder
# ---------------------------------------------------------------------------
with tabs[5]:
    mats = list(yields.columns)
    hp = get_pca(*S_KEY, "covariance")  # hedge ratios need loadings in bp (see caption)
    L3 = hp.loadings.iloc[:, : max(k, 3)]
    c1, c2, c3 = st.columns(3)
    kind = c1.radio("Trade", ["Steepener", "Flattener", "Butterfly"], horizontal=True)
    notional = c2.number_input(
        "Notional ($)", min_value=1_000_000, value=10_000_000, step=1_000_000, format="%d"
    )
    if kind == "Butterfly":
        a, b, c = st.columns(3)
        left_m = a.selectbox("Left wing", mats, index=mats.index("2Y"))
        belly = b.selectbox("Belly (short)", mats, index=mats.index("5Y"))
        right_m = c.selectbox("Right wing", mats, index=mats.index("10Y"))
        legs_ok = mats.index(left_m) < mats.index(belly) < mats.index(right_m)
    else:
        a, b = st.columns(2)
        short_end = a.selectbox("Shorter maturity", mats, index=mats.index("2Y"))
        long_end = b.selectbox("Longer maturity", mats, index=mats.index("10Y"))
        legs_ok = mats.index(short_end) < mats.index(long_end)
    if not legs_ok:
        st.warning("Pick maturities in increasing order (left < belly < right).")
    else:
        dv01_date = date_on_or_before(yields.index, end)
        dv01 = dv01_vector(yields.loc[dv01_date])
        if kind == "Butterfly":
            naive = neutral_butterfly(
                left_m, belly, right_m, -notional, dv01, name="Naive: 50/50 DV01-weighted"
            )
            neutral = neutral_butterfly(
                left_m, belly, right_m, -notional, dv01, L3, name="PC1/PC2-neutral"
            )
            target = "PC3"
        else:
            sign = 1 if kind == "Steepener" else -1  # flattener = short the shorter maturity
            naive = neutral_pair(
                short_end, long_end, sign * notional, dv01, name="Naive: DV01-neutral"
            )
            neutral = neutral_pair(
                short_end, long_end, sign * notional, dv01, L3, name="PC1-neutral"
            )
            target = "PC2"
        w = window(changes, start, end)
        S = scores(hp, w, L3.shape[1])
        rows = {}
        for t in (naive, neutral):
            pnl = trade_pnl(t, dv01, w)
            exp = factor_exposures(t, dv01, L3)
            rows[t.name] = {
                **{f"{m} notional": money(v) for m, v in t.notionals.items()},
                **{f"{m} DV01": money(v) for m, v in leg_dv01s(t, dv01).items()},
                "Net DV01": money(total_dv01(t, dv01)),
                **{f"Exposure {pc} ($/unit)": money(v) for pc, v in exp.items()},
                "Daily P&L std": money(pnl.std()),
                "Worst day": money(pnl.min()),
                f"corr(P&L, {target})": f"{pnl.corr(S[target]):.2f}",
            }
        st.dataframe(pd.DataFrame(rows), width="stretch")
        pn, pz = trade_pnl(naive, dv01, w), trade_pnl(neutral, dv01, w)
        fig = go.Figure()
        for i, (nm, p) in enumerate([(naive.name, pn), (neutral.name, pz)]):
            fig.add_scatter(
                x=p.index, y=p.rolling(63).std(), name=nm, line=dict(color=SERIES_COLORS[i])
            )
        st.plotly_chart(
            fig_layout(fig, "Risk over time: 3-month rolling std of daily P&L", "$ per day")
        )
        st.caption(
            f"DV01s from par yields on {dv01_date.date()} (end of the window), held fixed. "
            f"Loadings: covariance PCA on {win_label} "
            "(hedge ratios need loadings in bp, so this tab ignores the correlation toggle). "
            f"P&L = -sum(notional x DV01 x yield change) over {win_label}: first-order, "
            "no carry, roll-down or financing. This is a risk check, not a profit estimate."
        )

# ---------------------------------------------------------------------------
# 7. Rich / cheap
# ---------------------------------------------------------------------------
with tabs[6]:
    resid, z = get_rich_cheap(*S_KEY, k)
    d0 = resid.index[-1]
    st.caption(
        f"Model curve = window-average curve + projection of the day's curve onto "
        f"PC1-PC{k} (covariance PCA on {win_label}). Residual = actual - model. "
        "Positive = yield above model = CHEAP; negative = RICH. Always uses the "
        "covariance PCA (residuals are in bp). "
        f"z = residual vs. its last {CFG['relative_value']['zscore_lookback_days']} days."
    )
    r0, z0 = resid.loc[d0], z.loc[d0]
    fig = go.Figure(
        go.Bar(
            x=list(r0.index),
            y=r0.to_numpy(),
            marker_color=[CHEAP if v > 0 else RICH for v in r0],
            text=[f"{v:+.1f} bp<br>z {zz:+.1f}" for v, zz in zip(r0, z0, strict=True)],
            textposition="outside",
        )
    )
    st.plotly_chart(fig_layout(fig, f"Rich/cheap on {d0.date()}", "Actual - model (bp)"))
    m_pick = st.selectbox(
        "History for", list(resid.columns), index=list(resid.columns).index("10Y")
    )
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_scatter(
        x=resid.index, y=resid[m_pick], name="Residual (bp)", line=dict(color=SERIES_COLORS[0])
    )
    fig.add_scatter(
        x=z.index,
        y=z[m_pick],
        name="z-score",
        line=dict(color=SERIES_COLORS[1], width=1),
        secondary_y=True,
    )
    fig.update_yaxes(title="Residual (bp)", secondary_y=False)
    fig.update_yaxes(title="z-score", secondary_y=True, showgrid=False)
    st.plotly_chart(fig_layout(fig, f"{m_pick}: residual and z-score"))

    st.subheader("Mean-reversion backtest")
    st.warning(
        "**Research test, not a trading recommendation.** Rule: when |z| > 2, trade a "
        "PC1/PC2-neutral fly with that maturity as the belly (buy cheap, sell rich), exit at "
        "|z| < 0.5 or 20 days, costs 0.25 bp x leg DV01 at entry and exit. PCA is refit every "
        "21 days on the prior year only (no look-ahead). P&L ignores carry, roll-down and "
        "financing. **With the default settings (2021-now, 3 factors) it lost money after costs.**"
    )
    lev = st.toggle("Leverage limit (skip flies whose wings carry > 3x the belly's DV01)")
    try:
        trades, daily, split, summ = get_backtest(*S_KEY, k, lev)
    except ValueError as exc:
        st.info(
            f"Can't backtest this window: {exc} The backtest needs about 1.3 years of "
            "data before the window starts (2007-05 or later)."
        )
    else:
        fig = go.Figure()
        fig.add_vrect(
            x0=split,
            x1=daily.index[-1],
            fillcolor="#eeeeee",
            line_width=0,
            layer="below",
            annotation_text="Out-of-sample (last 30%)",
            annotation_position="top left",
        )
        for i, (col, nm) in enumerate([("gross", "Without costs"), ("net", "With costs")]):
            fig.add_scatter(
                x=daily.index,
                y=daily[col].cumsum(),
                name=nm,
                line=dict(color=SERIES_COLORS[i], width=2),
            )
        st.plotly_chart(fig_layout(fig, "Cumulative P&L ($10mm belly per trade)", "$"))
        out = summ.copy()
        out.index = [f"{p}, {c}" for p, c in out.index]
        st.dataframe(
            out.style.format(
                {
                    "trades": "{:.0f}",
                    "hit rate": "{:.1%}",
                    "avg P&L per trade ($)": "${:,.0f}",
                    "total P&L ($)": "${:,.0f}",
                    "Sharpe (annualized)": "{:.2f}",
                    "max drawdown ($)": "${:,.0f}",
                }
            ),
            width="stretch",
        )
        with st.expander(f"All {len(trades)} trades"):
            st.dataframe(trades.drop(columns=["legs"]), hide_index=True)

st.caption(
    f"Built {dt.date.today()} from cached FRED data. Ethan Qian-Tsuchida, Cornell "
    "University (Dyson '30), github.com/ethan-qt"
)
