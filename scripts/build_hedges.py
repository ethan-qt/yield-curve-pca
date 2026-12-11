"""Milestone 5: build the hedge trades, report their exposures, and backtest their RISK.

Trades (all sized off a $10mm leg from config hedging.default_notional):
    1. DV01-neutral 2s10s steepener      long 2Y, short 10Y, total DV01 = 0
    2. PC1-neutral 2s10s steepener       long 2Y, short 10Y, level exposure = 0
    3. PC1/PC2-neutral 2s5s10s fly       short 5Y belly, wings solved so level & slope = 0
    4. 50/50 DV01-neutral 2s5s10s fly    the usual "naive" fly, for comparison with 3
    5. PC1/PC2-neutral 3M/2Y/30Y fly     extra: wings/belly picked to match OUR PC3 shape

In-sample: loadings and DV01s from the main window (2021-now), P&L over the same window.
Out-of-sample: loadings fit on 2021-2023 only, DV01s at the end of 2023, P&L over 2024-now.
Zero-rate era: loadings, DV01s and P&L all from 2009-2015 (in-sample), where 2Y and 10Y level
loadings differed a lot, to show when DV01-neutral vs PC1-neutral really matters.

Writes outputs/hedge_trades.csv, outputs/hedge_risk.csv, outputs/hedge_report.txt,
outputs/hedge_comparison.png.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from ycpca.bonds import dv01_per_dollar
from ycpca.config import OUTPUTS_DIR, load_config
from ycpca.data import MATURITY_YEARS, DataError, load_processed
from ycpca.hedging import (
    factor_exposures,
    leg_dv01s,
    neutral_butterfly,
    neutral_pair,
    total_dv01,
    trade_pnl,
)
from ycpca.pca import fit_pca, scores, window
from ycpca.plots import plot_hedge_comparison

OOS_SPLIT = "2024-01-01"  # out-of-sample test starts here
ZIRP = ("2009-01-01", "2015-12-31")


def dv01_at(yields: pd.DataFrame, date) -> pd.Series:
    """DV01 per $1 notional for every maturity, using that day's par yields."""
    y = yields.loc[date] / 100.0  # percent -> decimal
    n = np.array([MATURITY_YEARS[m] for m in y.index])
    return pd.Series(dv01_per_dollar(y.to_numpy(), n), index=y.index)


def build_trades(dv01, L, notional):
    return [
        neutral_pair("2Y", "10Y", notional, dv01, name="1. DV01-neutral 2s10s steepener"),
        neutral_pair("2Y", "10Y", notional, dv01, L, "PC1", name="2. PC1-neutral 2s10s steepener"),
        neutral_butterfly(
            "2Y", "5Y", "10Y", -notional, dv01, L, name="3. PC1/PC2-neutral 2s5s10s fly"
        ),
        neutral_butterfly(
            "2Y", "5Y", "10Y", -notional, dv01, name="4. 50/50 DV01-neutral 2s5s10s fly"
        ),
        neutral_butterfly(
            "3M", "2Y", "30Y", -notional, dv01, L, name="5. PC1/PC2-neutral 3M/2Y/30Y fly"
        ),
    ]


TARGET = {
    "1": "PC2",
    "2": "PC2",
    "3": "PC3",
    "4": "PC3",
    "5": "PC3",
}  # the factor each trade is meant to bet on


def risk_table(trades, dv01, L, pca, changes) -> pd.DataFrame:
    S = scores(pca, changes, 3)
    rows = []
    for t in trades:
        pnl = trade_pnl(t, dv01, changes)
        e = factor_exposures(t, dv01, L)
        target = TARGET[t.name[0]]
        # Share of P&L variance coming from each factor alone: var(E_k * S_k) / var(PnL).
        share = {
            f"var share {k}": (e[k] ** 2 * S[k].var()) / pnl.var() for k in ("PC1", "PC2", "PC3")
        }
        rows.append(
            {
                "trade": t.name,
                "days": len(pnl),
                "daily P&L std ($)": pnl.std(),
                "worst day ($)": pnl.min(),
                "target factor": target,
                "corr(P&L, target score)": pnl.corr(S[target]),
                **share,
            }
        )
    return pd.DataFrame(rows).set_index("trade")


def main() -> int:
    cfg = load_config()
    try:
        yields, changes = load_processed()
    except DataError as exc:
        print(f"DATA ERROR: {exc}", file=sys.stderr)
        return 1
    notional = cfg["hedging"]["default_notional"]
    start, end = cfg["pca"]["main_window"]
    main_changes = window(changes, start, end)

    # ---- In-sample: main window --------------------------------------------
    pca = fit_pca(main_changes, cfg["pca"]["matrix"])
    L = pca.loadings.iloc[:, :3]
    asof = main_changes.index[-1]
    dv01 = dv01_at(yields, asof)
    trades = build_trades(dv01, L, notional)

    trade_rows = []
    for t in trades:
        e = factor_exposures(t, dv01, L)
        legs = leg_dv01s(t, dv01)
        for m, q in t.notionals.items():
            trade_rows.append(
                {
                    "trade": t.name,
                    "leg": m,
                    "notional ($)": q,
                    "leg DV01 ($/bp)": legs[m],
                    "yield (%)": yields.at[asof, m],
                }
            )
        trade_rows.append(
            {
                "trade": t.name,
                "leg": "TOTAL",
                "leg DV01 ($/bp)": total_dv01(t, dv01),
                **{f"E_{k} ($/unit)": e[k] for k in ("PC1", "PC2", "PC3")},
            }
        )
    trade_df = pd.DataFrame(trade_rows)

    risk_in = risk_table(trades, dv01, L, pca, main_changes)

    # ---- Out-of-sample: fit on 2021-2023, test on 2024-now -----------------
    fit_part = window(main_changes, start, pd.Timestamp(OOS_SPLIT) - pd.Timedelta(days=1))
    test_part = window(main_changes, OOS_SPLIT, None)
    pca_oos = fit_pca(fit_part, cfg["pca"]["matrix"])
    dv01_oos = dv01_at(yields, fit_part.index[-1])
    trades_oos = build_trades(dv01_oos, pca_oos.loadings.iloc[:, :3], notional)
    risk_oos = risk_table(trades_oos, dv01_oos, pca_oos.loadings.iloc[:, :3], pca_oos, test_part)

    # ---- Zero-rate era (in-sample) ------------------------------------------
    zirp = window(changes, *ZIRP)
    pca_z = fit_pca(zirp, cfg["pca"]["matrix"])
    dv01_z = dv01_at(yields, zirp.index[-1])
    L_z = pca_z.loadings.iloc[:, :3]
    trades_z = build_trades(dv01_z, L_z, notional)
    risk_z = risk_table(trades_z, dv01_z, L_z, pca_z, zirp)
    exp_z = (
        pd.DataFrame([factor_exposures(t, dv01_z, L_z) for t in trades_z], index=risk_z.index)
        .add_prefix("E_")
        .add_suffix(" ($/unit)")
    )

    OUTPUTS_DIR.mkdir(exist_ok=True)
    trade_df.to_csv(OUTPUTS_DIR / "hedge_trades.csv", index=False, float_format="%.2f")
    pd.concat(
        {
            "in-sample 2021-now": risk_in,
            "out-of-sample 2024-now": risk_oos,
            "zero-rate era 2009-2015": risk_z,
        }
    ).to_csv(OUTPUTS_DIR / "hedge_risk.csv", float_format="%.4f")

    S = scores(pca, main_changes, 3)
    pnls = {t.name: trade_pnl(t, dv01, main_changes) for t in trades}
    periods = {
        "2021-now (in-sample)": risk_in,
        f"{test_part.index[0].year}-now (out-of-sample)": risk_oos,
        "2009-2015 zero rates (in-sample)": risk_z,
    }
    plot_hedge_comparison(periods, pnls, S)

    def num(spec):
        return lambda v: "" if pd.isna(v) else format(v, spec)

    fmt = {c: num(",.0f") for c in trade_df.columns if "$" in c}
    fmt["yield (%)"] = num(".2f")
    with pd.option_context("display.width", 220, "display.max_columns", 20):
        text = "\n\n".join(
            [
                f"TRADES (DV01s at {asof.date()} par yields; loadings fit on "
                f"{pca.window_start.date()} to {pca.window_end.date()})\n"
                "E_k = dollars gained per +1 unit of factor k's score. "
                f"1 unit of score: PC1 std {S['PC1'].std():.1f}, PC2 std {S['PC2'].std():.1f}, "
                f"PC3 std {S['PC3'].std():.1f} units/day.\n"
                + trade_df.to_string(index=False, formatters=fmt, na_rep=""),
                f"RISK, IN-SAMPLE ({main_changes.index[0].date()} to {asof.date()})\n"
                + risk_in.round(3).to_string(),
                f"RISK, OUT-OF-SAMPLE (hedges built with {fit_part.index[0].date()} to "
                f"{fit_part.index[-1].date()} loadings and DV01s; P&L {test_part.index[0].date()} "
                f"to {test_part.index[-1].date()})\n" + risk_oos.round(3).to_string(),
                f"RISK, ZERO-RATE ERA ({zirp.index[0].date()} to {zirp.index[-1].date()}; loadings "
                "and DV01s from the same period)\n"
                + pd.concat([risk_z, exp_z], axis=1).round(3).to_string(),
            ]
        )
    (OUTPUTS_DIR / "hedge_report.txt").write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
