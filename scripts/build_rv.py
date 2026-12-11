"""Milestone 6: rich/cheap residuals and the mean-reversion backtest.

Writes:
    outputs/rich_cheap_today.png / .csv   residuals and z-scores on the latest date
    outputs/rv_backtest.png               cumulative P&L with and without costs
    outputs/rv_trades.csv                 every trade
    outputs/rv_summary.csv / rv_report.txt performance, in-sample vs out-of-sample
"""

from __future__ import annotations

import sys

import pandas as pd

from ycpca.config import OUTPUTS_DIR, load_config
from ycpca.data import DataError, load_processed
from ycpca.pca import fit_pca, window
from ycpca.plots import plot_rich_cheap_today, plot_rv_backtest
from ycpca.relative_value import (
    backtest,
    residuals_from_fit,
    rolling_zscore,
    split_performance,
    walk_forward,
)

IN_SAMPLE_SHARE = 0.70


def main() -> int:
    cfg = load_config()
    rv = cfg["relative_value"]
    try:
        yields, changes = load_processed()
    except DataError as exc:
        print(f"DATA ERROR: {exc}", file=sys.stderr)
        return 1
    start, end = cfg["pca"]["main_window"]
    main_changes = window(changes, start, end)

    # ---- Today's rich/cheap (descriptive; uses all data in the main window) --------
    pca = fit_pca(main_changes, "covariance")
    resid = residuals_from_fit(yields.loc[main_changes.index], pca, main_changes.index)
    z = rolling_zscore(resid, rv["zscore_lookback_days"])
    last = resid.index[-1]
    today = pd.DataFrame({"residual_bp": resid.loc[last], "z": z.loc[last]})
    today["view"] = ["cheap" if r > 0 else "rich" for r in today.residual_bp]
    OUTPUTS_DIR.mkdir(exist_ok=True)
    today.to_csv(OUTPUTS_DIR / "rich_cheap_today.csv", float_format="%.3f")
    resid.to_csv(OUTPUTS_DIR / "rich_cheap_history.csv", float_format="%.3f")
    plot_rich_cheap_today(
        resid.loc[last],
        z.loc[last],
        last.date(),
        f"fit {pca.window_start.date()} to {pca.window_end.date()}",
    )

    # ---- Backtest (walk-forward, no look-ahead) ------------------------------------
    wf = walk_forward(
        yields,
        changes,
        start,
        end,
        fit_days=cfg["rolling"]["window_days"],
        refit_every=cfg["rolling"]["step_days"],
        lookback=rv["zscore_lookback_days"],
    )
    common = dict(
        entry_z=rv["entry_z"],
        exit_z=rv["exit_z"],
        max_hold=20,
        cost_bp=rv["cost_bp_per_trade"],
        notional=cfg["hedging"]["default_notional"],
    )
    variants = {
        "A. spec rule as written": backtest(yields, changes, wf, **common),
        f"B. with leverage limit (wings <= {rv['max_wing_dv01_ratio']:g}x belly DV01)": backtest(
            yields, changes, wf, max_wing_ratio=rv["max_wing_dv01_ratio"], **common
        ),
    }
    first_daily = next(iter(variants.values()))[1]
    split = first_daily.index[int(len(first_daily) * IN_SAMPLE_SHARE)]
    summaries, sections = {}, []
    for name, (trades, daily) in variants.items():
        summary = split_performance(trades, daily, split)
        summaries[name] = summary
        tag = name[0]
        trades.to_csv(OUTPUTS_DIR / f"rv_trades_{tag}.csv", index=False, float_format="%.2f")
        by_mat = trades.groupby("maturity").agg(
            trades=("net_pnl", "size"),
            gross=("gross_pnl", "sum"),
            costs=("costs", "sum"),
            net=("net_pnl", "sum"),
            hit_rate_net=("net_pnl", lambda s: (s > 0).mean()),
            avg_days=("days_held", "mean"),
            max_wing_ratio=("wing_dv01_ratio", "max"),
        )
        fmt = summary.copy()
        for c in ("avg P&L per trade ($)", "total P&L ($)", "max drawdown ($)"):
            fmt[c] = fmt[c].map("{:,.0f}".format)
        fmt["hit rate"] = fmt["hit rate"].map("{:.1%}".format)
        fmt["Sharpe (annualized)"] = fmt["Sharpe (annualized)"].map("{:.2f}".format)
        fmt["trades"] = fmt["trades"].astype(int)
        worst = trades.nsmallest(3, "net_pnl")[
            ["maturity", "entry_date", "exit_date", "net_pnl", "wing_dv01_ratio"]
        ]
        # Costs scale linearly with the cost assumption, so the break-even cost is easy:
        breakeven = rv["cost_bp_per_trade"] * trades["gross_pnl"].sum() / trades["costs"].sum()
        sections.append(
            f"{name}  (signal-days skipped by the limit: {daily.attrs['skipped_signals']}; "
            f"break-even cost over the whole window: {breakeven:.3f} bp per leg per side)\n"
            + fmt.to_string()
            + "\n\nBy maturity:\n"
            + by_mat.round(2).to_string()
            + "\n\nExit reasons: "
            + trades["exit_reason"].value_counts().to_dict().__repr__()
            + "\nWorst 3 trades:\n"
            + worst.round(2).to_string(index=False)
        )
    pd.concat(summaries).to_csv(OUTPUTS_DIR / "rv_summary.csv", float_format="%.4f")
    plot_rv_backtest({n: v[1] for n, v in variants.items()}, split, summaries)

    with pd.option_context("display.width", 200, "display.max_columns", 20):
        text = "\n\n".join(
            [
                f"RICH/CHEAP ON {last.date()} (fit {pca.window_start.date()} to "
                f"{pca.window_end.date()}; positive = cheap)\n" + today.round(2).to_string(),
                f"BACKTEST {first_daily.index[0].date()} to {first_daily.index[-1].date()}; "
                "in-sample before "
                f"{split.date()}, out-of-sample from {split.date()}\n"
                f"Rule: enter |z| > {rv['entry_z']}, exit |z| < {rv['exit_z']} or 20 days; "
                f"PC1/PC2-neutral fly with neighbors as wings; $10mm belly; cost "
                f"{rv['cost_bp_per_trade']} bp x |leg DV01| per leg at entry and at exit.\n"
                + "Timing: signal at the close of day t-1 -> P&L from day t; PCA refit every "
                f"{cfg['rolling']['step_days']} days on the prior {cfg['rolling']['window_days']} "
                "days (walk-forward).",
                *sections,
            ]
        )
    (OUTPUTS_DIR / "rv_report.txt").write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
