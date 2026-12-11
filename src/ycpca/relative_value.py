"""Relative value: which maturities look rich or cheap versus the 3-factor model?

Concept (plain language)
------------------------
Milestone 2 showed that 3 shapes (level, slope, curvature) explain about 96% of how the curve
MOVES. If that's true, the curve's SHAPE on any day should also be close to "average curve +
some mix of the 3 shapes". When one maturity sits well above or below that smooth
3-factor curve, it looks out of line:
    actual yield ABOVE the model -> the bond is CHEAP (it pays more than it "should")
    actual yield BELOW the model -> the bond is RICH  (it pays less than it "should")
A relative-value trader bets these gaps close: buy the cheap bond, hedge out level and slope
with its neighbors, and wait.

The math, in plain text (all in bp)
-----------------------------------
    PCA fitted on daily CHANGES gives loadings V3 = first 3 columns of V   (N x 3)
    y_t        = today's yield curve in bp (N numbers)
    m          = average curve over the fitting window (N numbers)
    model_t    = m + V3 V3^T (y_t - m)        project today's deviation onto the 3 shapes
    residual_t = y_t - model_t                 positive = cheap, negative = rich
    z_t        = (residual_t - rolling mean) / rolling std     (60-day lookback)

V3 V3^T is the "projection matrix": it keeps the part of a vector that can be written as a
mix of the 3 shapes and drops the rest.

Backtest without look-ahead
---------------------------
On day t we may only use information available at the close of day t-1. So:
  - PCA is refit every 21 days on the 252 days of changes ending BEFORE the refit day
    (walk-forward). The average curve m comes from the same 252 days.
  - z-scores for day t-1 use residuals up to and including t-1.
  - A trade decided at the close of t-1 is entered at t-1's yields, so its first P&L is the
    yield change on day t.

Trade rule (one position per maturity at a time):
    enter when |z| > entry_z: long the belly if cheap (z > 0), short it if rich (z < 0),
          with PC1/PC2-neutral wings at the two neighboring maturities (hedging.py)
    exit  when |z| < exit_z, or after max_hold trading days
    costs: cost_bp x |leg DV01| for each leg, at entry and again at exit
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ycpca.bonds import dv01_per_dollar
from ycpca.data import MATURITY_YEARS
from ycpca.hedging import leg_dv01s, neutral_butterfly
from ycpca.pca import PCAResult, fit_pca

# ---------------------------------------------------------------------------
# Residuals and z-scores
# ---------------------------------------------------------------------------


def level_residuals(
    yields_pct: pd.DataFrame, loadings: pd.DataFrame, mean_levels_bp: pd.Series, k: int = 3
) -> pd.DataFrame:
    """residual = y - (m + Vk Vk^T (y - m)), everything in bp. Positive = cheap."""
    mats = list(loadings.index)
    y = yields_pct[mats] * 100.0  # percent -> bp
    Vk = loadings.iloc[:, :k].to_numpy()
    dev = (y - mean_levels_bp[mats]).to_numpy()
    model = mean_levels_bp[mats].to_numpy() + dev @ Vk @ Vk.T
    return pd.DataFrame(y.to_numpy() - model, index=y.index, columns=mats)


def residuals_from_fit(yields_pct, pca: PCAResult, fit_index, k: int = 3) -> pd.DataFrame:
    """Residuals using a fit's loadings and the average curve over the fit's own dates."""
    if pca.matrix != "covariance":
        raise ValueError("Rich/cheap projection assumes the covariance PCA (bp units).")
    mean_levels = yields_pct.loc[fit_index, pca.maturities].mean() * 100.0
    return level_residuals(yields_pct, pca.loadings, mean_levels, k)


def rolling_zscore(resid: pd.DataFrame, lookback: int = 60) -> pd.DataFrame:
    """z_t = (r_t - mean(r over last `lookback` days incl. t)) / std(same window)."""
    roll = resid.rolling(lookback, min_periods=lookback)
    return (resid - roll.mean()) / roll.std()


@dataclass
class WalkForward:
    z: pd.DataFrame  # z-score on each day, computed with data up to that day only
    resid: pd.DataFrame  # residual on each day (bp), from the fit in force that day
    fit_id: pd.Series  # which fit was in force on each day
    fits: dict  # fit_id -> PCAResult


def walk_forward(
    yields_pct: pd.DataFrame,
    changes_bp: pd.DataFrame,
    start,
    end=None,
    fit_days: int = 252,
    refit_every: int = 21,
    lookback: int = 60,
    k: int = 3,
) -> WalkForward:
    """Residuals and z-scores for every day in [start, end] with NO look-ahead.

    Each block of `refit_every` days uses a PCA fitted on the `fit_days` changes that end
    the day BEFORE the block starts. Within a block, the z-score on day t is computed from
    that fit's residuals over the `lookback` days ending at t.
    """
    days = changes_bp.loc[pd.Timestamp(start) : (pd.Timestamp(end) if end else None)].index
    all_days = changes_bp.index
    z_parts, r_parts, ids, fits = [], [], [], {}
    for b in range(0, len(days), refit_every):
        block = days[b : b + refit_every]
        first = all_days.get_loc(block[0])
        if first < fit_days + lookback:
            raise ValueError("Not enough history before `start` for the first fit + lookback.")
        fit_idx = all_days[first - fit_days : first]  # ends the day before the block
        pca = fit_pca(changes_bp.loc[fit_idx])
        fits[b] = pca
        # Residuals for the lookback history + the block, all with THIS fit.
        hist = all_days[first - lookback + 1 : first]
        span = hist.append(block)
        mean_levels = yields_pct.loc[fit_idx, pca.maturities].mean() * 100.0  # fit window only
        r = level_residuals(yields_pct.loc[span], pca.loadings, mean_levels, k)
        z = rolling_zscore(r, lookback)
        z_parts.append(z.loc[block])
        r_parts.append(r.loc[block])
        ids.append(pd.Series(b, index=block))
    return WalkForward(pd.concat(z_parts), pd.concat(r_parts), pd.concat(ids), fits)


# ---------------------------------------------------------------------------
# Backtest
# ---------------------------------------------------------------------------


def dv01_vector(yields_row_pct: pd.Series) -> pd.Series:
    n = np.array([MATURITY_YEARS[m] for m in yields_row_pct.index])
    return pd.Series(
        dv01_per_dollar(yields_row_pct.to_numpy() / 100.0, n), index=yields_row_pct.index
    )


def backtest(
    yields_pct: pd.DataFrame,
    changes_bp: pd.DataFrame,
    wf: WalkForward,
    entry_z: float = 2.0,
    exit_z: float = 0.5,
    max_hold: int = 20,
    cost_bp: float = 0.25,
    notional: float = 10_000_000,
    max_wing_ratio: float | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the mean-reversion rule. Returns (trades, daily) where daily has gross and net P&L.

    max_wing_ratio: optional leverage limit. Skip a signal if the wings' total |DV01| is more
    than this multiple of the belly's |DV01|. (A 50/50 fly has ratio 1.) Neighboring
    maturities with near-identical loadings can make the PC1/PC2-neutral wings explode
    (e.g. a $500mm+ 1Y wing against a $10mm 2Y belly); a real desk would never run that.

    Timing: decisions use z at the close of day t-1 (the previous row); P&L on day t uses the
    yield change on day t. Positions still open at the end are closed on the last day.
    """
    mats = list(wf.z.columns)
    bellies = mats[1:-1]  # need a neighbor on each side
    days = wf.z.index
    daily_gross = pd.Series(0.0, index=days)
    daily_cost = pd.Series(0.0, index=days)
    open_pos: dict[str, dict] = {}
    trades = []
    skipped = []

    def close(m, day, reason):
        pos = open_pos.pop(m)
        exit_cost = cost_bp * pos["abs_dv01"]
        daily_cost[day] += exit_cost
        trades.append(
            {
                "maturity": m,
                "direction": pos["direction"],
                "entry_date": pos["entry_date"],
                "exit_date": day,
                "days_held": pos["days"],
                "entry_z": pos["entry_z"],
                "exit_reason": reason,
                "gross_pnl": pos["pnl"],
                "costs": pos["entry_cost"] + exit_cost,
                "net_pnl": pos["pnl"] - pos["entry_cost"] - exit_cost,
                "wing_dv01_ratio": pos["wing_ratio"],
                "legs": {k: round(v) for k, v in pos["notionals"].items()},
            }
        )

    for i in range(1, len(days)):
        today = days[i]
        # 1) P&L on `today` for positions opened at or before the previous close.
        for pos in open_pos.values():
            chg = changes_bp.loc[today, list(pos["risk"].index)]
            pnl = -float((pos["risk"] * chg).sum())
            pos["pnl"] += pnl
            pos["days"] += 1
            daily_gross[today] += pnl
        # 2) Decisions at the close of `today`, using z up to `today` (for P&L from tomorrow).
        z_now = wf.z.loc[today]
        is_last = i == len(days) - 1
        closed_today = set()  # no re-entry on the day a position closes
        for m in list(open_pos):
            if is_last:
                reason = "end of data"
            elif abs(z_now[m]) < exit_z:
                reason = "z reverted"
            elif open_pos[m]["days"] >= max_hold:
                reason = "max hold"
            else:
                continue
            close(m, today, reason)
            closed_today.add(m)
        if is_last:
            break
        pca = wf.fits[wf.fit_id[today]]
        dv01 = dv01_vector(yields_pct.loc[today, mats])
        for m in bellies:
            zm = z_now[m]
            if m in open_pos or m in closed_today or not np.isfinite(zm) or abs(zm) <= entry_z:
                continue
            j = mats.index(m)
            direction = 1.0 if zm > 0 else -1.0  # cheap -> long belly
            trade = neutral_butterfly(
                mats[j - 1], m, mats[j + 1], direction * notional, dv01, pca.loadings
            )
            risk = leg_dv01s(trade, dv01)
            wing_ratio = float((risk.abs().sum() - abs(risk[m])) / abs(risk[m]))
            if max_wing_ratio is not None and wing_ratio > max_wing_ratio:
                skipped.append({"date": today, "maturity": m, "wing_ratio": wing_ratio})
                continue
            abs_dv01 = float(risk.abs().sum())
            entry_cost = cost_bp * abs_dv01
            daily_cost[today] += entry_cost
            open_pos[m] = {
                "direction": "long belly (cheap)" if direction > 0 else "short belly (rich)",
                "entry_date": today,
                "entry_z": zm,
                "risk": risk,
                "notionals": trade.notionals,
                "abs_dv01": abs_dv01,
                "wing_ratio": wing_ratio,
                "entry_cost": entry_cost,
                "pnl": 0.0,
                "days": 0,
            }
    daily = pd.DataFrame({"gross": daily_gross, "costs": daily_cost})
    daily["net"] = daily["gross"] - daily["costs"]
    daily.attrs["skipped_signals"] = len(skipped)
    return pd.DataFrame(trades), daily


def performance(trades: pd.DataFrame, daily_pnl: pd.Series, pnl_col: str) -> dict:
    """Trade count, hit rate, average and total P&L, annualized Sharpe and max drawdown."""
    cum = daily_pnl.cumsum()
    drawdown = cum - cum.cummax()
    std = daily_pnl.std()
    return {
        "trades": len(trades),
        "hit rate": float((trades[pnl_col] > 0).mean()) if len(trades) else np.nan,
        "avg P&L per trade ($)": float(trades[pnl_col].mean()) if len(trades) else np.nan,
        "total P&L ($)": float(daily_pnl.sum()),
        # Annualized Sharpe of daily P&L (no risk-free rate, P&L is already excess of funding).
        "Sharpe (annualized)": float(daily_pnl.mean() / std * np.sqrt(252)) if std > 0 else np.nan,
        "max drawdown ($)": float(drawdown.min()),
    }


def split_performance(trades, daily, split_date) -> pd.DataFrame:
    """Performance with and without costs, in-sample (before split) and out-of-sample (after).

    Trades are assigned by ENTRY date; daily P&L by date.
    """
    rows = {}
    for period, mask_d, mask_t in [
        ("in-sample", daily.index < split_date, trades["entry_date"] < split_date),
        ("out-of-sample", daily.index >= split_date, trades["entry_date"] >= split_date),
        ("whole window", np.ones(len(daily), bool), np.ones(len(trades), bool)),
    ]:
        for label, col, tcol in [
            ("without costs", "gross", "gross_pnl"),
            ("with costs", "net", "net_pnl"),
        ]:
            rows[(period, label)] = performance(trades[mask_t], daily.loc[mask_d, col], tcol)
    return pd.DataFrame(rows).T
