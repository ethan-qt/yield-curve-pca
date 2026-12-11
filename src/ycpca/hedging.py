"""Factor-neutral hedging: size trades so they bet on ONE factor and not the others.

Concept (plain language)
------------------------
Say you think the 2s10s curve will steepen. You buy 2Y bonds and sell 10Y bonds. But how
many of each? If you get the ratio wrong, the trade also bets on the overall LEVEL of rates,
and a big rally or sell-off can swamp your curve view.

The textbook answer is "DV01-neutral": size the legs so a 1 bp move in ALL yields nets to
zero. But Milestone 2 showed that rates don't move in parallel: the PC1 (level) shape is
bigger at 2Y-7Y than at 10Y. So when the level factor moves, the 2Y moves more than the 10Y,
and a DV01-neutral steepener still has level exposure. The fix: size the legs so the
exposure to the PCA level factor is exactly zero.

The math, in plain text
-----------------------
    q_i      = notional of leg i in dollars (positive = long the bond, negative = short)
    DV01_i   = DV01 per $1 notional (from bonds.py)
    L[i, k]  = loading of maturity i on factor k (from pca.py)

    If factor k's score moves by s, maturity i's yield moves by L[i, k] * s bp,
    and leg i's P&L is  - q_i * DV01_i * L[i, k] * s   (minus: yields up = long bonds lose).
    So the portfolio's exposure to factor k (dollars per 1 unit of score) is
        E_k = - sum over i of ( q_i * DV01_i * L[i, k] )

    Two-leg trade, choose q_b so that E_k = 0:
        q_a * DV01_a * L[a, k] + q_b * DV01_b * L[b, k] = 0
        q_b = - q_a * DV01_a * L[a, k] / (DV01_b * L[b, k])
    (DV01-neutral is the same formula with every L = 1.)

    Three-leg butterfly, fix the belly q_m, solve a 2x2 system for the wings so E_1 = E_2 = 0:
        [ DV01_a*L[a,1]  DV01_b*L[b,1] ] [ q_a ]   [ -q_m*DV01_m*L[m,1] ]
        [ DV01_a*L[a,2]  DV01_b*L[b,2] ] [ q_b ] = [ -q_m*DV01_m*L[m,2] ]

Daily P&L of a trade (no carry or roll-down, see README limitations):
    PnL_t = - sum over i of ( q_i * DV01_i * change_i,t )      (change in bp)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class Trade:
    name: str
    notionals: dict  # maturity -> dollars (positive long, negative short)
    note: str = ""
    meta: dict = field(default_factory=dict)

    def legs(self) -> list:
        return list(self.notionals)


def factor_exposures(trade: Trade, dv01: pd.Series, loadings: pd.DataFrame) -> pd.Series:
    """E_k = -sum_i q_i * DV01_i * L[i, k], for every factor column in `loadings`."""
    q = pd.Series(trade.notionals, dtype=float)
    risk = q * dv01[q.index]  # dollars per bp for each leg (long = positive)
    return -(loadings.loc[q.index].mul(risk, axis=0)).sum()


def total_dv01(trade: Trade, dv01: pd.Series) -> float:
    """Net dollars per bp of a parallel move (positive = gains if all yields fall 1 bp)."""
    q = pd.Series(trade.notionals, dtype=float)
    return float((q * dv01[q.index]).sum())


def leg_dv01s(trade: Trade, dv01: pd.Series) -> pd.Series:
    q = pd.Series(trade.notionals, dtype=float)
    return q * dv01[q.index]


def neutral_pair(
    long_leg: str,
    short_leg: str,
    long_notional: float,
    dv01: pd.Series,
    loadings: pd.DataFrame | None = None,
    factor: str = "PC1",
    name: str | None = None,
) -> Trade:
    """Long `long_leg`, short `short_leg`, sized so the trade has zero exposure to `factor`.

    With loadings=None the weights are 1 for both legs, i.e. plain DV01-neutral.
    """
    la = 1.0 if loadings is None else loadings.at[long_leg, factor]
    lb = 1.0 if loadings is None else loadings.at[short_leg, factor]
    q_short = -long_notional * dv01[long_leg] * la / (dv01[short_leg] * lb)
    kind = "DV01-neutral" if loadings is None else f"{factor}-neutral"
    return Trade(
        name or f"{kind} {long_leg}/{short_leg}",
        {long_leg: long_notional, short_leg: q_short},
        note=kind,
    )


def neutral_butterfly(
    left: str,
    belly: str,
    right: str,
    belly_notional: float,
    dv01: pd.Series,
    loadings: pd.DataFrame | None = None,
    factors=("PC1", "PC2"),
    name: str | None = None,
) -> Trade:
    """Fix the belly notional; solve for the wings so exposure to both `factors` is zero.

    With loadings=None this is the classic "50/50 DV01-weighted" fly: each wing carries half
    the belly's DV01 (opposite sign), so the fly is DV01-neutral.
    """
    if loadings is None:
        half = -belly_notional * dv01[belly] / 2
        notionals = {left: half / dv01[left], belly: belly_notional, right: half / dv01[right]}
        kind = "50/50 DV01-neutral"
    else:
        f1, f2 = factors
        A = np.array(
            [
                [dv01[left] * loadings.at[left, f1], dv01[right] * loadings.at[right, f1]],
                [dv01[left] * loadings.at[left, f2], dv01[right] * loadings.at[right, f2]],
            ]
        )
        b = (
            -belly_notional
            * dv01[belly]
            * np.array([loadings.at[belly, f1], loadings.at[belly, f2]])
        )
        q_left, q_right = np.linalg.solve(A, b)
        notionals = {left: q_left, belly: belly_notional, right: q_right}
        kind = f"{f1}/{f2}-neutral"
    return Trade(name or f"{kind} {left}/{belly}/{right} fly", notionals, note=kind)


def trade_pnl(trade: Trade, dv01: pd.Series, changes_bp: pd.DataFrame) -> pd.Series:
    """Daily P&L in dollars: -sum_i q_i * DV01_i * change_i (bp). DV01s held constant."""
    risk = leg_dv01s(trade, dv01)
    return -(changes_bp[risk.index] * risk).sum(axis=1).rename(trade.name)
