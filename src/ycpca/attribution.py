"""Daily attribution: what did the yield curve do today, in plain words?

Concept (plain language)
------------------------
Traders describe a day's curve move with two words:
  - BULL or BEAR: did yields fall (bond prices up = "bull") or rise (prices down = "bear")?
  - STEEPENER or FLATTENER: did the gap between long and short yields widen or shrink?
So a "bear flattener" is a day when yields rose and the short end rose more than the long end
(the classic "the Fed is hiking" move).

For each day we compute two sets of numbers side by side:

1. Simple bp measures that anyone on a desk would recognize:
       level_bp     = average change across all maturities
       slope_bp     = change in (10Y - 2Y)                 (the 2s10s spread)
       curvature_bp = change in (2 x 5Y - 2Y - 10Y)        (the 2s5s10s butterfly)
                      positive = the 5Y rose relative to 2Y and 10Y

2. The PCA factor scores from Milestone 2 (PC1 level, PC2 slope, PC3 curvature).

and one quality number:
       r2_3factor = 1 - (sum of squared residuals) / (sum of squared demeaned changes)
                  = the share of the day's curve move that the 3 factors reproduce.
                  (1.0 = the 3 shapes explain the whole move.)

The label uses the simple bp measures (level_bp, slope_bp) because they're easy to verify
by eye. The PCA scores are reported next to them.

Labels (q = quiet threshold, 2 bp by default)
---------------------------------------------
    |level| < q and |slope| < q      -> "quiet"
    |slope| < q (level not quiet)    -> "parallel up" / "parallel down"
    |level| < q (slope not quiet)    -> "steepener" / "flattener"   (pure curve move, see DECISIONS)
    otherwise                        -> "bull|bear" + " " + "steepener|flattener"
    bull = level < 0 (yields fell), bear = level > 0 (yields rose)
    steepener = slope > 0, flattener = slope < 0
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ycpca.pca import PCAResult, reconstruct, scores


def label_move(level_bp: float, slope_bp: float, quiet: float = 2.0) -> str:
    """Curve-move label from the day's level and 2s10s changes (both in bp)."""
    level_quiet, slope_quiet = abs(level_bp) < quiet, abs(slope_bp) < quiet
    if level_quiet and slope_quiet:
        return "quiet"
    if slope_quiet:
        return "parallel up" if level_bp > 0 else "parallel down"
    shape = "steepener" if slope_bp > 0 else "flattener"
    if level_quiet:
        return shape
    return ("bear " if level_bp > 0 else "bull ") + shape


def compute_attribution(
    changes: pd.DataFrame, pca: PCAResult, k: int = 3, quiet: float = 2.0
) -> pd.DataFrame:
    """One row per day: bp measures, PCA scores, 3-factor R^2 and the label."""
    x = changes[pca.maturities]
    out = pd.DataFrame(index=changes.index)
    out["level_bp"] = x.mean(axis=1)
    out["slope_bp"] = x["10Y"] - x["2Y"]
    out["curvature_bp"] = 2 * x["5Y"] - x["2Y"] - x["10Y"]

    s = scores(pca, x, k)
    for col in s.columns:
        out[f"{col.lower()}_score"] = s[col]

    # Share of today's move (around the fit's average day) that k factors reproduce.
    resid = x - reconstruct(pca, x, k)
    total = ((x - pca.means) ** 2).sum(axis=1)
    out[f"r2_{k}factor"] = np.where(total > 0, 1 - (resid**2).sum(axis=1) / total, np.nan)

    out["label"] = [
        label_move(lv, sl, quiet) for lv, sl in zip(out.level_bp, out.slope_bp, strict=True)
    ]
    return out


def describe(date: pd.Timestamp, row: pd.Series, k: int = 3) -> str:
    """One plain-English sentence for one day of attribution."""
    lv, sl = row["level_bp"], row["slope_bp"]
    move = "rose" if lv > 0 else "fell"
    if abs(sl) < 0.5:
        curve = "2s10s was unchanged"
    else:
        curve = f"2s10s {'steepened' if sl > 0 else 'flattened'} {abs(sl):.0f} bp"
    r2 = row.get(f"r2_{k}factor", np.nan)
    r2_text = f" {k} factors explain {100 * r2:.0f}% of the move." if pd.notna(r2) else ""
    return (
        f"{date.date()}: {row['label']}. Yields {move} ~{abs(lv):.1f} bp on average; "
        f"{curve}.{r2_text}"
    )


def explain_day(date, attribution: pd.DataFrame, k: int = 3) -> dict:
    """Explain one date. If it isn't a trading day, use the most recent trading day before it.

    Returns a dict with the date used, the numbers, the label and a one-sentence summary.
    """
    requested = pd.Timestamp(date)
    idx = attribution.index
    if requested < idx[0]:
        raise KeyError(f"{requested.date()} is before the first available day {idx[0].date()}.")
    used = idx[idx.get_indexer([requested], method="pad")[0]]
    row = attribution.loc[used]
    result = {"date": used.date(), **row.to_dict(), "summary": describe(used, row, k)}
    if used != requested:
        result["note"] = (
            f"{requested.date()} is not a trading day in the data; showing {used.date()}."
        )
    return result
