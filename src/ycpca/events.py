"""Event analysis: which market events move which factor?

Concept (plain language)
------------------------
Some days are scheduled news days:
  - FOMC: the Fed announces its interest-rate decision (8 scheduled meetings a year).
  - CPI: the monthly inflation report (Bureau of Labor Statistics, 8:30 a.m. ET).
  - Jobs: the monthly Employment Situation report, a.k.a. "payrolls" (BLS, 8:30 a.m. ET).

Question: on those days, are the level / slope / curvature moves bigger than usual?

For each event type and each factor k:
    mean_abs_event = average of |score_k| on event days
    mean_abs_other = average of |score_k| on "quiet calendar" days
                     (days with NO FOMC, CPI or jobs release)
    ratio          = mean_abs_event / mean_abs_other
ratio = 1.5 means that factor moves 50% more than usual on that event's days.

Is the difference real or luck? Two checks:
  1. Welch t-test on |score| (event days vs other days). p < 0.05 is the usual bar.
  2. Bootstrap 95% interval for the ratio: resample the event days and the other days
     with replacement many times, recompute the ratio each time, take the 2.5th and
     97.5th percentiles. If the interval doesn't include 1.0, the effect is unlikely to be luck.
We run 9 tests per window (3 events x 3 factors), so a p-value just under 0.05 by itself is
weak evidence.

Only SCHEDULED FOMC decisions are used. Unscheduled moves (e.g. March 2020) were reactions to
crises and their announcement timing is irregular, so they're kept in the CSV but left out here.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from ycpca.config import EVENTS_DIR

EVENT_FILES = {"FOMC": "fomc_dates.csv", "CPI": "cpi_dates.csv", "Jobs": "jobs_dates.csv"}


def load_events(events_dir=EVENTS_DIR, types=("scheduled",)) -> dict[str, pd.DatetimeIndex]:
    """Event dates by name, keeping only rows whose `type` is in `types`."""
    out = {}
    for name, fname in EVENT_FILES.items():
        df = pd.read_csv(events_dir / fname, parse_dates=["date"])
        out[name] = pd.DatetimeIndex(df.loc[df["type"].isin(types), "date"]).sort_values()
    return out


def align(dates: pd.DatetimeIndex, trading_days: pd.DatetimeIndex):
    """Split event dates into (on a trading day in our data, not on one)."""
    on = dates[dates.isin(trading_days)]
    return on, dates[~dates.isin(trading_days)]


def _bootstrap_ratio_ci(a, b, n_boot, rng, level=0.95):
    """Percentile bootstrap interval for mean(a) / mean(b)."""
    ia = rng.integers(0, len(a), size=(n_boot, len(a)))
    ib = rng.integers(0, len(b), size=(n_boot, len(b)))
    ratios = a[ia].mean(axis=1) / b[ib].mean(axis=1)
    tail = (1 - level) / 2
    return np.quantile(ratios, [tail, 1 - tail])


def event_impact(
    scores: pd.DataFrame, events: dict, n_boot: int = 2000, seed: int = 0
) -> pd.DataFrame:
    """Compare |factor scores| on each event type's days with days that have no event.

    scores: DataFrame indexed by date, one column per factor (e.g. PC1, PC2, PC3).
    events: name -> DatetimeIndex of event dates.
    """
    rng = np.random.default_rng(seed)
    any_event = pd.DatetimeIndex([])
    for d in events.values():
        any_event = any_event.union(d)
    other_mask = ~scores.index.isin(any_event)
    rows = []
    for name, dates in events.items():
        on, _ = align(dates, scores.index)
        for factor in scores.columns:
            a = scores.loc[on, factor].abs().to_numpy()
            b = scores.loc[other_mask, factor].abs().to_numpy()
            if len(a) < 2:
                continue
            t, p = stats.ttest_ind(a, b, equal_var=False)
            lo, hi = _bootstrap_ratio_ci(a, b, n_boot, rng)
            rows.append(
                {
                    "event": name,
                    "factor": factor,
                    "n_event_days": len(a),
                    "n_other_days": len(b),
                    "mean_abs_event": a.mean(),
                    "mean_abs_other": b.mean(),
                    "ratio": a.mean() / b.mean(),
                    "ci_low": lo,
                    "ci_high": hi,
                    "t_stat": t,
                    "p_value": p,
                }
            )
    return pd.DataFrame(rows)
