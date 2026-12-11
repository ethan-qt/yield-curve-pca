"""Rolling-window PCA: how does the factor structure change over time?

Concept (plain language)
------------------------
Milestone 2 fitted ONE PCA per sample period. But markets change: when the Fed held rates at
zero (2009-2015), short-term yields barely moved, so the "level" shape looked different than in
2022 when the Fed was hiking fast. To see this evolve, we refit PCA on a sliding window:

    window 1 = days   1 .. 252   (about one trading year)
    window 2 = days  22 .. 273   (slide forward by 21 days, about one month)
    window 3 = days  43 .. 294
    ...

and record, for each window:
  - % of variance explained by PC1, PC2, PC3,
  - the loadings (shapes), with the same sign convention every time,
  - STABILITY: how similar each window's shape is to the previous window's,
        stability_k = |cosine similarity(v_k this window, v_k previous window)|
    1.0 = identical shape; much lower = the factor changed (or two factors swapped order).

Each window is labeled by its LAST day, so a value at date t only uses data up to t.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from ycpca.pca import abs_cosine, fit_pca


@dataclass
class RollingPCA:
    explained: pd.DataFrame  # index = window end date, columns PC1..PCk (ratios 0-1)
    loadings: dict  # "PC1" -> DataFrame (index = window end, columns = maturities)
    stability: pd.DataFrame  # index = window end, columns PC1..PCk (NaN for the first window)
    window_days: int
    step_days: int


def rolling_pca(
    changes: pd.DataFrame,
    window_days: int = 252,
    step_days: int = 21,
    k: int = 3,
    matrix: str = "covariance",
) -> RollingPCA:
    """Fit PCA on every `window_days` block of rows, stepping forward `step_days` rows."""
    changes = changes.dropna()
    if len(changes) < window_days:
        raise ValueError(f"Need at least {window_days} days, got {len(changes)}.")
    pcs = [f"PC{i + 1}" for i in range(k)]
    explained, stability = {}, {}
    loadings = {pc: {} for pc in pcs}
    prev = None
    # Window ends: last row of the first full window, then every step_days rows,
    # always including the most recent day.
    ends = list(range(window_days - 1, len(changes), step_days))
    if ends[-1] != len(changes) - 1:
        ends.append(len(changes) - 1)
    for end in ends:
        block = changes.iloc[end - window_days + 1 : end + 1]
        res = fit_pca(block, matrix)  # fit_pca applies the sign convention in every window
        t = block.index[-1]
        explained[t] = res.explained_ratio[pcs]
        for pc in pcs:
            loadings[pc][t] = res.loadings[pc]
        stability[t] = {
            pc: (abs_cosine(res.loadings[pc], prev.loadings[pc]) if prev is not None else None)
            for pc in pcs
        }
        prev = res
    return RollingPCA(
        explained=pd.DataFrame(explained).T,
        loadings={pc: pd.DataFrame(v).T for pc, v in loadings.items()},
        stability=pd.DataFrame(stability).T.astype(float),
        window_days=window_days,
        step_days=step_days,
    )
