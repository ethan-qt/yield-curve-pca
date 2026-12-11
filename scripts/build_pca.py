"""Milestone 2: fit PCA on the main window, draw charts, and run the three comparisons.

Writes:
    outputs/pca_summary.csv          eigenvalues, % explained, cumulative % (main window)
    outputs/loadings.csv             PC1..PC3 loadings (main window)
    outputs/loadings.png             level / slope / curvature shapes (main window)
    outputs/explained_variance.png
    outputs/loadings_by_window.png   full sample vs. recent vs. ZIRP
    outputs/pca_comparisons.txt      the three comparison tables
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from ycpca.config import OUTPUTS_DIR, load_config
from ycpca.data import DataError, load_processed
from ycpca.pca import abs_cosine, fit_pca, scores, window
from ycpca.plots import plot_explained_variance, plot_loadings, plot_loadings_by_window

ZIRP = ("2009-01-01", "2015-12-31")


def pct_row(res, k=3) -> dict:
    r = 100 * res.explained_ratio
    row = {f"PC{i + 1} %": round(r.iloc[i], 1) for i in range(k)}
    row["PC1-3 cum %"] = round(r.iloc[:k].sum(), 1)
    return row


def compare_cov_corr(changes: pd.DataFrame) -> pd.DataFrame:
    cov, corr = fit_pca(changes, "covariance"), fit_pca(changes, "correlation")
    rows = {"covariance": pct_row(cov), "correlation": pct_row(corr)}
    out = pd.DataFrame(rows).T
    for k in range(3):
        pc = f"PC{k + 1}"
        out[f"{pc} shape match"] = round(abs_cosine(cov.loadings[pc], corr.loadings[pc]), 3)
    out.loc["covariance", [c for c in out.columns if "match" in c]] = np.nan
    return out


def compare_changes_levels(yields_pct: pd.DataFrame, changes: pd.DataFrame) -> pd.DataFrame:
    """Why PCA on LEVELS misleads: its PC1 is mostly the slow multi-year drift in rates."""
    levels_bp = yields_pct * 100
    rows = {}
    for name, df in (("changes", changes), ("levels", levels_bp)):
        res = fit_pca(df)
        s1 = scores(res, df, 1)["PC1"]
        avg_level = yields_pct.loc[df.index].mean(axis=1)
        rows[name] = {
            **pct_row(res),
            # Near 1 = today's score is basically yesterday's (slow trend, not daily news).
            "PC1 score lag-1 autocorr": round(s1.autocorr(lag=1), 3),
            # How closely PC1 tracks the average yield LEVEL across maturities.
            "corr(PC1 score, avg yield level)": round(s1.corr(avg_level), 3),
            "_res": res,
        }
    for k in range(3):
        pc = f"PC{k + 1}"
        rows["levels"][f"{pc} shape match vs changes"] = round(
            abs_cosine(rows["levels"]["_res"].loadings[pc], rows["changes"]["_res"].loadings[pc]), 3
        )
    for r in rows.values():
        r.pop("_res")
    return pd.DataFrame(rows).T


def compare_windows(changes: pd.DataFrame, main_start) -> tuple[pd.DataFrame, dict]:
    windows = {
        f"full ({changes.index[0].year}-now)": (None, None),
        f"recent ({pd.Timestamp(main_start).year}-now)": (main_start, None),
        "ZIRP (2009-2015)": ZIRP,
    }
    results = {name: fit_pca(window(changes, *w)) for name, w in windows.items()}
    full = next(iter(results.values()))
    rows = {}
    for name, res in results.items():
        sub = window(changes, *windows[name])
        rows[name] = {
            "days": res.n_obs,
            **pct_row(res),
            # Typical daily move size: square root of the average variance across maturities.
            "avg daily std (bp)": round(
                float(np.sqrt(res.eigenvalues.sum() / len(sub.columns))), 2
            ),
            **{
                f"PC{k + 1} shape match vs full": round(
                    abs_cosine(res.loadings[f"PC{k + 1}"], full.loadings[f"PC{k + 1}"]), 3
                )
                for k in range(3)
            },
        }
    return pd.DataFrame(rows).T.astype({"days": int}), results


def main() -> int:
    cfg = load_config()
    try:
        yields, changes = load_processed()
    except DataError as exc:
        print(f"DATA ERROR: {exc}", file=sys.stderr)
        return 1
    start, end = cfg["pca"]["main_window"]
    main_changes = window(changes, start, end)
    res = fit_pca(main_changes, cfg["pca"]["matrix"])

    OUTPUTS_DIR.mkdir(exist_ok=True)
    summary = res.summary()
    summary.to_csv(OUTPUTS_DIR / "pca_summary.csv", float_format="%.4f")
    res.loadings.iloc[:, :3].to_csv(OUTPUTS_DIR / "loadings.csv", float_format="%.4f")
    plot_loadings(res, k=cfg["pca"]["n_factors"])
    plot_explained_variance(res)

    t1 = compare_cov_corr(main_changes)
    t2 = compare_changes_levels(yields, changes)
    t3, window_results = compare_windows(changes, start)
    plot_loadings_by_window(window_results)

    with pd.option_context("display.width", 200, "display.max_columns", 20):
        text = "\n\n".join(
            [
                f"PCA SUMMARY, main window {res.window_start.date()} to {res.window_end.date()} "
                f"({res.n_obs} days, {res.matrix})\n{summary.round(3).to_string()}",
                f"Loadings PC1-3 (main window)\n{res.loadings.iloc[:, :3].round(3).T.to_string()}",
                "COMPARISON 1: covariance vs correlation matrix (main window)\n"
                "'shape match' = |cosine similarity| of loadings with the covariance version "
                f"(1 = identical shape)\n{t1.to_string()}",
                f"COMPARISON 2: daily CHANGES vs yield LEVELS (full sample)\n{t2.to_string()}",
                f"COMPARISON 3: sample windows (daily changes, covariance)\n{t3.to_string()}",
            ]
        )
    (OUTPUTS_DIR / "pca_comparisons.txt").write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
