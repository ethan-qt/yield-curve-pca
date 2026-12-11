"""Principal Component Analysis (PCA) of daily yield-curve changes, written by hand with numpy.

Concept (plain language)
------------------------
Every day, 10 yields move (3M, 6M, ... 30Y). But they don't move independently: on most
days they all go up or down together, and on other days the short end and the long end
move in opposite directions. PCA finds a small number of "typical shapes" of curve moves
such that every day's move is (almost) a mix of those shapes:

    today's move  =  a1 * shape1  +  a2 * shape2  +  a3 * shape3  +  (small leftover)

  - The shapes are called LOADINGS (or eigenvectors, or principal components).
  - The amounts a1, a2, a3 for each day are called SCORES (or factor values).
  - The shapes are ordered by how much of the total day-to-day variation they explain.

For Treasury curves the first three shapes almost always look like:
  PC1 = LEVEL      (all maturities move the same direction, about the same amount)
  PC2 = SLOPE      (short end and long end move in opposite directions)
  PC3 = CURVATURE  (the middle "belly" moves against both ends)

The math, in plain text
-----------------------
    X  = T x N matrix of daily changes in bp (T days, N maturities)
    Xc = X minus each column's mean                        (demeaned)
    C  = (Xc^T Xc) / (T - 1)                               (N x N covariance matrix)
         (correlation version: divide each column of Xc by its std first)

    Solve  C v = lambda v   with np.linalg.eigh(C)
      eigh is for symmetric matrices (C is symmetric) and returns eigenvalues in
      ASCENDING order, so we reverse them to get the biggest first.
      lambda_k = variance of the data along shape k
      explained_ratio_k = lambda_k / sum(all lambdas)

    Scores:          S = Xc V                     (T x N)
    Reconstruction:  X_hat = S[:, :k] V[:, :k]^T + column means
    Residuals:       R = X - X_hat

Why it works: V is orthonormal (V^T V = I), so S V^T = Xc V V^T = Xc. Using all N
shapes rebuilds the data exactly; using only the first k gives the best possible
k-shape approximation (in the least-squares sense).

Signs: an eigenvector v and -v are equally valid, so numpy may return either. We fix a
sign convention (see `fix_signs`) so a positive score always means the same thing.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

FACTOR_NAMES = {"PC1": "Level", "PC2": "Slope", "PC3": "Curvature"}


@dataclass
class PCAResult:
    loadings: pd.DataFrame  # N x N: rows = maturities, columns = PC1..PCN (unit-length vectors)
    eigenvalues: pd.Series  # lambda_k, descending (bp^2 for covariance)
    explained_ratio: pd.Series  # lambda_k / sum(lambda)
    means: pd.Series  # column means of the fitting data (bp)
    scale: pd.Series  # 1 for covariance; column std for correlation
    matrix: str  # "covariance" or "correlation"
    maturities: list
    window_start: pd.Timestamp
    window_end: pd.Timestamp
    n_obs: int

    def summary(self) -> pd.DataFrame:
        """Eigenvalue, % explained and cumulative % for each PC."""
        return pd.DataFrame(
            {
                "eigenvalue": self.eigenvalues,
                "pct_explained": 100 * self.explained_ratio,
                "cumulative_pct": 100 * self.explained_ratio.cumsum(),
            }
        )


def covariance_matrix(Xc: np.ndarray) -> np.ndarray:
    """N x N covariance of an already-demeaned T x N array: (Xc^T Xc) / (T - 1)."""
    T = Xc.shape[0]
    return (Xc.T @ Xc) / (T - 1)


def _belly_index(maturities: list) -> int:
    """Position of the 5Y (the belly) if present, else the middle maturity."""
    return maturities.index("5Y") if "5Y" in maturities else len(maturities) // 2


def fix_signs(V: np.ndarray, maturities: list) -> np.ndarray:
    """Flip eigenvector signs so scores have a consistent meaning.

    PC1 (level):     sum of loadings > 0               -> positive score = yields rose overall
    PC2 (slope):     loading(longest) - loading(shortest) > 0
                                                       -> positive score = curve steepened
    PC3 (curvature): loading(5Y) - average(loading(shortest), loading(longest)) > 0
                                                       -> positive score = belly rose vs. wings
    Columns from PC4 on are left as numpy returned them (they're mostly noise).
    """
    V = V.copy()
    n = V.shape[1]
    if n >= 1 and V[:, 0].sum() < 0:
        V[:, 0] *= -1
    if n >= 2 and V[-1, 1] - V[0, 1] < 0:
        V[:, 1] *= -1
    if n >= 3:
        b = _belly_index(maturities)
        if V[b, 2] - 0.5 * (V[0, 2] + V[-1, 2]) < 0:
            V[:, 2] *= -1
    return V


def fit_pca(changes_df: pd.DataFrame, matrix: str = "covariance") -> PCAResult:
    """Fit PCA to a T x N DataFrame (rows = days, columns = maturities). Returns all N PCs."""
    if matrix not in ("covariance", "correlation"):
        raise ValueError("matrix must be 'covariance' or 'correlation'")
    df = changes_df.dropna()
    X = df.to_numpy(dtype=float)
    T, N = X.shape
    if T <= N:
        raise ValueError(f"Need more days than maturities (got T={T}, N={N}).")

    means = X.mean(axis=0)
    Xc = X - means  # demean: PCA is about variation around the average
    scale = Xc.std(axis=0, ddof=1) if matrix == "correlation" else np.ones(N)
    Xs = Xc / scale  # correlation = covariance of standardized columns

    C = covariance_matrix(Xs)  # N x N (columns = maturities), not T x T
    eigvals, eigvecs = np.linalg.eigh(C)  # ascending order
    order = np.argsort(eigvals)[::-1]  # reverse -> biggest variance first
    eigvals = np.clip(eigvals[order], 0.0, None)  # tiny negative round-off -> 0
    V = fix_signs(eigvecs[:, order], list(df.columns))

    pcs = [f"PC{k + 1}" for k in range(N)]
    mats = list(df.columns)
    return PCAResult(
        loadings=pd.DataFrame(V, index=mats, columns=pcs),
        eigenvalues=pd.Series(eigvals, index=pcs),
        explained_ratio=pd.Series(eigvals / eigvals.sum(), index=pcs),
        means=pd.Series(means, index=mats),
        scale=pd.Series(scale, index=mats),
        matrix=matrix,
        maturities=mats,
        window_start=df.index[0],
        window_end=df.index[-1],
        n_obs=T,
    )


def scores(result: PCAResult, changes_df: pd.DataFrame, k: int | None = None) -> pd.DataFrame:
    """Factor scores S = ((X - means) / scale) V for the first k PCs (all if k is None).

    Uses the means/scale from the FIT, so you can score days outside the fitting window.
    For the covariance version, scores are in bp: a PC1 score of +5 means the curve moved
    5 units along the level shape (a unit-length vector), roughly 5/sqrt(N) bp per maturity.
    """
    k = k or len(result.maturities)
    X = changes_df[result.maturities]
    Z = (X - result.means) / result.scale
    S = Z.to_numpy() @ result.loadings.iloc[:, :k].to_numpy()
    return pd.DataFrame(S, index=changes_df.index, columns=result.loadings.columns[:k])


def reconstruct(result: PCAResult, changes_df: pd.DataFrame, k: int = 3) -> pd.DataFrame:
    """Rebuild each day's move from the first k factors: X_hat = (S_k V_k^T) * scale + means."""
    S = scores(result, changes_df, k).to_numpy()
    Vk = result.loadings.iloc[:, :k].to_numpy()
    X_hat = (S @ Vk.T) * result.scale.to_numpy() + result.means.to_numpy()
    return pd.DataFrame(X_hat, index=changes_df.index, columns=result.maturities)


def residuals(result: PCAResult, changes_df: pd.DataFrame, k: int = 3) -> pd.DataFrame:
    """What the first k factors miss: R = X - X_hat (bp)."""
    return changes_df[result.maturities] - reconstruct(result, changes_df, k)


def window(df: pd.DataFrame, start=None, end=None) -> pd.DataFrame:
    """Rows of df between start and end (inclusive; None = open-ended)."""
    out = df
    if start is not None:
        out = out.loc[out.index >= pd.Timestamp(start)]
    if end is not None:
        out = out.loc[out.index <= pd.Timestamp(end)]
    return out


def abs_cosine(a, b) -> float:
    """|cos(angle)| between two vectors: 1 = same shape (ignoring sign), 0 = unrelated."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(abs(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b)))
