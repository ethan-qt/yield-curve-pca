"""Tests for the hand-written PCA, using synthetic data where we know the right answer."""

import numpy as np
import pandas as pd
import pytest
from sklearn.decomposition import PCA

from ycpca.pca import abs_cosine, covariance_matrix, fit_pca, reconstruct, residuals, scores

MATS = ["3M", "6M", "1Y", "2Y", "3Y", "5Y", "7Y", "10Y", "20Y", "30Y"]
N = len(MATS)


def true_shapes() -> np.ndarray:
    """Three orthonormal shapes over 10 maturities: flat, linear tilt, hump. Returns N x 3."""
    x = np.linspace(-1, 1, N)
    flat = np.ones(N)
    tilt = x - x.mean()  # rises with maturity, orthogonal to flat
    hump = -(x**2)  # peaks in the middle
    # Gram-Schmidt: remove the flat and tilt parts from the hump so all three are orthogonal.
    shapes = []
    for v in (flat, tilt, hump):
        for u in shapes:
            v = v - (v @ u) * u
        shapes.append(v / np.linalg.norm(v))
    return np.column_stack(shapes)


@pytest.fixture(scope="module")
def synthetic():
    rng = np.random.default_rng(0)
    T = 5000
    shapes = true_shapes()
    factor_scores = rng.normal(size=(T, 3)) * np.sqrt([100.0, 10.0, 1.0])
    noise = rng.normal(scale=0.05, size=(T, N))
    X = factor_scores @ shapes.T + noise
    df = pd.DataFrame(X, columns=MATS, index=pd.bdate_range("2000-01-03", periods=T))
    return df, shapes


def test_recovers_known_shapes_and_ratios(synthetic):
    df, shapes = synthetic
    res = fit_pca(df)
    for k in range(3):
        assert abs_cosine(res.loadings.iloc[:, k], shapes[:, k]) > 0.99
    expected = np.array([100, 10, 1]) / 111
    assert res.explained_ratio.iloc[:3].to_numpy() == pytest.approx(expected, abs=0.01)


def test_eigenvectors_orthonormal(synthetic):
    V = fit_pca(synthetic[0]).loadings.to_numpy()
    assert np.allclose(V.T @ V, np.eye(N), atol=1e-10)


def test_eigenvalues_sum_to_trace(synthetic):
    df = synthetic[0]
    res = fit_pca(df)
    C = np.cov(df.to_numpy(), rowvar=False)  # numpy's own N x N covariance
    assert C.shape == (N, N)
    assert res.eigenvalues.sum() == pytest.approx(np.trace(C))


def test_covariance_matrix_matches_numpy(synthetic):
    X = synthetic[0].to_numpy()
    Xc = X - X.mean(axis=0)
    assert np.allclose(covariance_matrix(Xc), np.cov(X, rowvar=False))


def test_matches_sklearn(synthetic):
    df = synthetic[0]
    res = fit_pca(df)
    sk = PCA().fit(df.to_numpy())
    assert res.explained_ratio.to_numpy() == pytest.approx(sk.explained_variance_ratio_, abs=1e-10)
    assert res.eigenvalues.to_numpy() == pytest.approx(sk.explained_variance_, rel=1e-8)
    # Loadings equal up to sign (only check the well-separated first 3).
    for k in range(3):
        assert abs_cosine(res.loadings.iloc[:, k], sk.components_[k]) == pytest.approx(1, abs=1e-8)


def test_correlation_matches_sklearn_on_standardized(synthetic):
    df = synthetic[0]
    res = fit_pca(df, matrix="correlation")
    Z = (df - df.mean()) / df.std(ddof=1)
    sk = PCA().fit(Z.to_numpy())
    assert res.explained_ratio.to_numpy() == pytest.approx(sk.explained_variance_ratio_, abs=1e-10)


def test_sign_conventions(synthetic):
    df = synthetic[0]
    # Flip the data's sign so numpy's raw eigenvectors would likely come out the other way too.
    for data in (df, -df):
        L = fit_pca(data).loadings
        assert L["PC1"].sum() > 0
        assert L.loc["30Y", "PC2"] - L.loc["3M", "PC2"] > 0
        assert L.loc["5Y", "PC3"] - 0.5 * (L.loc["3M", "PC3"] + L.loc["30Y", "PC3"]) > 0


def test_positive_scores_mean_what_we_say(synthetic):
    df = synthetic[0]
    res = fit_pca(df)
    up = pd.DataFrame([np.full(N, 10.0)], columns=MATS)  # all yields +10 bp
    steepen = pd.DataFrame([np.linspace(-5, 5, N)], columns=MATS)  # long end up, short end down
    assert scores(res, up + res.means.to_numpy(), 1).iloc[0, 0] > 0
    assert scores(res, steepen + res.means.to_numpy(), 2).iloc[0, 1] > 0


def test_full_reconstruction_is_exact(synthetic):
    df = synthetic[0]
    for matrix in ("covariance", "correlation"):
        res = fit_pca(df, matrix=matrix)
        assert np.allclose(reconstruct(res, df, k=N), df, atol=1e-9)
        assert np.abs(residuals(res, df, k=N).to_numpy()).max() < 1e-9


def test_three_factor_residuals_are_noise_sized(synthetic):
    df = synthetic[0]
    res = fit_pca(df)
    # The noise has std 0.05 in all 10 directions; 3 directions are absorbed by the factors,
    # so the leftover noise std is 0.05 * sqrt(7 / 10).
    expected = 0.05 * np.sqrt((N - 3) / N)
    assert residuals(res, df, k=3).to_numpy().std() == pytest.approx(expected, rel=0.05)


def test_score_variances_equal_eigenvalues(synthetic):
    df = synthetic[0]
    res = fit_pca(df)
    S = scores(res, df)
    assert S.var(ddof=1).to_numpy() == pytest.approx(res.eigenvalues.to_numpy(), rel=1e-8)
