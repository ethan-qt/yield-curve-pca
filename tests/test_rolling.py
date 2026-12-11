"""Tests for rolling PCA on synthetic data with a known, then changed, factor structure."""

import numpy as np
import pandas as pd
import pytest

from ycpca.rolling import rolling_pca

MATS = ["3M", "6M", "1Y", "2Y", "3Y", "5Y", "7Y", "10Y", "20Y", "30Y"]


def make_data(n, level_var, seed):
    rng = np.random.default_rng(seed)
    x = np.linspace(-1, 1, 10)
    shapes = np.column_stack([np.ones(10), x, -(x**2) + (x**2).mean()])
    shapes /= np.linalg.norm(shapes, axis=0)
    f = rng.normal(size=(n, 3)) * np.sqrt([level_var, 10.0, 1.0])
    return f @ shapes.T + rng.normal(0, 0.05, (n, 10))


@pytest.fixture(scope="module")
def regime_change():
    # First 600 days: level dominates (var 100). Last 600: level much weaker (var 20).
    X = np.vstack([make_data(600, 100.0, 1), make_data(600, 20.0, 2)])
    return pd.DataFrame(X, columns=MATS, index=pd.bdate_range("2010-01-04", periods=1200))


def test_window_count_and_dates(regime_change):
    r = rolling_pca(regime_change, window_days=252, step_days=21)
    expected = len(range(251, 1200, 21)) + 1  # +1: the latest day is always included
    assert len(r.explained) == expected
    assert r.explained.index[0] == regime_change.index[251]
    assert r.explained.index[-1] == regime_change.index[-1]
    assert r.stability["PC1"].isna().iloc[0]  # nothing to compare the first window with


def test_detects_regime_change(regime_change):
    r = rolling_pca(regime_change, 252, 21)
    early = r.explained["PC1"].iloc[0]
    late = r.explained["PC1"].iloc[-1]
    assert early == pytest.approx(100 / 111, abs=0.03)
    assert late == pytest.approx(20 / 31, abs=0.05)


def test_shapes_stable_and_signs_consistent(regime_change):
    r = rolling_pca(regime_change, 252, 21)
    assert r.stability["PC1"].min() > 0.99
    assert r.stability["PC2"].min() > 0.98
    assert (r.loadings["PC1"].sum(axis=1) > 0).all()
    assert (r.loadings["PC2"]["30Y"] > r.loadings["PC2"]["3M"]).all()
