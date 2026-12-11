"""Tests for rich/cheap residuals and the mean-reversion backtest."""

import numpy as np
import pandas as pd
import pytest

from ycpca.pca import fit_pca
from ycpca.relative_value import (
    backtest,
    level_residuals,
    residuals_from_fit,
    rolling_zscore,
    walk_forward,
)

MATS = ["3M", "6M", "1Y", "2Y", "3Y", "5Y", "7Y", "10Y", "20Y", "30Y"]


def shapes():
    x = np.log([0.25, 0.5, 1, 2, 3, 5, 7, 10, 20, 30])
    x = (x - x.mean()) / x.std()
    S = np.column_stack([np.ones(10), x, x**2 - (x**2).mean()])
    Q, _ = np.linalg.qr(S)  # orthonormal columns spanning flat / tilt / hump
    return Q


def make_curves(n=1200, noise_5y=0.0, seed=0):
    """Yield curves in percent built from 3 factors, plus optional mean-reverting 5Y noise."""
    rng = np.random.default_rng(seed)
    Q = shapes()
    f = np.cumsum(rng.normal(size=(n, 3)) * [6.0, 2.0, 1.0], axis=0)  # factor levels in bp
    curve_bp = 400 + f @ Q.T
    if noise_5y:
        ar = np.zeros(n)
        for t in range(1, n):  # AR(1): pulled back toward 0 by 15% per day
            ar[t] = 0.85 * ar[t - 1] + rng.normal(0, noise_5y)
        curve_bp[:, MATS.index("5Y")] += ar
    idx = pd.bdate_range("2015-01-01", periods=n)
    yields = pd.DataFrame(curve_bp / 100.0, index=idx, columns=MATS)
    return yields, (yields.diff() * 100).iloc[1:]


def test_residuals_zero_for_exact_three_factor_curves():
    Q = shapes()
    L = pd.DataFrame(Q, index=MATS, columns=["PC1", "PC2", "PC3"])
    yields, _ = make_curves(300)
    mean = yields.mean() * 100
    assert np.abs(level_residuals(yields, L, mean).to_numpy()).max() < 1e-9


def test_residuals_from_fitted_pca_are_zero_without_noise():
    yields, changes = make_curves(600)
    pca = fit_pca(changes)
    r = residuals_from_fit(yields, pca, changes.index)
    assert np.abs(r.to_numpy()).max() < 1e-6


def test_cheap_bond_has_positive_residual():
    Q = shapes()
    L = pd.DataFrame(Q, index=MATS, columns=["PC1", "PC2", "PC3"])
    yields, _ = make_curves(50)
    bumped = yields.copy()
    bumped["7Y"] += 0.10  # 7Y yield 10 bp too high -> cheap
    r = level_residuals(bumped, L, yields.mean() * 100)
    assert r["7Y"].iloc[-1] > 5


def test_rolling_zscore():
    r = pd.DataFrame({"5Y": [0.0, 0, 0, 0, 10]})
    z = rolling_zscore(r, 5)["5Y"]
    assert np.isnan(z.iloc[3])
    assert z.iloc[4] == pytest.approx((10 - 2) / np.std([0, 0, 0, 0, 10], ddof=1))


@pytest.fixture(scope="module")
def noisy():
    yields, changes = make_curves(1200, noise_5y=3.0, seed=3)
    wf = walk_forward(yields, changes, start=changes.index[400])
    return yields, changes, wf


def test_no_look_ahead(noisy):
    yields, changes, wf = noisy
    cut = changes.index[700]
    y2, c2 = yields.copy(), changes.copy()
    y2.loc[y2.index > cut] += 5.0  # wreck everything AFTER the cut date
    c2 = (y2.diff() * 100).iloc[1:]
    wf2 = walk_forward(y2, c2, start=changes.index[400])
    before = wf.z.index <= cut
    pd.testing.assert_frame_equal(wf.z[before], wf2.z[before])


def test_costs_reduce_pnl_and_strategy_finds_planted_signal(noisy):
    yields, changes, wf = noisy
    trades, daily = backtest(yields, changes, wf, cost_bp=0.25)
    assert len(trades) > 0
    assert (trades["costs"] > 0).all()
    assert daily["net"].sum() < daily["gross"].sum()
    assert daily["costs"].sum() == pytest.approx(trades["costs"].sum())
    # The 5Y really mean-reverts in this data, so trading it should make money before costs.
    assert trades.loc[trades.maturity == "5Y", "gross_pnl"].sum() > 0


def test_holding_rules(noisy):
    yields, changes, wf = noisy
    trades, _ = backtest(yields, changes, wf, max_hold=20)
    assert trades["days_held"].max() <= 20
    assert set(trades["exit_reason"]) <= {"z reverted", "max hold", "end of data"}
    assert not trades["maturity"].isin(["3M", "30Y"]).any()  # no neighbors on one side


def test_leverage_limit_skips_wild_flies(noisy):
    yields, changes, wf = noisy
    trades, daily = backtest(yields, changes, wf, max_wing_ratio=1.5)
    assert (trades["wing_dv01_ratio"] <= 1.5).all()
    all_trades, _ = backtest(yields, changes, wf)
    assert all_trades["wing_dv01_ratio"].max() >= trades["wing_dv01_ratio"].max()
