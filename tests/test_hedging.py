"""Tests for factor-neutral hedge construction."""

import numpy as np
import pandas as pd
import pytest

from ycpca.bonds import dv01_per_dollar
from ycpca.hedging import (
    factor_exposures,
    neutral_butterfly,
    neutral_pair,
    total_dv01,
    trade_pnl,
)

MATS = ["2Y", "5Y", "10Y"]
YEARS = [2, 5, 10]


@pytest.fixture
def market():
    dv01 = pd.Series(dv01_per_dollar(np.array([0.04, 0.042, 0.045]), np.array(YEARS)), index=MATS)
    # Made-up but realistic loadings: level peaks in the belly, slope rises with maturity.
    L = pd.DataFrame(
        {"PC1": [0.60, 0.62, 0.50], "PC2": [-0.6, 0.1, 0.8], "PC3": [0.5, -0.8, 0.3]},
        index=MATS,
    )
    return dv01, L


def test_dv01_neutral_pair_has_zero_dv01_but_level_risk(market):
    dv01, L = market
    t = neutral_pair("2Y", "10Y", 10e6, dv01)
    assert abs(total_dv01(t, dv01)) < 1e-6
    # Loadings differ at 2Y and 10Y, so the DV01-neutral trade still has level exposure.
    assert abs(factor_exposures(t, dv01, L)["PC1"]) > 100


def test_level_neutral_pair(market):
    dv01, L = market
    t = neutral_pair("2Y", "10Y", 10e6, dv01, L, "PC1")
    e = factor_exposures(t, dv01, L)
    assert abs(e["PC1"]) < 1e-6
    assert e["PC2"] > 0  # long 2Y / short 10Y profits when the curve steepens (PC2 up)
    assert t.notionals["10Y"] < 0


def test_pc1_pc2_neutral_fly(market):
    dv01, L = market
    t = neutral_butterfly("2Y", "5Y", "10Y", -10e6, dv01, L)
    e = factor_exposures(t, dv01, L)
    assert abs(e["PC1"]) < 1e-6 and abs(e["PC2"]) < 1e-6
    assert e["PC3"] != 0


def test_fifty_fifty_fly_is_dv01_neutral(market):
    dv01, _ = market
    t = neutral_butterfly("2Y", "5Y", "10Y", -10e6, dv01)
    assert abs(total_dv01(t, dv01)) < 1e-6


def test_pnl_sign_and_exposure_consistency(market):
    dv01, L = market
    t = neutral_pair("2Y", "10Y", 10e6, dv01, L, "PC1")
    # Move the curve by exactly +1 unit of PC2: P&L must equal the PC2 exposure.
    move = pd.DataFrame([L["PC2"].to_numpy()], columns=MATS)
    assert trade_pnl(t, dv01, move).iloc[0] == pytest.approx(factor_exposures(t, dv01, L)["PC2"])
    # A pure +1 unit PC1 move produces zero P&L for the level-neutral trade.
    move1 = pd.DataFrame([L["PC1"].to_numpy()], columns=MATS)
    assert abs(trade_pnl(t, dv01, move1).iloc[0]) < 1e-6
    # Long bond loses when yields rise.
    long_only = neutral_pair("2Y", "10Y", 10e6, dv01)
    long_only.notionals = {"2Y": 10e6}
    assert trade_pnl(long_only, dv01, pd.DataFrame([[1.0, 0, 0]], columns=MATS)).iloc[0] < 0
