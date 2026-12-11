"""Tests for par-bond duration and DV01."""

import numpy as np
import pytest

from ycpca.bonds import (
    dv01_brute_force,
    dv01_per_100,
    modified_duration_par,
    position_dv01,
    price,
)


@pytest.mark.parametrize("y", [0.001, 0.01, 0.045, 0.08])
@pytest.mark.parametrize("n", [0.25, 0.5, 1, 2, 5, 10, 30])
def test_formula_matches_repricing(y, n):
    assert dv01_per_100(y, n) == pytest.approx(dv01_brute_force(y, n), rel=1e-5)


def test_par_bond_prices_at_100():
    for y, n in [(0.045, 10), (0.02, 2), (0.06, 30)]:
        assert price(y, y, n) == pytest.approx(100.0)


def test_price_matches_explicit_cash_flows():
    # 5-year, 4% coupon, 5% yield: sum up all 10 semiannual cash flows by hand.
    c, y, n, f = 0.04, 0.05, 5, 2
    flows = [100 * c / f] * (n * f)
    flows[-1] += 100
    pv = sum(cf / (1 + y / f) ** (k + 1) for k, cf in enumerate(flows))
    assert price(c, y, n, f) == pytest.approx(pv)


def test_zero_yield_limit():
    assert modified_duration_par(0.0, 7) == pytest.approx(7.0)
    assert modified_duration_par(1e-6, 7) == pytest.approx(7.0, rel=1e-4)
    assert np.isfinite(dv01_per_100(0.0, 30))


def test_longer_bonds_have_more_risk():
    assert dv01_per_100(0.045, 30) > dv01_per_100(0.045, 10) > dv01_per_100(0.045, 2)


def test_known_value_and_position_scaling():
    # A 10Y par bond at 4% has D_mod = (1/0.04)(1 - 1.02^-20) = 8.1757
    assert modified_duration_par(0.04, 10) == pytest.approx(8.1757, abs=1e-4)
    # $10mm face -> DV01 = 10,000,000 / 100 * 0.081757 = $8,175.7 per bp
    assert position_dv01(10_000_000, 0.04, 10) == pytest.approx(8175.7, abs=0.1)
