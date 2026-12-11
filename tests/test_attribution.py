"""Tests for daily attribution and curve-move labels, using hand-made days."""

import numpy as np
import pandas as pd
import pytest

from ycpca.attribution import compute_attribution, explain_day, label_move
from ycpca.pca import fit_pca

MATS = ["3M", "6M", "1Y", "2Y", "3Y", "5Y", "7Y", "10Y", "20Y", "30Y"]
YEARS = np.array([0.25, 0.5, 1, 2, 3, 5, 7, 10, 20, 30])


@pytest.fixture(scope="module")
def pca():
    """PCA fitted on random curves built from level, slope and curvature shapes."""
    rng = np.random.default_rng(1)
    x = np.log(YEARS)
    shapes = np.column_stack([np.ones(10), x - x.mean(), -((x - x.mean()) ** 2)])
    X = rng.normal(size=(3000, 3)) * [6.0, 2.0, 1.0] @ shapes.T + rng.normal(0, 0.1, (3000, 10))
    return fit_pca(pd.DataFrame(X, columns=MATS))


def curve(two_year: float, ten_year: float) -> list:
    """A day's move: flat at `two_year` up to 2Y, flat at `ten_year` from 10Y, linear between."""
    return list(np.interp(YEARS, [2, 10], [two_year, ten_year]))


def day(values, date="2024-03-01") -> pd.DataFrame:
    return pd.DataFrame([values], columns=MATS, index=[pd.Timestamp(date)])


@pytest.mark.parametrize(
    "values, expected",
    [
        ([10.0] * 10, "parallel up"),
        ([-10.0] * 10, "parallel down"),
        (curve(10, 2), "bear flattener"),  # front end up a lot, long end up a little
        (curve(2, 10), "bear steepener"),
        (curve(-10, -2), "bull steepener"),  # front end down a lot (Fed cut priced in)
        (curve(-2, -10), "bull flattener"),
        ([0.5] * 10, "quiet"),
        (curve(-5, 5), "steepener"),  # pure twist: average ~0, slope +10
    ],
)
def test_labels(pca, values, expected):
    attr = compute_attribution(day(values), pca)
    assert attr["label"].iloc[0] == expected


def test_bp_measures(pca):
    v = [0, 0, 0, 2.0, 0, 7.0, 0, 3.0, 0, 0]
    a = compute_attribution(day(v), pca).iloc[0]
    assert a["level_bp"] == pytest.approx(1.2)
    assert a["slope_bp"] == pytest.approx(1.0)  # 10Y - 2Y = 3 - 2
    assert a["curvature_bp"] == pytest.approx(9.0)  # 2*7 - 2 - 3


def test_label_thresholds():
    assert label_move(1.99, 1.99) == "quiet"
    assert label_move(2.0, 1.0) == "parallel up"
    assert label_move(-3.0, -3.0) == "bull flattener"


def test_r2_is_one_for_exact_three_factor_move(pca):
    L = pca.loadings.iloc[:, :3].to_numpy()
    move = pca.means.to_numpy() + L @ np.array([12.0, -4.0, 2.0])
    a = compute_attribution(day(list(move)), pca).iloc[0]
    assert a["r2_3factor"] == pytest.approx(1.0)
    assert a["pc1_score"] == pytest.approx(12.0)
    assert a["pc2_score"] == pytest.approx(-4.0)


def test_r2_is_low_for_a_single_maturity_spike(pca):
    v = [0.0] * 10
    v[MATS.index("7Y")] = 10.0  # an isolated 7Y move doesn't look like any of the 3 shapes
    assert compute_attribution(day(v), pca)["r2_3factor"].iloc[0] < 0.6


def test_explain_day_sentence_and_weekend(pca):
    data = pd.concat([day(curve(-3, -6), "2024-03-01"), day([0.1] * 10, "2024-03-04")])
    attr = compute_attribution(data, pca)
    out = explain_day("2024-03-01", attr)
    assert out["label"] == "bull flattener"
    assert out["summary"].startswith("2024-03-01: bull flattener. Yields fell ~")
    assert "2s10s flattened 3 bp" in out["summary"]
    weekend = explain_day("2024-03-03", attr)  # Sunday -> Friday
    assert str(weekend["date"]) == "2024-03-01" and "note" in weekend
    with pytest.raises(KeyError):
        explain_day("2020-01-01", attr)
