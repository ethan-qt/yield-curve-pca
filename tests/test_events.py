"""Tests for the event-impact calculation on synthetic scores with a known effect."""

import numpy as np
import pandas as pd
import pytest

from ycpca.events import align, event_impact


@pytest.fixture
def setup():
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2015-01-01", periods=3000)
    scores = pd.DataFrame(rng.normal(size=(3000, 2)), index=idx, columns=["PC1", "PC2"])
    fed = idx[::40]  # 75 "Fed days"
    scores.loc[fed, "PC2"] *= 3.0  # Fed days: slope moves 3x bigger, level unchanged
    return scores, {"FOMC": fed}


def test_ratio_detects_known_effect(setup):
    scores, events = setup
    out = event_impact(scores, events).set_index("factor")
    assert out.loc["PC2", "ratio"] == pytest.approx(3.0, rel=0.25)
    assert out.loc["PC2", "p_value"] < 0.001
    assert out.loc["PC2", "ci_low"] > 1.0
    assert out.loc["PC1", "ci_low"] < 1.0 < out.loc["PC1", "ci_high"]  # no effect on level


def test_baseline_excludes_all_event_days(setup):
    scores, events = setup
    events = {**events, "CPI": scores.index[5::40]}
    out = event_impact(scores, events)
    assert (out["n_other_days"] == 3000 - 75 - 75).all()


def test_align_drops_non_trading_days():
    days = pd.bdate_range("2024-01-01", periods=10)
    on, off = align(pd.DatetimeIndex(["2024-01-02", "2024-01-06"]), days)  # 01-06 is Saturday
    assert list(on) == [pd.Timestamp("2024-01-02")]
    assert list(off) == [pd.Timestamp("2024-01-06")]
