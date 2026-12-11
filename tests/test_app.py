"""Smoke tests for the dashboard: every tab runs without an exception.

Uses Streamlit's AppTest, which runs the script headlessly. Needs the cached data in
data/processed/ (skipped if it isn't there).
"""

import datetime as dt

import pytest

from ycpca.config import PROCESSED_DIR, ROOT

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

pytestmark = pytest.mark.skipif(
    not (PROCESSED_DIR / "yields_pct.csv").exists(), reason="needs make data"
)
APP = str(ROOT / "app" / "streamlit_app.py")


def run(setup=None):
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    if setup:
        setup(at)
        at.run()
    assert not at.exception, [e.message for e in at.exception]
    return at


def test_default_settings_all_tabs():
    at = run()
    assert len(at.tabs) == 7
    assert "Treasury Yield Curve PCA" in at.title[0].value
    # The steepener's hedge table and the backtest table both render.
    assert len(at.dataframe) >= 3


def test_correlation_five_factors_butterfly():
    def setup(at):
        at.sidebar.radio[0].set_value("correlation")
        at.sidebar.slider[0].set_value(5)
        [r for r in at.radio if r.label == "Trade"][0].set_value("Butterfly")

    run(setup)


def test_full_history_window_backtest_message():
    def setup(at):
        at.sidebar.date_input[0].set_value((dt.date(2006, 2, 10), dt.date(2026, 12, 9)))

    at = run(setup)
    assert any("Can't backtest this window" in i.value for i in at.info)


def test_day_explorer_flags_cpi_day():
    at = run(lambda at: at.date_input(key="day_pick").set_value(dt.date(2022, 9, 13)))
    assert any("CPI" in m.value for m in at.markdown)
