"""Tests for data cleaning. All inputs are small hand-made examples with known answers."""

import numpy as np
import pandas as pd
import pytest

from ycpca.data import (
    align_complete_curves,
    parse_fred_csv,
    parse_treasury_csv,
    yield_changes_bp,
)


def test_dot_and_blank_become_nan():
    text = "observation_date,DGS10\n2024-01-02,3.95\n2024-01-03,.\n2024-01-04,\n2024-01-05,4.05\n"
    s = parse_fred_csv(text)
    assert s.loc["2024-01-02"] == pytest.approx(3.95)
    assert np.isnan(s.loc["2024-01-03"])  # "." -> NaN
    assert np.isnan(s.loc["2024-01-04"])  # blank -> NaN
    assert s.dtype == float


def test_bp_conversion():
    # 0.05 percentage points = 5 bp
    y = pd.DataFrame({"2Y": [4.00, 4.05, 3.95]}, index=pd.date_range("2024-01-01", periods=3))
    c = yield_changes_bp(y)
    assert len(c) == 2  # first row dropped
    assert c["2Y"].tolist() == pytest.approx([5.0, -10.0])


def test_inner_join_drops_the_right_rows():
    idx = pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"])
    a = pd.Series([1.0, np.nan, 3.0, 4.0], index=idx)  # holiday on 01-02
    b = pd.Series([1.0, np.nan, np.nan, 4.0], index=idx)  # extra gap on 01-03
    yields, report = align_complete_curves({"2Y": a, "10Y": b})
    assert list(yields.index) == [pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-04")]
    assert report.rows_all_missing == 1
    assert report.rows_partly_missing == 1
    assert report.missing_by_maturity == {"2Y": 0, "10Y": 1}


def test_date_range_filter():
    idx = pd.date_range("2024-01-01", periods=5)
    s = pd.Series(np.arange(5.0), index=idx)
    yields, report = align_complete_curves(
        {"2Y": s}, start=pd.Timestamp("2024-01-02"), end=pd.Timestamp("2024-01-04")
    )
    assert len(yields) == 3 and report.rows_in_range == 3


def test_parse_treasury_csv_renames_columns():
    text = 'Date,"1 Mo","3 Mo","10 Yr"\n01/03/2024,5.53,5.48,3.91\n01/02/2024,5.55,5.46,3.95\n'
    df = parse_treasury_csv(text)
    assert list(df.columns) == ["1M", "3M", "10Y"]
    assert df.index[0] == pd.Timestamp("2024-01-02")  # sorted ascending
    assert df.at[pd.Timestamp("2024-01-03"), "10Y"] == pytest.approx(3.91)
