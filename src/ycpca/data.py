"""Download, clean and prepare daily U.S. Treasury yields.

Concept (plain language)
------------------------
A "yield curve" is the list of interest rates the U.S. government pays to borrow
for different lengths of time: 3 months, 6 months, 1 year, ... 30 years. Each
of those lengths is a "maturity". Every business day there is a new curve.

We get the curves from FRED (the St. Louis Fed's data site). FRED publishes one
time series per maturity, e.g. DGS10 = the 10-year "constant maturity" yield,
in percent (4.25 means 4.25%).

Steps in this module:
  1. Download each maturity's series as CSV (cached on disk in data/raw/).
  2. Clean: FRED marks holidays/missing values with "." (or leaves them blank).
     Those become NaN ("not a number" = missing).
  3. Align: keep only dates where EVERY maturity has a value (an "inner join").
     Then every row is a complete curve.
  4. Changes: the PCA later works on day-to-day CHANGES, not levels.
         change_bp[t] = (yield[t] - yield[t-1]) * 100
     The "* 100" converts percentage points to basis points (bp):
         1 percentage point = 100 bp, so 0.05 percent = 5 bp.
  5. Save cleaned yields and changes to data/processed/.

There is also a downloader for the U.S. Treasury's own "Daily Treasury Par
Yield Curve Rates" CSVs, used only to cross-check FRED on a few random dates.
"""

from __future__ import annotations

import io
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from ycpca.config import PROCESSED_DIR, RAW_DIR

# ---------------------------------------------------------------------------
# Maturity metadata
# ---------------------------------------------------------------------------

# Our column name -> FRED series id.
FRED_SERIES = {
    "1M": "DGS1MO",
    "3M": "DGS3MO",
    "6M": "DGS6MO",
    "1Y": "DGS1",
    "2Y": "DGS2",
    "3Y": "DGS3",
    "5Y": "DGS5",
    "7Y": "DGS7",
    "10Y": "DGS10",
    "20Y": "DGS20",
    "30Y": "DGS30",
}

# Our column name -> maturity in years (used for chart x-axes and bond math).
MATURITY_YEARS = {
    "1M": 1 / 12,
    "3M": 0.25,
    "6M": 0.5,
    "1Y": 1.0,
    "2Y": 2.0,
    "3Y": 3.0,
    "5Y": 5.0,
    "7Y": 7.0,
    "10Y": 10.0,
    "20Y": 20.0,
    "30Y": 30.0,
}

# Our column name -> column header in the Treasury CSV files.
TREASURY_COLUMNS = {
    "1M": "1 Mo",
    "3M": "3 Mo",
    "6M": "6 Mo",
    "1Y": "1 Yr",
    "2Y": "2 Yr",
    "3Y": "3 Yr",
    "5Y": "5 Yr",
    "7Y": "7 Yr",
    "10Y": "10 Yr",
    "20Y": "20 Yr",
    "30Y": "30 Yr",
}

FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}"
# Found by reading the script behind the "Download CSV" button on
# https://home.treasury.gov/resource-center/data-chart-center/interest-rates/TextView
# (checked 2026-12-11). If Treasury changes its site, this may need updating.
TREASURY_CSV_URL = (
    "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/"
    "daily-treasury-rate-archives/par-yield-curve-rates-{year}.csv"
)

CACHE_MAX_AGE_SECONDS = 24 * 60 * 60  # re-download if the cached file is older than 1 day
HTTP_HEADERS = {"User-Agent": "ycpca-research-script/0.1"}


class DataError(RuntimeError):
    """Raised when a download fails or the data looks wrong. We stop instead of guessing."""


# ---------------------------------------------------------------------------
# Downloading with a simple file cache
# ---------------------------------------------------------------------------


def _cache_is_fresh(path: Path) -> bool:
    return path.exists() and (time.time() - path.stat().st_mtime) < CACHE_MAX_AGE_SECONDS


def _download_text(url: str, cache_path: Path, refresh: bool = False) -> str:
    """Return the text at `url`, using `cache_path` if it is less than a day old."""
    if not refresh and _cache_is_fresh(cache_path):
        return cache_path.read_text()
    try:
        resp = requests.get(url, headers=HTTP_HEADERS, timeout=60)
        resp.raise_for_status()
    except requests.RequestException as exc:
        raise DataError(f"Download failed for {url}: {exc}") from exc
    text = resp.text
    if not text.strip() or text.lstrip().startswith("<"):
        # An HTML page instead of CSV usually means an error/404 page.
        raise DataError(f"Expected CSV from {url} but got something else (HTML or empty).")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(text)
    return text


# ---------------------------------------------------------------------------
# FRED
# ---------------------------------------------------------------------------


def parse_fred_csv(text: str) -> pd.Series:
    """Parse one FRED CSV (columns: date, value) into a float Series indexed by date.

    FRED marks missing days with "." (older files) or an empty cell (newer files).
    Both become NaN.
    """
    df = pd.read_csv(io.StringIO(text), na_values=["."], keep_default_na=True)
    if df.shape[1] != 2:
        raise DataError(f"Unexpected FRED CSV shape {df.shape}; columns: {list(df.columns)}")
    date_col, value_col = df.columns
    series = pd.Series(
        pd.to_numeric(df[value_col], errors="raise").to_numpy(dtype=float),
        index=pd.to_datetime(df[date_col]),
        name=value_col,
    )
    series.index.name = "date"
    return series


def download_fred_series(series_id: str, refresh: bool = False) -> pd.Series:
    text = _download_text(
        FRED_CSV_URL.format(series=series_id), RAW_DIR / f"fred_{series_id}.csv", refresh
    )
    return parse_fred_csv(text)


# ---------------------------------------------------------------------------
# Cleaning and alignment
# ---------------------------------------------------------------------------


@dataclass
class AlignReport:
    """What happened when we kept only complete-curve dates."""

    rows_in_range: int  # dates in [start, end] that appear in any series
    rows_kept: int
    rows_all_missing: int  # every maturity missing (holidays, closures)
    rows_partly_missing: int  # some maturities missing, some present
    missing_by_maturity: dict = field(default_factory=dict)  # among dropped rows
    partly_missing_examples: list = field(default_factory=list)  # (date, [missing cols])

    def text(self) -> str:
        lines = [
            f"Dates in range (any maturity present or a FRED row exists): {self.rows_in_range}",
            f"Kept (all maturities present): {self.rows_kept}",
            f"Dropped, ALL maturities missing (market holidays / closures): "
            f"{self.rows_all_missing}",
            f"Dropped, SOME maturities missing: {self.rows_partly_missing}",
        ]
        if self.rows_partly_missing:
            lines.append("  Missing counts by maturity among partly-missing rows:")
            for mat, n in self.missing_by_maturity.items():
                if n:
                    lines.append(f"    {mat}: {n}")
            lines.append("  Examples (date: missing maturities):")
            for d, cols in self.partly_missing_examples:
                lines.append(f"    {d}: {', '.join(cols)}")
        return "\n".join(lines)


def align_complete_curves(
    series_by_maturity: dict[str, pd.Series],
    start: pd.Timestamp | None = None,
    end: pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, AlignReport]:
    """Put the series side by side and keep only dates where every maturity has a value.

    Returns (yields_df, report). yields_df has a DatetimeIndex named "date",
    one column per maturity (in the order given), values in percent.
    """
    # Outer join first so we can count what we are about to drop.
    wide = pd.DataFrame(series_by_maturity)
    wide.index.name = "date"
    if start is not None:
        wide = wide.loc[wide.index >= start]
    if end is not None:
        wide = wide.loc[wide.index <= end]

    missing = wide.isna()
    all_missing = missing.all(axis=1)
    partly_missing = missing.any(axis=1) & ~all_missing
    kept = wide.loc[~missing.any(axis=1)].copy()

    partly = missing.loc[partly_missing]
    examples = [
        (d.strftime("%Y-%m-%d"), [c for c in wide.columns if row[c]])
        for d, row in partly.head(5).iterrows()
    ]
    report = AlignReport(
        rows_in_range=len(wide),
        rows_kept=len(kept),
        rows_all_missing=int(all_missing.sum()),
        rows_partly_missing=int(partly_missing.sum()),
        missing_by_maturity={c: int(partly[c].sum()) for c in wide.columns},
        partly_missing_examples=examples,
    )
    return kept, report


def yield_changes_bp(yields_pct: pd.DataFrame) -> pd.DataFrame:
    """Daily yield changes in basis points.

    change_bp[t] = (yield[t] - yield[t-1]) * 100     (percent -> bp)
    The first row has no "yesterday", so it is dropped.
    Note: "yesterday" means the previous row, i.e. the previous complete-curve day.
    """
    return (yields_pct.diff() * 100.0).iloc[1:]


# ---------------------------------------------------------------------------
# Treasury (cross-check only)
# ---------------------------------------------------------------------------


def parse_treasury_csv(text: str) -> pd.DataFrame:
    """Parse a Treasury par-yield CSV into a DataFrame indexed by date, columns renamed to ours.

    Treasury's column set changes over the years (e.g. 2M, 4M, 1.5M were added later);
    we only keep the ones we know about.
    """
    df = pd.read_csv(io.StringIO(text))
    df["Date"] = pd.to_datetime(df["Date"], format="%m/%d/%Y")
    df = df.set_index("Date").sort_index()
    df.index.name = "date"
    rename = {v: k for k, v in TREASURY_COLUMNS.items() if v in df.columns}
    return df[list(rename)].rename(columns=rename).apply(pd.to_numeric, errors="coerce")


def download_treasury_year(year: int, refresh: bool = False) -> pd.DataFrame:
    text = _download_text(
        TREASURY_CSV_URL.format(year=year), RAW_DIR / f"treasury_par_{year}.csv", refresh
    )
    return parse_treasury_csv(text)


def cross_check_fred_vs_treasury(
    fred_yields: pd.DataFrame, n_dates: int = 5, seed: int = 7, refresh: bool = False
) -> pd.DataFrame:
    """Compare FRED and Treasury on `n_dates` random dates. Both are in percent, 2 decimals.

    Returns a long table: date, maturity, fred, treasury, abs_diff, match (abs_diff < 0.005).
    """
    rng = np.random.default_rng(seed)
    dates = sorted(rng.choice(fred_yields.index.to_numpy(), size=n_dates, replace=False))
    dates = [pd.Timestamp(d) for d in dates]
    years = sorted({d.year for d in dates})
    tsy = pd.concat([download_treasury_year(y, refresh) for y in years])

    rows = []
    for d in dates:
        if d not in tsy.index:
            for mat in fred_yields.columns:
                rows.append((d.date(), mat, fred_yields.at[d, mat], np.nan, np.nan, False))
            continue
        for mat in fred_yields.columns:
            f = fred_yields.at[d, mat]
            t = tsy.at[d, mat] if mat in tsy.columns else np.nan
            diff = abs(f - t)
            rows.append((d.date(), mat, f, t, diff, bool(diff < 0.005)))
    return pd.DataFrame(rows, columns=["date", "maturity", "fred", "treasury", "abs_diff", "match"])


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------


@dataclass
class DataBundle:
    yields: pd.DataFrame  # percent
    changes: pd.DataFrame  # bp
    report: AlignReport


def build_dataset(cfg: dict, refresh: bool = False) -> DataBundle:
    """Download every configured maturity, align, compute changes, save to data/processed/."""
    maturities = cfg["data"]["maturities"]
    unknown = [m for m in maturities if m not in FRED_SERIES]
    if unknown:
        raise DataError(f"Unknown maturities in config: {unknown}")
    if cfg["data"]["source"] != "fred":
        raise DataError("Only source: fred is implemented (Treasury is used as a cross-check).")

    raw = {m: download_fred_series(FRED_SERIES[m], refresh) for m in maturities}
    yields, report = align_complete_curves(raw, cfg["data"]["start_date"], cfg["data"]["end_date"])
    if yields.empty:
        raise DataError("No complete-curve dates left after alignment; check the config dates.")
    changes = yield_changes_bp(yields)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    yields.to_csv(PROCESSED_DIR / "yields_pct.csv", float_format="%.2f")
    changes.to_csv(PROCESSED_DIR / "changes_bp.csv", float_format="%.4f")
    return DataBundle(yields, changes, report)


def load_processed() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the cleaned yields (percent) and changes (bp) saved by build_dataset."""
    y_path, c_path = PROCESSED_DIR / "yields_pct.csv", PROCESSED_DIR / "changes_bp.csv"
    if not y_path.exists() or not c_path.exists():
        raise DataError("Processed data not found. Run `make data` first.")
    yields = pd.read_csv(y_path, index_col="date", parse_dates=["date"])
    changes = pd.read_csv(c_path, index_col="date", parse_dates=["date"])
    return yields, changes


# ---------------------------------------------------------------------------
# Sanity report
# ---------------------------------------------------------------------------


def sanity_report(bundle: DataBundle, big_move_bp: float = 50.0, n_largest: int = 5) -> str:
    """Plain-text summary: ranges, dropped rows, per-maturity change stats, biggest moves."""
    y, c = bundle.yields, bundle.changes
    out = [
        "DATA SANITY REPORT",
        "==================",
        f"Yields: {y.index.min().date()} to {y.index.max().date()}, {len(y)} complete-curve days",
        f"Changes: {len(c)} rows (first day dropped because it has no previous day)",
        "",
        "Alignment (inner join on dates):",
        bundle.report.text(),
        "",
        "Daily changes in bp, by maturity:",
    ]
    stats = pd.DataFrame({"mean": c.mean(), "std": c.std(), "min": c.min(), "max": c.max()}).round(
        2
    )
    out.append(stats.to_string())
    out.append("")
    out.append(f"{n_largest} largest absolute daily moves per maturity (bp):")
    for mat in c.columns:
        top = c[mat].abs().nlargest(n_largest).index
        moves = ", ".join(f"{d.date()} {c.at[d, mat]:+.0f}" for d in top)
        out.append(f"  {mat:>4}: {moves}")
    out.append("")
    flagged = c[(c.abs() > big_move_bp).any(axis=1)]
    out.append(f"Days with any move over {big_move_bp:.0f} bp (please eyeball): {len(flagged)}")
    for d, row in flagged.iterrows():
        big = ", ".join(f"{m} {row[m]:+.0f}" for m in c.columns if abs(row[m]) > big_move_bp)
        out.append(f"  {d.date()}: {big}")
    return "\n".join(out)
