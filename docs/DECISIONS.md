# Decisions

Choices the spec left open, with the simplest reasonable option picked.

## Milestone 1

1. **Download method:** FRED's keyless CSV endpoint (`fredgraph.csv?id=...`). No API key or
   `fredapi` needed. Cache in `data/raw/`, refreshed if older than 1 day or with `--refresh`.
2. **FRED missing values:** the current FRED CSV writes missing days as an empty cell, not ".".
   The parser treats both as NaN.
3. **Processed file format:** CSV (human-readable, easy to open in Excel), not parquet.
4. **Changes across dropped days:** a change is measured from the previous *complete-curve* row.
   After a holiday that means a 2-calendar-day change. No partly-missing days were found
   from 2005 on, so this only affects holidays.
5. **Treasury CSV link:** found by reading the script behind the "Download CSV" button on
   home.treasury.gov's Interest Rate Statistics page:
   `.../interest-rates/daily-treasury-rate-archives/par-yield-curve-rates-{year}.csv`.
6. **Cross-check dates:** 5 dates drawn with a fixed random seed (7) so the check is repeatable.
7. **Packaging:** a minimal `pyproject.toml` so `import ycpca` works everywhere
   (`pip install -e .`, done by `make install`).
8. **Python:** 3.11 virtualenv in `.venv/` (the system Python is 3.14, which some packages lag on).

9. **Start date moved from 2005-01-01 to 2006-02-09 (owner's decision).** FRED's own note on
   DGS30 says the 30-year series "was discontinued on February 18, 2002, and reintroduced on
   February 9, 2006", yet the FRED CSV has 30Y values for every day of that gap. Treasury's own
   par-yield CSV has no 30Y column in 2005; its first 30Y value is 2006-02-09. On that day FRED's
   30Y "changes" -16 bp while the 20Y moves -3 bp, which looks like two different series joined
   together, not a market move. Starting on 2006-02-09 keeps only real 30Y quotes, and the first
   daily change (2006-02-10) is measured between two real quotes. The "full sample" in later
   comparisons therefore means 2006-02-09 to now, not 2005 to now as originally planned.

## Milestone 2

10. **Which window for the headline charts:** `loadings.png`, `explained_variance.png` and
    `pca_summary.csv` use `pca.main_window` (2021-01-01 to latest) with the covariance matrix,
    as config.yaml sets. The full sample and ZIRP appear in the comparison table and in
    `outputs/loadings_by_window.png` (an extra chart, not in the spec).
11. **PC3 sign "wings":** the spec says to compare 5Y with "the average of the two wings". I used
    the shortest and longest maturities (3M and 30Y) as wings, the same ends used for the PC2 rule.
    If 5Y is not configured, the middle maturity is the belly.
12. **Levels comparison units:** levels are converted to bp (times 100) so both PCAs are in bp. This
    doesn't change explained ratios or shapes, only the eigenvalue scale. It uses the full sample,
    where the long-run trend is easiest to see.
13. **Shape similarity measure:** |cosine similarity| between loading vectors (1 = same shape,
    ignoring sign; 0 = unrelated). Used in the comparison tables.
14. **Tiny negative eigenvalues** from floating-point round-off are clipped to 0.

## Milestone 3

15. **"PLUS the PC score":** read as "report both side by side". Each day has the simple bp measure
    (level_bp, slope_bp, curvature_bp) AND the PCA score (pc1_score, ...). They are not added together.
16. **Which PCA fit scores each day:** the main-window fit (2021-01-01 to latest), applied to every
    day in the data. Days before 2021 are therefore scored with 2021-now shapes. Their median 3-factor
    R^2 is still 0.91-0.95.
17. **Label when the level is quiet but the slope isn't** (|level| < 2 bp, |slope| >= 2 bp): the
    spec's rule would call it bull/bear based on the sign of a sub-2 bp average move. I label these
    plain "steepener" / "flattener" (a twist) instead. That's about 25% of days since 2021, so it matters.
    To return to the spec's rule, delete one `if` in `attribution.label_move`.
    **Approved by the owner** after Milestone 3 review.
18. **r2_3factor definition:** `1 - sum(residual^2) / sum((change - fit mean)^2)`, which is always between
    0 and 1. It is NaN when the day's move equals the fit mean exactly (no move to explain).
19. **explain_day on a non-trading date** (weekend, holiday) uses the most recent earlier trading day
    and adds a `note`. Dates before the data starts raise an error.
20. **recent_attribution.png** uses three panels (level, slope, curvature) on a shared date axis instead
    of stacked bars. The three measures are different spreads, so stacking them doesn't sum to anything.

## Milestone 4

21. **FOMC event date = the policy statement's release date**, read from the statement URL on
    federalreserve.gov (the FOMC calendar page for 2021-2027, the historical-materials page for each
    of 2006-2020). This is the day markets learned the decision (e.g. the Jan 21, 2008 call's
    statement came out 2008-01-22). Meetings and calls with no statement are skipped.
22. **FOMC types:** "scheduled" (regular meetings), "unscheduled" (conference calls/unscheduled meetings
    that issued a statement: 2007-08-10, 2007-08-17, 2008-01-22, 2008-03-11, 2008-10-08, 2010-05-09,
    2020-03-03, 2020-03-15) and "notation vote" (2025-08-22). **Only scheduled ones are used in the
    analysis.** The others are kept in the CSV for reference.
23. **BLS dates via a browser:** bls.gov returns HTTP 403 to scripts, so the CPI and Employment
    Situation archive pages were read in a browser on 2026-12-11.
    - The release dates (from each archived file name) were saved to `data/events/raw/*.txt` and
      matched against a checksum computed in the browser.
    - 13 releases were opened and the embargo date printed inside each matched the file-name date.
      These included the shutdown-delayed ones: CPI on 2013-10-30 and 2025-10-24, jobs on
      2013-10-22 and 2025-11-20.
    - Archived releases before Feb 2008 exist only as PDF, so those rows link to the PDF.
    - A check that every source URL loads was cut short when bls.gov rate-limited the browser
      (HTTP 429). The roughly 150 URLs checked before that (2006-2016) all returned 200.
    - The October 2025 CPI was never published (2025 appropriations lapse), so there is no row for it.
24. **Coverage:** 2006 to the latest release before 2026-12-11 for all three calendars, which covers
    the whole data period.
25. **Two CPI release days had no market data:** 2017-04-14 and 2020-04-10 were Good Fridays
    (Treasury market closed, no FRED values), so they're dropped from the analysis.
26. **Baseline for the ratio:** days with NO FOMC, CPI or jobs release, so overlapping event days
    don't inflate "normal".
27. **Scores for the event test:** each sample window is scored with its own PCA fit (full sample
    with the full-sample fit, 2021-now with the 2021-now fit).
28. **Rolling windows** are counted in rows (trading days), dated by the window's last day. The latest
    day is always included as a final window even if it isn't on the 21-day grid.
29. **Zero-rate shading** in the rolling chart is derived from the data (3M yield below 0.25% for at
    least 21 days), not from remembered dates.
30. **Extra test file** `tests/test_rolling.py` and `tests/test_events.py` (not listed in the spec)
    check both modules on synthetic data with known answers.

## Milestone 5

31. **Par-bond simplification** (as the spec says): every maturity is a par bond with semiannual
    coupons and coupon = that day's CMT yield. Maturities under 1 year use the same formula (a 3M
    "bond" has half a coupon period). Real Treasuries trade away from par, bills pay no coupon, and
    constant-maturity yields aren't tradable securities.
32. **Which DV01s and loadings:** DV01s from the par yields on the last day of the window used to fit
    the loadings (2026-12-09 for the main trades). Both are **held constant** through the P&L
    backtest. In reality DV01s drift as yields move and bonds age.
33. **P&L** = `-sum q_i * DV01_i * change_i`. That's first-order only: no convexity, carry, roll-down,
    financing (repo) or transaction costs. This is a risk check, not a profit estimate.
34. **Naive fly for comparison:** the classic 50/50 DV01-weighted 2s5s10s fly (each wing carries half
    the belly's DV01). The spec asked for "naive vs factor-neutral"; this is the standard naive fly.
35. **Extra checks not in the spec:**
    - An out-of-sample test: hedges built with 2021-2023 loadings and DV01s, P&L over 2024-now.
    - A zero-rate-era (2009-2015) test, which shows when DV01-neutral vs PC1-neutral really matters.
    - Trade 5, a PC1/PC2-neutral 3M/2Y/30Y fly, added because our PC3 is bill-driven and 2s5s10s
      barely loads on it. Trade 5 needs $221mm of 3M bills and is a teaching example, not a
      practical trade.
36. **Belly direction:** the fly is SHORT the 5Y belly ($10mm), as the spec suggests, so it gains when
    the belly cheapens relative to the wings (positive PC3 exposure under our sign convention).

## Milestone 6

37. **Two PCA fits for two jobs.** "Rich/cheap today" follows the spec exactly: one fit on the main
    window, its average curve, a 60-day z. The **backtest** uses walk-forward fits instead (252-day
    window ending the day before, refit every 21 days, the same settings as the rolling PCA), because a
    single whole-window fit would leak future information into past trades. The descriptive chart
    looks back from today, so look-ahead doesn't matter there.
38. **Within a 21-day block, the z-scores use residuals all computed with that block's fit**,
    including the 59 days of lookback history. This avoids jumps in z caused only by a refit.
39. **Timing:** signal at the close of day t-1, entry at that close, P&L from day t's change. Exits
    are checked at each close. A maturity can't be re-entered on the same day it exits. Positions
    still open on the last day are closed there ("end of data", 6 trades).
40. **Costs** are charged on the entry day and the exit day, in the daily P&L series. So the Sharpe and
    drawdown "with costs" include them on the right dates.
41. **In/out-of-sample split** = first 70% / last 30% of trading days (split 2025-02-27). Trades are
    assigned by entry date. The rule's parameters (entry 2, exit 0.5, 20 days, 0.25 bp) come from
    config.yaml and were **not tuned**, so "in-sample" here means "the earlier period", not "the
    period the parameters were fitted on".
42. **Sharpe** = mean daily P&L / std of daily P&L x sqrt(252), with no risk-free rate subtracted
    (P&L on a DV01-hedged position is already an excess return, roughly). Days with no position count
    as 0.
43. **Leverage-limit variant (B)**, added after looking at the results: skip a signal if the wings'
    total |DV01| is more than 3x the belly's (config `max_wing_dv01_ratio`). Both versions are
    reported, and A (the spec rule) is the headline. This was data-snooped on the in-sample period
    (see LEARNING.md). It doesn't change the out-of-sample results.
44. **Same simplifications as Milestone 5:** par bonds, DV01s held fixed for each trade (taken from
    entry-day yields), no carry, roll-down or financing.

## Milestone 7

45. **No math in the app.** `app/streamlit_app.py` only formats results and draws Plotly charts.
    Every number comes from `ycpca` functions. The one new helper, `money()`, is formatting.
46. **Hedge Builder and Rich/Cheap ignore the correlation toggle** (they say so on screen). Their
    formulas need loadings in bp. Correlation loadings would need rescaling by each maturity's std,
    which adds complexity for little benefit.
47. **Hedge Builder conventions:** the notional is the shorter maturity's leg (steepener long it,
    flattener short it) or the belly (always short, as in Milestone 5). DV01s use the par yields on
    the window's last day. "Naive" = DV01-neutral pair or 50/50 fly. "Neutral" = PC1-neutral pair or
    PC1/PC2-neutral fly.
48. **Today's attribution** uses a PCA fitted from the window start to the latest day, even if you
    pick an earlier end date. Otherwise today's scores would come from a fit that ended before today.
49. **Day Explorer event flag** includes scheduled and unscheduled FOMC actions, so emergency
    actions on trading days show up (e.g. 2008-01-22, 2020-03-03). Weekend actions such as Sunday
    2020-03-15 match no trading day and aren't flagged; the market reaction is on the next day. The Event Impact statistics still use scheduled events only (as in
    Milestone 4).
50. **Rich/Cheap backtest in the app** reruns `walk_forward` + `backtest` for the chosen window and
    number of factors (cached). The disclaimer is always shown. Windows starting before about 2007-05
    lack the year of history the walk-forward fit needs, and the tab says so instead of failing.
51. **Theme:** Streamlit's own theme (light or dark, following the browser) restyles the Plotly charts.
    Series colors use the project palette in the same order as the PNG charts.
52. **Smoke tests with `streamlit.testing.v1.AppTest`** (headless). They're skipped if
    `data/processed/` is missing.

## Milestone 8

53. **`scripts/build_events.py` is not part of `build_all.py`.** Event calendars are source data:
    rebuilding them re-fetches Fed pages. They're committed with source URLs and rebuilt with
    `make events` only when needed. `build_all.py` regenerates every chart and table.
54. **`data/processed/` is committed** (about 0.8 MB) so a fresh clone can run the tests and the app
    offline. The raw download cache (`data/raw/`) is not committed, per the spec.
