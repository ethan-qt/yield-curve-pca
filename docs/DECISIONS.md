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
   comparisons therefore means 2006-02-09 to now, not 2005 to now as SPEC.md says.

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
