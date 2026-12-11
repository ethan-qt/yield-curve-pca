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
