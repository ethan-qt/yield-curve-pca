# Learning notes

One section per milestone: the concept, the math in plain text, and how the code does it.

## Milestone 1: Treasury yield data

### The concept

A **yield** is the annual interest rate the U.S. government pays when it borrows. It
depends on how long it borrows for (the **maturity**): 3 months, 2 years, 10 years, 30 years.
Plot yield against maturity on one day and you get the **yield curve**. Usually it slopes up
(lending for longer pays more), but sometimes it **inverts** (short rates above long rates),
which happened in 2006-07 and 2022-24 in our data.

Our data starts on 2006-02-09, the day the Treasury brought the 30-year bond back after a
4-year break (see `docs/DECISIONS.md`, item 9).

We use **constant-maturity** yields (FRED series `DGS3MO ... DGS30`). Real bonds age every day
(a 10-year bond issued today is a 9.99-year bond tomorrow), so the Treasury interpolates
between real bonds to estimate "what a bond with exactly 10 years left would yield". That makes
the data clean to analyze, but it also means you cannot literally buy a "constant 10Y" bond.

### Why changes, not levels

Yield levels drift for years (2% in 2020, 5% in 2023). If you analyze levels, the slow drift
dominates everything. Day-to-day **changes** are much closer to "fresh news each day", which is
what we want to break down into factors later.

```
change_bp[t] = (yield_pct[t] - yield_pct[t-1]) * 100
```

The `* 100` converts **percentage points** to **basis points** (bp). 1 bp = 0.01 percentage
point. So a move from 4.00% to 4.05% is +5 bp.

### Cleaning steps (and where they are in the code)

| Step | What | Code |
|---|---|---|
| Download | One CSV per maturity from FRED, cached for a day in `data/raw/` | `data._download_text`, `data.download_fred_series` |
| Missing values | FRED writes "." or a blank on holidays -> NaN | `data.parse_fred_csv` |
| Align | Keep only days where all 10 maturities exist (inner join) and count what was dropped | `data.align_complete_curves` |
| Changes | `diff()` times 100, drop the first row | `data.yield_changes_bp` |
| Save | `data/processed/yields_pct.csv`, `changes_bp.csv` | `data.build_dataset` |
| Cross-check | Compare FRED with the Treasury's own CSV on 5 random dates | `data.cross_check_fred_vs_treasury` |

### What the sanity report tells you

- Short maturities (3M, 6M) have the biggest single-day jumps (up to 81 bp in Sept 2008), because
  in a panic everyone rushes into T-bills.
- 2Y and 1Y had their worst day on 2023-03-13 (the Monday after Silicon Valley Bank failed).
- 7Y and 10Y had their worst day on 2009-03-18, when the Fed announced it would buy Treasuries (QE1).
- Long maturities have the most "normal" day-to-day volatility (std around 5-6 bp/day) but fewer
  extreme days.

### The 2s10s spread

`2s10s = yield(10Y) - yield(2Y)`. It is the single most quoted measure of curve **slope**.
Negative = inverted. Traders watch it because an inversion has preceded past recessions.
