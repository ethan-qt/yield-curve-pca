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

## Milestone 2: PCA (principal component analysis)

### The concept

On any day, 10 yields move. You could describe the move with 10 numbers, but the yields are
strongly linked: on most days they all rise or fall together. PCA asks: **what are the few
typical "shapes" of curve moves, so that each day is (almost) a mix of those shapes?**

```
today's move (10 numbers)  =  a1 * shape1  +  a2 * shape2  +  a3 * shape3  +  small leftover
```

- The **shapes** are the **loadings** (also called eigenvectors or principal components).
  Each one is a list of 10 numbers, one per maturity, with total length 1.
- The **amounts** a1, a2, a3 for each day are the **scores** (factor values).
- PCA orders the shapes by how much of the total day-to-day variation each one explains.

For Treasuries the first three shapes always come out looking like this (see `outputs/loadings.png`):

| PC | Name | Shape | A positive score means |
|---|---|---|---|
| PC1 | Level | all maturities the same sign, similar size | yields rose across the curve |
| PC2 | Slope | short end one sign, long end the other | the curve steepened |
| PC3 | Curvature | 2Y-5Y one sign, both ends the other | the belly rose relative to the wings |

### The math (plain text)

```
X  = T x N matrix of daily changes in bp    (T = days, N = 10 maturities)
Xc = X minus each column's average          ("demeaning")
C  = (Xc^T Xc) / (T - 1)                    (N x N covariance matrix)
```

`C[i, j]` is the covariance between maturity i's and maturity j's daily changes. The diagonal
`C[i, i]` is maturity i's variance. C is 10 x 10, NOT T x T: we want relationships between
maturities, not between days.

Then solve the **eigenvalue problem**:

```
C v = lambda v
```

An eigenvector v is a direction that C only stretches (by the factor lambda) and doesn't rotate.
For a covariance matrix:
- the eigenvectors are the loadings (the shapes),
- each eigenvalue lambda is the variance of the data along that shape (in bp squared),
- `explained_ratio_k = lambda_k / (sum of all lambdas)`.

Because C is symmetric, its eigenvectors are perpendicular to each other and can be chosen with
length 1. Put them as columns of V, and then `V^T V = I` (the identity matrix). That is what makes
the next two lines work:

```
Scores:          S = Xc V                         (T x N, each day's amount of each shape)
Reconstruction:  X_hat = S[:, :k] V[:, :k]^T + column means
Residuals:       R = X - X_hat
```

With all N shapes, `S V^T = Xc V V^T = Xc`, so the data is rebuilt exactly. With only k = 3 shapes,
X_hat is the best possible 3-shape approximation, and R is what's left over.

A score is in bp along a unit-length shape. Since the level loadings are about 0.3 each, a PC1
score of +10 means roughly +3 bp at each maturity (10 times its loading).

**Covariance vs correlation:** the correlation version first divides each column by its standard
deviation, so every maturity counts equally. The covariance version lets volatile maturities
count more. For a trading desk the covariance version is the natural one because P&L is in bp,
not in standard deviations.

### Sign convention

`v` and `-v` are equally good eigenvectors, so numpy may return either one, and the sign can flip
between runs or windows. We fix it after every fit (`pca.fix_signs`):

```
PC1: flip so  sum(loadings) > 0
PC2: flip so  loading(30Y) - loading(3M) > 0
PC3: flip so  loading(5Y) - (loading(3M) + loading(30Y)) / 2 > 0
```

### How the code does it (`src/ycpca/pca.py`)

| Step | Code |
|---|---|
| Demean, optional standardize | `fit_pca`: `Xc = X - means`, `Xs = Xc / scale` |
| N x N covariance | `covariance_matrix(Xs)` = `Xs.T @ Xs / (T - 1)` |
| Eigen-decomposition | `np.linalg.eigh(C)` (for symmetric matrices; returns ASCENDING order) |
| Sort descending | `order = np.argsort(eigvals)[::-1]` |
| Fix signs | `fix_signs(V, maturities)` |
| Scores / reconstruction / residuals | `scores`, `reconstruct`, `residuals` (use the fit's means, so they work on any date) |

`tests/test_pca.py` checks this against known answers. It builds fake data from three known
shapes with variances 100, 10 and 1 and confirms that PCA recovers them. It also matches
sklearn's PCA to 10 decimals and rebuilds the data exactly with all 10 PCs.

### What our results say (main window 2021-01-04 to 2026-12-09, covariance)

```
PC1 Level      81.2%
PC2 Slope      11.1%     cumulative 92.3%
PC3 Curvature   4.0%     cumulative 96.3%
```

- **Level** is not perfectly flat. It is largest around 3Y-7Y (about 0.40) and small at 3M (0.08),
  because T-bill yields are anchored by the Fed's current policy rate and move less on most days.
- **Slope** crosses zero at about 5Y. So "steepening" in PCA terms means 3M-2Y down and 10Y-30Y up,
  pivoting around the 5Y.
- **Curvature** is dominated by the very short end (3M is -0.72). It mostly captures bills moving
  against 2Y-5Y, more than a classic 2s5s10s butterfly.

### The three comparisons (`outputs/pca_comparisons.txt`)

**1. Covariance vs correlation.** The correlation version spreads variance more evenly
(PC1 72.9% vs 81.2%). The level shape is nearly identical (match 0.985), but slope and curvature
shift (0.87, 0.82) because the quiet 3M and 6M get boosted to equal weight.

**2. Changes vs LEVELS (full sample).** PCA on levels claims 99.8% explained by 3 factors, which
sounds better but is misleading:
```
                     PC1 score lag-1 autocorr    corr(PC1 score, average yield level)
changes                      -0.02                          0.02
levels                        1.00                          1.00
```
The levels PC1 score is just the average level of rates (correlation 0.997). It barely changes
from one day to the next (autocorrelation 1.000), so it's a slow multi-year trend, not daily news.
The "variance" PCA explains on levels comes mostly from rates drifting from 0% to 5% over years.
Two series that both trend look correlated even if their daily moves aren't, so levels
covariances are dominated by the trend. Daily changes don't have that problem.

**3. Sample windows.**
```
                    PC1 %   PC2 %   PC3 %   cum %   PC2 shape vs full   PC3 shape vs full
full (2006-now)     75.7    13.6     6.2    95.5         1.00               1.00
recent (2021-now)   81.2    11.1     4.0    96.3         0.91               0.92
ZIRP (2009-2015)    87.5     7.7     1.7    96.8         0.59               0.22
```
In the zero-rate era (ZIRP), the Fed pinned 3M-1Y near 0, so they barely moved: their PC1 loadings
are about 0.01-0.05. "Level" became a 3Y-30Y move. "Slope" turned into "2Y-3Y vs 20Y-30Y", and
curvature peaked at 7Y instead of 2Y-3Y. Same idea, very different shapes. That's why a hedge
built from one era's loadings may not work in another (Milestone 4 tracks this over time).

## Milestone 3: Daily attribution ("what did the curve do today?")

### The concept

Desks sum up a day's curve move in two words:

| | yields fell (prices up) | yields rose (prices down) |
|---|---|---|
| **long-minus-short spread widened** | bull steepener | bear steepener |
| **long-minus-short spread narrowed** | bull flattener | bear flattener |

"Bull" and "bear" refer to bond PRICES, which move opposite to yields. A typical
**bull steepener** is a day when the market starts expecting Fed cuts: the 2Y falls a lot and the
10Y falls less. A **bear flattener** is the "Fed is hiking" move: the 2Y rises more than the 10Y.

### The numbers we compute for each day (`src/ycpca/attribution.py`)

```
level_bp     = average of the 10 daily changes
slope_bp     = change(10Y) - change(2Y)                 = change in the 2s10s spread
curvature_bp = 2 * change(5Y) - change(2Y) - change(10Y) = change in the 2s5s10s butterfly
pc1_score, pc2_score, pc3_score = PCA scores (Milestone 2), using the 2021-now fit
r2_3factor   = 1 - sum(residual^2) / sum((change - average change)^2)
```

`r2_3factor` is the share of the day's move that the three PCA shapes reproduce. On a big day it's
usually 0.95-1.00. On a quiet day it can be low. FRED yields have 2 decimals, so every daily change
is a whole number of bp (0, +1, -1, ...). When the whole curve moves 1 bp, that rounding is a big
part of the "move" and it doesn't look like any smooth shape.

Labels use `level_bp` and `slope_bp` (2 bp "quiet" threshold from config.yaml):

```
|level| < 2 and |slope| < 2   -> quiet
|slope| < 2                   -> parallel up / parallel down
|level| < 2                   -> steepener / flattener   (curve twisted, average barely moved)
otherwise                     -> bull/bear + steepener/flattener
```

### Simple measures vs PCA scores

On 2021-now data:
```
corr(level_bp,     PC1 score) = 0.996   same thing, different units
corr(slope_bp,     PC2 score) = 0.911   close: 2s10s is a decent proxy for PCA slope
corr(curvature_bp, PC3 score) = 0.204   NOT the same thing
```
The 2s5s10s butterfly and PC3 measure different things. As Milestone 2 showed, our PC3 is mostly
"bills (3M-6M) vs 2Y-5Y", while 2s5s10s ignores the bills entirely. Keep that in mind when we build
a "PC3" butterfly trade in Milestone 5.

### Reading some famous days

```
2009-03-18  bull flattener  level -28 bp, 2s10s -28 bp   QE1: the Fed said it would buy long Treasuries
2020-03-09  bull flattener  level -15 bp, 2s10s  -9 bp   COVID panic
2022-06-13  bear flattener  level +29 bp, 2s10s  -6 bp   (the Monday before a 75 bp Fed hike)
2023-03-13  bull steepener  level -28 bp, 2s10s +42 bp   Monday after Silicon Valley Bank failed
```
Each of these has a 3-factor R^2 of 96-100%: big days are almost pure level/slope/curvature moves.

Try any date: `make explain DATE=2023-03-13`.
