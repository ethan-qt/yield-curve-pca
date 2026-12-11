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

## Milestone 4a: Rolling PCA (how the factors change over time)

### The concept

One PCA over 20 years averages very different markets together. Instead, refit PCA on a
**sliding window** of 252 trading days (about a year), moving forward 21 days (about a month)
each time. Each window is dated by its LAST day, so the value at date t only uses data up to t.
For every window we record:

```
explained_k  = lambda_k / sum(lambda)                 (how important each factor is)
loadings     = the shapes, with the same sign rules as Milestone 2
stability_k  = | cos(angle between v_k now and v_k in the previous window) |
             = | v_k(now) . v_k(prev) |               (both have length 1)
```

Stability near 1 = same shape as last month. A sudden drop = the shape changed, OR two factors
with similar variance swapped places (PCA always sorts by variance, so if "slope" and "curvature"
are nearly tied, a small change can flip which one is called PC2).

### What changed (`outputs/rolling_explained.png`, `outputs/rolling_loadings_heatmap.png`)

The gray shading marks periods when the 3M yield in our data was below 0.25% (zero rates).
It's computed from the data, not typed in.

```
                         PC1     PC2     PC3     (yearly averages of the rolling windows)
2008                     71.5    21.4    4.0
2010-2013                ~89-90  ~5-7    ~1.5
2018                     76.9     8.8    6.3
2022                     79.6    11.5    4.8
2024                     86.2     9.1    2.1
```

- **2007-2009 (crisis):** PC1 dropped to about 61-75% and PC2 jumped to about 31%. The heatmap shows
  why: in this period "slope" was mostly **3M bills moving on their own** (3M loading around -0.7).
  When investors flee into T-bills, the bill yield falls while longer yields don't follow.
- **2009-2015 (zero rates):** with the Fed pinning short rates at zero, 3M-1Y barely moved. Almost
  everything was one factor (PC1 around 90%), and the slope factor became "2Y-5Y vs 20Y-30Y". Curvature
  almost disappeared (about 1-2%).
- **2016-2019 (rates rising from zero):** the front end came alive again and curvature grew (PC3 about
  6% in 2018), because the market now had to price how fast the Fed would hike.
- **2020:** a short drop in PC1 after March 2020, then another zero-rate period (shaded) until early
  2022, with a big stability break in early 2021 when the slope shape reorganized.
- **2022-2023 (hiking cycle):** PC1 stayed near 80% while PC2 (about 11%, peaking near 14%) and PC3
  (about 5%) were higher than
  in the zero-rate years. With the Fed moving fast, the front end moved independently of the long
  end. That's more curve risk, which a duration-only hedge would miss.

Lesson for hedging (Milestone 5): loadings from one regime can be wrong in another. A hedge
built with 2012 shapes would have treated 3M-1Y as having almost no level exposure.

## Milestone 4b: Event analysis

### Event calendars (official sources only)

| File | Source | How the date was obtained |
|---|---|---|
| `data/events/fomc_dates.csv` | federalreserve.gov FOMC calendar and historical-materials pages | the release date in each meeting's statement URL (e.g. `monetary20260128a.htm` = 2026-01-28) |
| `data/events/cpi_dates.csv` | bls.gov CPI archived news releases | the release date in each archived file name (`cpi_MMDDYYYY`) |
| `data/events/jobs_dates.csv` | bls.gov Employment Situation archived news releases | same (`empsit_MMDDYYYY`) |

Every row has a `source_url` pointing to that specific release.

### The test

```
ratio = mean(|score| on event days) / mean(|score| on days with no FOMC, CPI or jobs release)
```

ratio = 1.5 means the factor moves 50% more than on a normal day. Two checks for luck:
- **Welch t-test** (are the two averages different, allowing different spreads?).
- **Bootstrap 95% interval:** resample each group's days with replacement 2,000 times, recompute the
  ratio, and take the middle 95%. If the interval doesn't contain 1.0, luck is an unlikely explanation.

### Results (`outputs/event_impact.txt`)

```
                     Full sample 2006-now          2021-now
                     PC1    PC2    PC3             PC1    PC2    PC3
FOMC (scheduled)     1.34   1.32   1.43            1.37   1.24*  1.26*
CPI                  1.28   1.22   1.13*           1.60   1.51   1.15*
Jobs                 1.55   1.17   1.32            1.77   1.30   1.00*
(* = bootstrap interval includes 1.0, so not clearly different from a normal day)
```

- **The spec's guess was "Fed days load more on slope, CPI days on level".** The data only partly
  agrees. Since 2021, **CPI and jobs days** have the biggest level moves (60-77% above normal), and
  CPI also moves the slope (+51%). **Scheduled Fed days** do move the curve more than normal days
  (level +37%), but their slope and curvature effects since 2021 aren't statistically clear.
- Over the full sample, Fed days raise all three factors by a similar 30-40%. Jobs days have the
  biggest level effect (+55%).
- A likely reason Fed days look modest: the Fed rarely surprises. The decision is usually priced in
  advance, and the market moves on data releases that change what the Fed is expected to do.
  (This is an interpretation, not something the test proves.)
- With 9 tests per window, expect about one p < 0.05 by luck alone. The strong results (p < 0.01,
  intervals well above 1) are the trustworthy ones.

## Milestone 5: Bond math (DV01) and factor-neutral hedging

### DV01: the unit of rates risk (`src/ycpca/bonds.py`)

**DV01** = dollars gained or lost when the yield moves 1 bp. We treat each maturity as a **par
bond** (coupon = yield, price = 100, two coupons a year):

```
y = yield (decimal), n = years, f = 2
D_mod = (1 / y) * (1 - (1 + y/f)^(-f*n))       modified duration
DV01 per 100 face = D_mod * 0.01                dollars per bp
position DV01     = notional / 100 * DV01
```

Example: a 10Y par bond at 4% has D_mod = 8.18, so $10mm of it has DV01 = $8,176 per bp.
`tests/test_bonds.py` checks this against brute force: reprice the bond with the yield 1 bp lower
and 1 bp higher, and take half the price difference. They agree to 5 significant digits for every
maturity and yield tested.

As y goes to 0, (1 - (1+y/f)^(-fn)) / y tends to n, so duration = maturity. The code switches to
that limit for tiny y instead of dividing by almost zero.

### Factor exposure of a trade (`src/ycpca/hedging.py`)

If factor k's score moves by s, maturity i's yield moves by `L[i,k] * s` bp, so

```
E_k = - sum over legs i of ( q_i * DV01_i * L[i,k] )      dollars per +1 unit of factor k
```

(minus because a long bond loses when its yield rises). Hedging = choosing notionals q so the
exposures you don't want are zero:

```
two legs, kill factor k:    q_b = - q_a * DV01_a * L[a,k] / (DV01_b * L[b,k])
"DV01-neutral":             same formula with every L = 1  (assumes parallel moves)
fly, kill PC1 and PC2:      fix the belly, solve the 2 x 2 linear system for the wings
```

Exposure units: one unit of PC score per day is small. Since 2021 the daily std of the scores is
PC1 16.1, PC2 5.9, PC3 3.6. So `E_k * std(score_k)` = typical daily dollars from factor k.

### The trades (DV01s from 2026-12-09 par yields, loadings from 2021-now)

```
                                   2Y          5Y          10Y        E_PC1   E_PC2   E_PC3
1. DV01-neutral steepener       +10.0mm                  -2.41mm       -29    1,214    -496
2. PC1-neutral steepener        +10.0mm                  -2.51mm         0    1,236    -499
3. PC1/PC2-neutral fly          +11.2mm     -10.0mm      +3.53mm         0        0     407
4. 50/50 DV01-neutral fly       +11.7mm     -10.0mm      +2.81mm       169      182     368
```

Steepener: long 2Y, short 10Y. You make money when 10Y-2Y widens (positive PC2 exposure).
Fly: short the 5Y belly, long the wings. You make money when the belly cheapens vs. the wings.

### Risk backtest (`outputs/hedge_report.txt`, `outputs/hedge_comparison.png`)

Daily P&L = `- sum q_i * DV01_i * (actual change_i in bp)`, with DV01s held fixed. "var share
PCk" = the part of the P&L's variance that comes from factor k alone:
`var(E_k * score_k) / var(P&L)`.

**Steepeners: DV01-neutral vs. PC1-neutral**
```
                                  daily P&L std   level share of variance   corr with PC2
2021-now     DV01-neutral             $7,910            0.3%                    0.91
             PC1-neutral              $8,028            0.0%                    0.91
2009-2015    DV01-neutral             $8,672           61%                      0.50
             PC1-neutral              $4,686            0%                      0.82
```
- **Since 2021 it barely matters.** The 2Y and 10Y level loadings are almost equal (0.372 vs 0.357),
  so "parallel" is a good approximation and DV01-neutral is already almost level-neutral.
- **In the zero-rate era it mattered a lot.** The 2Y barely moved when rates moved (level loading
  0.18 vs 0.44 at 10Y). The DV01-neutral steepener was mostly a level bet: 61% of its risk was level
  and it only had 0.50 correlation with the slope it was supposed to trade. PC1-neutral sizing
  shorted far less 10Y ($0.93mm instead of $2.22mm), cut daily risk by 46%, and made it a real slope
  trade (correlation 0.82).
- Lesson: whether DV01-neutral is "good enough" depends on the regime, and the PCA tells you.

**Butterflies: 2s5s10s vs. a fly shaped like our PC3**
```
                                  daily P&L std   PC3 share of variance   corr with PC3
2021-now  PC1/PC2-neutral 2s5s10s     $5,741          6%                     0.25
          50/50 DV01 2s5s10s          $6,429          4%  (+18% level)       0.20
          PC1/PC2-neutral 3M/2Y/30Y  $17,782         85%                     0.92
```
- The level/slope-neutral 2s5s10s fly does remove the level and slope risk that the classic 50/50 fly
  carries (18% of the 50/50 fly's variance was level), so it's 11% less volatile.
- But it's **not a PC3 trade**: 94% of its risk is in PC4-PC10, the small "everything else" factors,
  mostly the 5Y moving on its own. Our PC3 is "bills vs 2Y-3Y", so a fly built on that shape
  (3M/2Y/30Y) tracks PC3 with correlation 0.92.
- That 3M/2Y/30Y fly is not practical, though. It needs $221mm of 3M bills (their DV01 is tiny) and
  its worst day was -$143k (2022-06-13).
- In 2009-2015 PC3 was shaped differently (peak at 7Y), and there the 2s5s10s fly did track PC3
  (correlation 0.63). Again, the factors depend on the regime.

**Out-of-sample:** hedges sized with 2021-2023 loadings still held up in 2024-now. The level
exposure stayed under 1% of variance for the steepeners and the slope correlations stayed about 0.9.

## Milestone 6: Relative value (rich/cheap) and an honest backtest

### The idea

PCA on daily changes says 3 shapes explain about 96% of how the curve moves. If so, the curve's
*level* on any day should also be close to "average curve + a mix of those 3 shapes". A maturity
that sits well off that smooth curve looks out of line:

```
actual yield ABOVE the 3-factor curve  ->  CHEAP  (it pays more than the model says it should)
actual yield BELOW the 3-factor curve  ->  RICH
```

### The math (`src/ycpca/relative_value.py`), all in bp

```
V3        = first 3 loading columns from the PCA on daily changes   (10 x 3)
m         = average yield curve over the fitting window             (10 numbers)
y_t       = the curve on day t
model_t   = m + V3 * V3^T * (y_t - m)       keep only the part of today's deviation that is
                                            a mix of level, slope and curvature
residual  = y_t - model_t                   positive = cheap, negative = rich
z         = (residual - its 60-day mean) / its 60-day std
```

`V3 * V3^T` is a projection matrix: it keeps the part of a vector that can be built from the 3
shapes and throws away the rest. Because the loadings are orthonormal, the "mix" is just
`V3^T * (y_t - m)`. That's the same formula as PCA scores, applied to levels instead of changes.

`tests/test_relative_value.py` checks it: curves built from exactly 3 shapes give residuals of 0,
and bumping the 7Y up 10 bp makes the 7Y residual positive (cheap).

### Today (2026-12-09, `outputs/rich_cheap_today.png`)

```
          residual (bp)    z
3M          -7.9         -2.2    rich
7Y         -11.8         -1.2    rich
10Y         -7.0         -2.5    rich
20Y         +4.8         +2.3    cheap
30Y        +12.6         +2.3    cheap
```
The long end (20Y, 30Y) is cheap and the 7Y-10Y sector is rich relative to a 3-factor curve. The
residual and the z can disagree. For example, the 3Y is +1.3 bp (slightly cheap vs. the model) but
z = -2.4, because it was much cheaper over the last 60 days and has richened fast. The z-score is
what the trading rule uses.

### The trading rule

```
signal:  |z| > 2 at the close of day t-1
trade:   that maturity is the belly of a PC1/PC2-neutral fly; its two neighbors are the wings
         z > 0 (cheap) -> long the belly, z < 0 (rich) -> short the belly; $10mm belly
exit:    |z| < 0.5, or after 20 trading days
costs:   0.25 bp x |DV01| of each leg, at entry and again at exit
P&L:     -sum q_i * DV01_i * change_i, starting the day AFTER the signal
```
3M and 30Y can't be bellies (no neighbor on one side).

### Avoiding look-ahead (the most important part)

A backtest is only honest if every decision uses information available at that time. The spec's
rich/cheap method fits one PCA on the whole window. That's fine for describing today, but in a
backtest it would let a 2021 trade use loadings estimated from 2026 data. So the backtest uses
**walk-forward** fits:

```
every 21 trading days:  fit PCA on the 252 days of changes that END THE DAY BEFORE
                        mean curve m = average of those same 252 days
z on day t:             uses residuals up to and including t only
trade decided at t:     entered at t's close, P&L from t+1
```
`test_no_look_ahead` proves it: it changes every yield after a cut date and checks that every
z-score up to that date stays exactly the same.

### Results, 2021-01-04 to 2026-12-09 (`outputs/rv_report.txt`, `outputs/rv_backtest.png`)

In-sample = first 70% of days (to 2025-02-26). Out-of-sample = last 30%.

**A. The rule exactly as specified**
```
                          trades  hit rate  avg/trade   total     Sharpe   max drawdown
in-sample   no costs        237     71%     $3,722     $880k      0.29      -$1.37mm
            with costs      237     56%    -$3,249    -$766k     -0.25      -$1.67mm
out-of-     no costs         92     77%     $6,231     $576k      2.32      -$90k
sample      with costs       92     64%     $1,342     $120k      0.48      -$101k
```

Two trades explain the ugly in-sample drawdown. In Dec 2021 and Jan 2022 the rule shorted the
2Y as rich, with 1Y and 3Y as wings. The 1Y and 2Y loadings on PC1 and PC2 were nearly
proportional, so the neutral wings blew up: **$537mm of 1Y** against a $10mm 2Y belly. Then the
Fed repriced 2022 hikes into the front end and those two trades lost $1.6mm combined.

**B. Same rule with a leverage limit** (skip a fly if the wings carry more than 3x the belly's
DV01; a 50/50 fly is 1x, and 90% of trades were under 1.6x)
```
in-sample   no costs        222     72%     $4,164     $922k      1.01      -$261k
            with costs      222     58%    -$1,201    -$263k     -0.29      -$574k
out-of-sample               identical to A (no signal was skipped there)
```

### What it means

- **Before costs, mean reversion is real.** 72-77% of trades make money and the gross P&L line
  climbs steadily, in-sample and out-of-sample.
- **After costs, it doesn't work over the whole period.** Whole-window net P&L is -$647k (A) /
  -$143k (B). The typical trade makes $5,000 before costs and pays $4,500 in costs. Break-even cost
  is about 0.17-0.23 bp per leg per side, below the 0.25 bp assumption.
- **The out-of-sample period is the best part** (net Sharpe 0.48). It's tempting to call that
  "it works now". But it's 92 trades over 21 months, and its gross Sharpe (2.32) is far above the
  in-sample one. More likely the last two years were calm for curve residuals than that the
  strategy improved.
- **Fat left tail:** a 70%+ hit rate can still lose money if the losers are huge. Neutral hedges
  between very similar maturities can need enormous wings. Real desks cap leverage for exactly
  this reason.
- Honest caveat on B: I added the leverage limit *after* seeing the 2022 losses, which sit in the
  in-sample period. So B's in-sample numbers are partly fitted to the data. The out-of-sample
  numbers aren't affected, because B never skipped a signal there.

## Milestone 7: The dashboard (`app/streamlit_app.py`)

Run it with `make app` and open the address Streamlit prints (usually http://localhost:8501).

### How it's wired

The dashboard does **no math of its own**. Each tab calls the same functions the scripts call:

```
Tab              functions used
Today's Curve    compute_attribution, explain_day
Factors          fit_pca
Day Explorer     compute_attribution, explain_day, load_events
Regimes          rolling_pca
Event Impact     scores, load_events, event_impact
Hedge Builder    dv01_vector, neutral_pair, neutral_butterfly, factor_exposures, trade_pnl
Rich / Cheap     residuals_from_fit, rolling_zscore, walk_forward, backtest, split_performance
```

It reads `data/processed/` (written by `make data`), so it starts in seconds and works offline.
"Refresh data from FRED" calls `build_dataset(refresh=True)`. If the download fails, it shows the
error and keeps using the cached data.

**Caching:** Streamlit reruns the whole script every time you touch a widget. To keep that fast,
the slow steps are wrapped in `@st.cache_data`. Streamlit remembers the result for each combination
of inputs (window, matrix, number of factors), so going back to settings you've used before is
instant.

### Sidebar settings and what they change

- **PCA window:** used everywhere except Regimes (always the full history, rolling) and "today's"
  attribution (always fitted up to the latest day).
- **Covariance / correlation:** changes the Factors, Day Explorer, Regimes and Event Impact tabs.
  The Hedge Builder and Rich/Cheap tabs always use covariance, because hedge ratios and residuals
  need loadings in bp.
- **Number of factors (2-5):** how many factors are shown, used in R^2, and projected out for
  rich/cheap.

Things to try:
- Set the window to 2009-2015 and look at the Hedge Builder steepener: the gap between DV01-neutral
  and PC1-neutral gets big (Milestone 5).
- Switch to correlation and watch the 3M's weight in PC3 shrink.

### Testing the app

`tests/test_app.py` uses Streamlit's `AppTest`, which runs the script without a browser. It checks
that every tab runs without an error with:
- the default settings,
- correlation + 5 factors + the butterfly,
- the full 2006-now window (where the backtest correctly says it lacks history),
- a CPI day (2022-09-13) in the Day Explorer.

## Milestone 8: Polish and reproducibility

- `scripts/build_all.py` regenerates every file in `outputs/`. Check: delete `outputs/`, run
  `make all`, and `git status` shows no changes. The pipeline is deterministic: bootstrap and
  cross-check seeds are fixed, and nothing depends on the clock except the 1-day download cache.
- A fresh clone + `make install` + `make test` passes. The committed `data/processed/` means tests
  and the dashboard work without downloading anything.
- `README.md` has the summary, key findings, charts, the method in plain-text math, how to run, and
  limitations.

Checklist from SPEC Section 11 ("common mistakes"), and where each is handled:
```
PCA on changes, not levels           fit_pca is only called on changes (levels only in Comparison 2)
demean before covariance             fit_pca subtracts column means; test_pca checks it
N x N, not T x T                     covariance_matrix returns Xc^T Xc / (T-1), shape tested
eigh, ascending order                np.linalg.eigh, then reversed; tested vs sklearn
sign convention                      fix_signs; rolling heatmap shows no flips
percent vs bp                        yields stay in %, every change/residual is * 100 to bp
look-ahead in the backtest           walk_forward + test_no_look_ahead
profits without costs / OOS split    rv_report shows with/without costs and in/out-of-sample
```
