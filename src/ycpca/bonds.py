"""Bond math: price, modified duration and DV01 of a par bond.

Concept (plain language)
------------------------
When yields rise, bond prices fall. DV01 ("dollar value of one basis point") says by HOW
MUCH: the dollars you lose if the yield rises by 1 bp (0.01%). It's the basic unit of risk
on a rates desk. A 10-year bond has a much bigger DV01 than a 2-year bond, because its cash
flows are further away and more sensitive to the discount rate.

Simplification (deliberate): we treat each maturity as a PAR BOND, meaning
    coupon rate = yield,  price = 100,  coupons paid twice a year (f = 2).
Constant-maturity yields are par yields, so this is the natural bond to attach to them.
Real Treasuries trade away from par and age day by day; we ignore that here.

The math, in plain text
-----------------------
    y = yield in decimal (0.045), n = years to maturity, f = 2 payments per year
    v = 1 / (1 + y/f)                 (one-period discount factor)
    N = f * n                         (number of coupon periods)

    Price of a bond with coupon rate c (per 100 face):
        P(y) = 100 * (c / y) * (1 - v^N)  +  100 * v^N
             = (present value of all coupons) + (present value of the 100 at the end)
        If c = y this gives exactly 100: that's what "par" means.

    Modified duration of a par bond (the % price change per 1.00 change in yield):
        D_mod = (1 / y) * (1 - (1 + y/f)^(-f*n))
        As y -> 0 this tends to n (no discounting: duration = maturity).

    DV01 per 100 face:        DV01 = D_mod * 100 * 0.0001 = D_mod * 0.01   (dollars per bp)
    DV01 of a position:       position_DV01 = notional / 100 * DV01
"""

from __future__ import annotations

import numpy as np

SMALL_Y = 1e-8  # below this, use the y -> 0 limit to avoid dividing by ~0


def price(coupon, y, n, f: int = 2):
    """Price per 100 face of a bond paying `coupon` (decimal, annual) at yield `y` (decimal)."""
    y = np.asarray(y, dtype=float)
    N = f * np.asarray(n, dtype=float)
    v = 1.0 / (1.0 + y / f)
    with np.errstate(divide="ignore", invalid="ignore"):
        coupons = np.where(
            np.abs(y) < SMALL_Y,
            100.0 * coupon / f * N,  # no discounting: just add up the coupons
            100.0 * (coupon / y) * (1.0 - v**N),
        )
    return coupons + 100.0 * v**N


def modified_duration_par(y, n, f: int = 2):
    """Modified duration of a par bond. Works on scalars or numpy arrays."""
    y = np.asarray(y, dtype=float)
    n = np.asarray(n, dtype=float)
    safe_y = np.where(np.abs(y) < SMALL_Y, 1.0, y)  # placeholder, replaced by the limit below
    d = (1.0 / safe_y) * (1.0 - (1.0 + safe_y / f) ** (-f * n))
    return np.where(np.abs(y) < SMALL_Y, n, d)


def dv01_per_100(y, n, f: int = 2):
    """Dollars gained/lost per 100 face for a 1 bp yield move (par bond)."""
    return modified_duration_par(y, n, f) * 0.01


def dv01_per_dollar(y, n, f: int = 2):
    """DV01 per $1 of face (handy for notionals in dollars): position DV01 = notional * this."""
    return dv01_per_100(y, n, f) / 100.0


def position_dv01(notional, y, n, f: int = 2):
    """DV01 of a position with `notional` dollars of face value."""
    return np.asarray(notional, dtype=float) / 100.0 * dv01_per_100(y, n, f)


def dv01_brute_force(y, n, f: int = 2, bump_bp: float = 1.0):
    """DV01 per 100 by repricing: (P(y - 1bp) - P(y + 1bp)) / 2, coupon fixed at y."""
    h = bump_bp * 1e-4
    return (price(y, y - h, n, f) - price(y, y + h, n, f)) / (2 * bump_bp)
