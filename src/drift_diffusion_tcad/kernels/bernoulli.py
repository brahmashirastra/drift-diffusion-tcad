"""Bernoulli function B(x) = x / (exp(x) - 1) and its derivative (D1; ch04 Table dd-bern, D1 guide sec. 2).

Branches (seams at |x| = 0.02, 37, 745):
  |x| < 0.02:        B = 1 - x/2 + x^2/12 - x^4/720 + x^6/30240,  B' = -1/2 + x/6 - x^3/180 + x^5/5040
  0.02 <= |x| <= 37: B = x / expm1(x),                              B' = B (1 - B) / x - B
  37 < x <= 745:     B = x e^-x,                                     B' = (1 - x) e^-x
  x > 745:           B = 0,                                          B' = 0
  x < -37:           B = -x,                                         B' = -1
No floating-point exception for any finite x (np.errstate(all="raise") safe). Identity B(-x) = B(x) + x.
"""
from __future__ import annotations

import numpy as np

SEAM_SMALL = 0.02
SEAM_LARGE = 37.0
SEAM_UNDERFLOW = 745.0


def bernoulli_pair(x):
    """Return (B(x), B'(x)) as float arrays (scalars give 0-d arrays)."""
    x = np.asarray(x, dtype=float)
    B = np.empty_like(x)
    dB = np.empty_like(x)
    ax = np.abs(x)
    small = ax < SEAM_SMALL
    mid = (~small) & (ax <= SEAM_LARGE)
    big = x > SEAM_LARGE
    neg = x < -SEAM_LARGE
    if np.any(small):
        s = x[small]
        s2 = s * s
        B[small] = 1.0 - s / 2.0 + s2 * (1.0 / 12.0 - s2 * (1.0 / 720.0 - s2 / 30240.0))
        dB[small] = -0.5 + s * (1.0 / 6.0 - s2 * (1.0 / 180.0 - s2 / 5040.0))
    if np.any(mid):
        m = x[mid]
        b = m / np.expm1(m)
        B[mid] = b
        dB[mid] = b * (1.0 - b) / m - b
    if np.any(big):
        g = x[big]
        under = g > SEAM_UNDERFLOW
        with np.errstate(under="ignore"):  # gradual underflow to subnormals near x = 708-745 is harmless
            e = np.exp(-np.where(under, 0.0, g))
            B[big] = np.where(under, 0.0, g * e)
            dB[big] = np.where(under, 0.0, (1.0 - g) * e)
    if np.any(neg):
        B[neg] = -x[neg]
        dB[neg] = -1.0
    return B, dB


def bernoulli(x):
    """B(x) = x / (exp(x) - 1), B(0) = 1."""
    return bernoulli_pair(x)[0]


def bernoulli_deriv(x):
    """dB/dx."""
    return bernoulli_pair(x)[1]
