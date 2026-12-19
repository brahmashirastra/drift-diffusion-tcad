"""Bernoulli function B(x) = x/(e^x - 1) and its derivative, five-branch form (D1 guide; prototype dd1d.py).

Local fallback used by the drift-diffusion assembly until the kernels module (D1) provides the shared one.
Branches: |x| < 0.02 series; 0.02 <= |x| <= 37 direct; 37 < x <= 745 x e^-x; x > 745 underflow to 0; x < -37 -x.
"""
from __future__ import annotations

import numpy as np


def bernoulli_and_derivative(x):
    """Return (B(x), dB/dx) elementwise for a float array x."""
    x = np.asarray(x, dtype=float)
    B = np.empty_like(x)
    D = np.empty_like(x)
    a = np.abs(x)
    m1 = a < 0.02
    m2 = (a >= 0.02) & (a <= 37.0)
    m3 = (x > 37.0) & (x <= 745.0)
    m4 = x > 745.0
    m5 = x < -37.0
    y = x[m1]
    B[m1] = 1.0 - y / 2.0 + y**2 / 12.0 - y**4 / 720.0 + y**6 / 30240.0
    D[m1] = -0.5 + y / 6.0 - y**3 / 180.0 + y**5 / 5040.0
    y = x[m2]
    b = y / np.expm1(y)
    B[m2] = b
    D[m2] = b * (1.0 - b) / y - b
    y = x[m3]
    B[m3] = y * np.exp(-y)
    D[m3] = (1.0 - y) * np.exp(-y)
    B[m4] = 0.0
    D[m4] = 0.0
    B[m5] = -x[m5]
    D[m5] = -1.0
    return B, D
