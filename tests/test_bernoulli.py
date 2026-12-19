"""D1 Bernoulli kernel (specs/02_kernels.md; SPEC.md sec. D1; ch04 Table dd-bern; guide D1 sec. 2).

Rows: test_bernoulli_no_fp_exceptions (T8), test_bernoulli_vs_reference (1e-13 vs mpmath 110 digits),
test_bernoulli_identity (|B(x) - B(-x) + x| <= 1e-15 max(|x|, 1)), test_bernoulli_seams (1e-14),
test_bernoulli_points (1e-13), test_bernoulli_matches_derivation (T6 1e-12, SymPy series vs closed form).
The mpmath reference is computed here (0.2 s) rather than stored; same grid as ch04 F10.
"""
import functools

import mpmath as mp
import numpy as np
import pytest

from drift_diffusion_tcad.kernels.bernoulli import bernoulli, bernoulli_deriv, bernoulli_pair


def grid():
    mags = np.logspace(-12, 4, 321)
    return np.r_[-mags[::-1], 0.0, mags]


@functools.lru_cache(maxsize=1)
def reference():
    mp.mp.dps = 110
    B, dB = [], []
    for x in grid():
        if x == 0.0:
            B.append(1.0)
            dB.append(-0.5)
            continue
        xm = mp.mpf(float(x))
        em = mp.expm1(xm)
        b = xm / em
        db = (em - xm * mp.exp(xm)) / em ** 2
        B.append(float(b))
        dB.append(float(db))
    return np.array(B), np.array(dB)


def _relerr(a, b):
    a = np.asarray(a)
    b = np.asarray(b)
    out = np.zeros_like(a)
    nz = b != 0
    out[nz] = np.abs(a[nz] - b[nz]) / np.abs(b[nz])
    out[~nz] = np.abs(a[~nz])  # B and B' underflow to 0 for x > ~745
    return out


def test_bernoulli_no_fp_exceptions():
    x = np.r_[grid(), 745.0, 745.1, 1e300, -1e300, 709.9, 710.0, -709.9]
    with np.errstate(all="raise"):
        B, dB = bernoulli_pair(x)
    assert np.all(np.isfinite(B)) and np.all(np.isfinite(dB))


def test_bernoulli_vs_reference():
    Bref, dBref = reference()
    B, dB = bernoulli_pair(grid())
    assert _relerr(B, Bref).max() <= 1e-13
    assert _relerr(dB, dBref).max() <= 1e-13


def test_bernoulli_identity():
    x = grid()
    lhs = np.abs(bernoulli(x) - bernoulli(-x) + x)
    assert np.all(lhs <= 1e-15 * np.maximum(np.abs(x), 1.0))


@pytest.mark.parametrize("seam", [0.02, -0.02, 37.0, -37.0])
def test_bernoulli_seams(seam):
    below = np.nextafter(seam, -np.inf)
    above = np.nextafter(seam, np.inf)
    xs = np.array([below, seam, above])
    B, dB = bernoulli_pair(xs)
    scale_B = 1.0 if seam == -37.0 else abs(B[1])  # absolute at -37 (SPEC)
    jumpB = max(abs(B[1] - B[0]), abs(B[2] - B[1])) - abs(xs[2] - xs[0]) * abs(dB[1])
    assert jumpB / scale_B <= 1e-14
    jumpdB = max(abs(dB[1] - dB[0]), abs(dB[2] - dB[1]))
    assert jumpdB / abs(dB[1]) <= 1e-13


def test_bernoulli_points():
    xs = np.array([0.0, 1e-8, 1e-6, 1e-3])
    expB = np.array([1.0, 0.99999999500000003, 0.99999950000008331, 0.99950008333333196])
    B = bernoulli(xs)
    assert np.all(np.abs(B - expB) / expB <= 1e-13)
    mp.mp.dps = 60
    expdB = [-0.5] + [float((mp.expm1(mp.mpf(x)) - mp.mpf(x) * mp.exp(mp.mpf(x))) / mp.expm1(mp.mpf(x)) ** 2)
                      for x in xs[1:]]
    dB = bernoulli_deriv(xs)
    assert np.all(np.abs(dB - expdB) / np.abs(expdB) <= 1e-13)


def test_bernoulli_matches_derivation():
    """Series coefficients and the large-|x| forms re-derived with SymPy; package agrees to 1e-12 relative."""
    sympy = pytest.importorskip("sympy")
    x = sympy.symbols("x")
    Bs = x / (sympy.exp(x) - 1)
    ser = sympy.series(Bs, x, 0, 8).removeO()
    dser = sympy.diff(ser, x)
    f = sympy.lambdify(x, ser, "numpy")
    df = sympy.lambdify(x, dser, "numpy")
    xs = np.linspace(-0.0199, 0.0199, 41)
    assert np.max(np.abs(bernoulli(xs) - f(xs)) / np.abs(f(xs))) <= 1e-12
    assert np.max(np.abs(bernoulli_deriv(xs) - df(xs)) / np.abs(df(xs))) <= 1e-12
    # closed form in the middle branch vs SymPy evaluated at 40 digits
    for xv in (0.05, 1.0, -3.0, 20.0, 36.9):
        ref = float(Bs.subs(x, sympy.Float(xv, 40)).evalf(40))
        dref = float(sympy.diff(Bs, x).subs(x, sympy.Float(xv, 40)).evalf(40))
        assert abs(float(bernoulli(xv)) / ref - 1) <= 1e-12
        assert abs(float(bernoulli_deriv(xv)) / dref - 1) <= 1e-12
