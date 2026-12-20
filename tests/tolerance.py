"""Tolerance classes T1-T11 (tests/SPEC.md sec. 0). Import in tests: ``from tolerance import ...``.

T1 exact transcription; T2 half a unit in the last quoted digit; T3 relative 2.5 %; T6 identity relative 1e-10
(or tighter); T7 convergence order within 0.2 of nominal (or a stated floor); T8 direction/refusal (exact);
T9a DEVSIM float128 parity relative 1e-9 on current, 1e-12 V on potential; T9b max(1e-6|I|, 10 x DEVSIM spread);
T10 mesh-converged reference relative 1e-4; T11 measured, within 2 combined sigma.
"""
from __future__ import annotations

import math

import numpy as np


def assert_T1(value, expected):
    """Exact transcription."""
    assert value == expected, f"T1: {value!r} != {expected!r}"


def assert_T2(value: float, quoted: str):
    """Value agrees with a quoted decimal string to half a unit in its last digit."""
    s = quoted.strip().lower()
    mant = s.split("e")[0]
    exp = int(s.split("e")[1]) if "e" in s else 0
    decimals = len(mant.split(".")[1]) if "." in mant else 0
    half = 0.5 * 10.0 ** (exp - decimals)
    assert abs(value - float(quoted)) <= half * (1 + 1e-12), f"T2: {value!r} vs {quoted} (half unit {half:g})"


def assert_rel(value, expected, rtol, label=""):
    """Element-wise relative tolerance |v - e| <= rtol |e| (expected must be nonzero)."""
    v = np.asarray(value, dtype=float)
    e = np.asarray(expected, dtype=float)
    err = np.max(np.abs(v - e) / np.abs(e))
    assert err <= rtol, f"{label} rel err {err:.3e} > {rtol:.1e}"


def assert_abs(value, expected, atol, label=""):
    v = np.asarray(value, dtype=float)
    e = np.asarray(expected, dtype=float)
    err = np.max(np.abs(v - e))
    assert err <= atol, f"{label} abs err {err:.3e} > {atol:.1e}"


def assert_T3(value, expected):
    assert_rel(value, expected, 0.025, "T3")


def assert_T6(value, expected, rtol=1e-10):
    assert_rel(value, expected, rtol, "T6")


def observed_order(h, err):
    """Pairwise observed orders log(e_i/e_{i+1}) / log(h_i/h_{i+1})."""
    h = np.asarray(h, float)
    e = np.asarray(err, float)
    return np.log(e[:-1] / e[1:]) / np.log(h[:-1] / h[1:])


def ls_order(h, err):
    """Least-squares slope of log(err) vs log(h)."""
    return float(np.polyfit(np.log(np.asarray(h, float)), np.log(np.asarray(err, float)), 1)[0])


def assert_T7(order, nominal, floor=None, width=0.2):
    o = np.atleast_1d(np.asarray(order, float))
    if floor is not None:
        assert np.all(o >= floor), f"T7: order {o} below floor {floor}"
    else:
        assert np.all(np.abs(o - nominal) <= width), f"T7: order {o} not within {width} of {nominal}"


def assert_T9a_current(value, expected):
    assert_rel(value, expected, 1e-9, "T9a current")


def assert_T9a_potential(value, expected):
    assert_abs(value, expected, 1e-12, "T9a potential")


def assert_T9b(value, expected, spread=0.0):
    v = np.asarray(value, float)
    e = np.asarray(expected, float)
    tol = np.maximum(1e-6 * np.abs(e), 10.0 * np.asarray(spread, float))
    assert np.all(np.abs(v - e) <= tol), f"T9b: max excess {np.max(np.abs(v - e) - tol):.3e}"


def assert_T10(value, expected):
    assert_rel(value, expected, 1e-4, "T10")


def within_T11(value, expected, sigma_model, sigma_meas):
    """True when within 2 combined sigma (T11 rows report, not fail, until the maintainer decides)."""
    return abs(value - expected) <= 2.0 * math.hypot(sigma_model, sigma_meas)
