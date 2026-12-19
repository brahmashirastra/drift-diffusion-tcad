"""D2: manufactured solutions for the box-method Poisson kernel (spec D2; SPEC.md rows test_mms_poisson_uniform,
test_mms_poisson_graded, test_mms_poisson_jittered, test_mms_quadrature_consistent; reference scripts
research/1219/tests/scripts/mms_poisson1d_uniform.py and mms_poisson1d_graded.py; class T7, T8).

Scaled nonlinear Poisson (n_i = 1, psi in thermal voltages, x in domain lengths): lam^2 psi'' = e^psi - e^-psi - C,
lam = 0.05, psi_exact = 4 tanh((x - 1/2)/0.1) + 0.3 sin 3x, C derived with SymPy. The package kernel
``solve_box_poisson`` runs with q = U_T = n_i = 1 and eps = lam^2.
"""
import numpy as np
import pytest
import sympy as sp
from tolerance import ls_order

from drift_diffusion_tcad.mesh import grid1d as g
from drift_diffusion_tcad.poisson.equilibrium1d import solve_box_poisson

LAM = 0.05


@pytest.fixture(scope="module")
def mms():
    x = sp.symbols("x")
    psi = 4 * sp.tanh((x - sp.Rational(1, 2)) / sp.Rational(1, 10)) + sp.Rational(3, 10) * sp.sin(3 * x)
    C = sp.exp(psi) - sp.exp(-psi) - LAM**2 * sp.diff(psi, x, 2)
    return sp.lambdify(x, psi, "numpy"), sp.lambdify(x, C, "numpy")


def run(xn, mms, exact_src=False):
    fpsi, fC = mms
    m = g.Mesh1D(xn)
    vol = m.vol
    Cn = g.cv_integral_doping(m, fC) if exact_src else g.node_doping(m, fC)
    ex = fpsi(xn)
    sol = solve_box_poisson(xn, LAM**2, vol, vol * Cn, {0: ex[0], len(xn) - 1: ex[-1]}, 1.0, 1.0, 1.0, tol=1e-13)
    assert sol["converged"]
    e = sol["psi"] - ex
    return np.max(np.abs(e)), np.sqrt(np.sum(vol * e**2)), sol["iterations"]


def test_mms_poisson_uniform(mms):
    """N = 80, 160, 320: least-squares order >= 1.9 (measured 2.000); Newton <= 8 iterations (5)."""
    hs, em, its = [], [], []
    for N in (80, 160, 320):
        a, b, it = run(np.linspace(0, 1, N + 1), mms)
        hs.append(1 / N)
        em.append(a)
        its.append(it)
    assert ls_order(hs, em) >= 1.9
    assert max(its) <= 8


def test_mms_poisson_graded(mms):
    """Smooth sinh grading (b = 4) and a coarse 10-cell sinh mesh subdivided: LS order over the last 3 meshes
    >= 1.9 (measured 2.004, 2.000)."""
    smap = lambda s: 0.5 + np.sinh(4 * (s - 0.5)) / (2 * np.sinh(2))  # noqa: E731
    hs, em = [], []
    for k in range(4, 7):
        xn = smap(np.linspace(0, 1, 20 * 2**k + 1))
        hs.append(np.diff(xn).max())
        em.append(run(xn, mms)[0])
    assert ls_order(hs, em) >= 1.9
    base = g.Mesh1D(smap(np.linspace(0, 1, 11)))
    hs, em = [], []
    for k in range(4, 7):
        xn = g.refine(base, 2 ** (k + 1)).x
        hs.append(np.diff(xn).max())
        em.append(run(xn, mms)[0])
    assert ls_order(hs, em) >= 1.9


def test_mms_poisson_jittered(mms):
    """Nodes jittered +-20 %, seed 1000, 7 levels: LS order over all levels >= 1.8 (measured 2.050). Single pairs
    scatter 1.18-2.76, so no single pair is gated."""
    rng = np.random.default_rng(1000)
    hs, em = [], []
    for k in range(7):
        N = 20 * 2**k
        h = 1.0 / N
        xn = np.linspace(0, 1, N + 1)
        xn[1:-1] += rng.uniform(-0.2, 0.2, N - 1) * h
        hs.append(h)
        em.append(run(xn, mms)[0])
    assert ls_order(hs, em) >= 1.8


def test_mms_quadrature_consistent(mms):
    """T8: integrating only the doping exactly (carriers lumped) is NOT the default and is worse than lumping both
    (research/1219: about 10x larger error). The default node_doping lumps the doping."""
    xn = 0.5 + np.sinh(4 * (np.linspace(0, 1, 321) - 0.5)) / (2 * np.sinh(2))
    lumped = run(xn, mms)[0]
    exact = run(xn, mms, exact_src=True)[0]
    assert exact > 3 * lumped
    fC = mms[1]
    m = g.Mesh1D(xn)
    assert np.array_equal(g.node_doping(m, fC), fC(xn))
