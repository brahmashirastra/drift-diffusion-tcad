"""D6 2D drift-diffusion manufactured solution through the package's own 2D assembly and the 1D Newton.

Proposed SPEC row test_mms_dd2d (the 2D analogue of D3's test_mms_coupled_dd): psi, n, p manufactured in x and y
with SRH, sources derived here with SymPy (independent of the code), Dirichlet on the whole boundary; meshes
N = 32, 64, 128 uniform (measured orders 1.95, 1.96, 1.97) and nested sinh-graded (2.001, 2.000, 2.000): LS order >= 1.9
for psi, n/n_ex and p/p_ex.
Scaled units as in tests/test_mms_dd.py: q = k = T = n_i = 1 (U_T = 1), eps = lambda^2, mu = D = 1, tau = 1.
"""
import numpy as np
import pytest
import sympy as sp_
from tolerance import ls_order

from drift_diffusion_tcad.constants import Constants
from drift_diffusion_tcad.dd.assemble2d import DDSystem2D
from drift_diffusion_tcad.dd.newton import newton_solve
from drift_diffusion_tcad.mesh.grid2d import Mesh2D
from drift_diffusion_tcad.physics.mobility import constant
from drift_diffusion_tcad.physics.recombination import srh
from drift_diffusion_tcad.structure2d import Contact2D, Device2D

LAM = 0.1
UNIT = Constants(mode="mms_scaled", q=1.0, k=1.0, eps0=1.0, eps_si=LAM**2, eps_ox=1.0, ni=1.0, T=1.0)


def _mms():
    x, y = sp_.symbols("x y")
    psi = 3 * sp_.tanh((x - sp_.Rational(1, 2)) / sp_.Rational(1, 10)) * (1 + sp_.Rational(1, 5) * y)
    C = 10 * sp_.tanh((x - sp_.Rational(1, 2)) / sp_.Rational(1, 20)) + 2 * y
    n = sp_.exp(psi) * (1 + x / 2) * (1 + sp_.Rational(3, 10) * y * y)
    p = sp_.exp(-psi) * (1 + sp_.Rational(3, 10) * sp_.cos(sp_.pi * x)) * (1 + sp_.Rational(1, 5) * sp_.sin(sp_.pi * y))
    R = (n * p - 1) / (n + p + 2)

    def div(fx, fy):
        return sp_.diff(fx, x) + sp_.diff(fy, y)

    Spsi = LAM**2 * div(sp_.diff(psi, x), sp_.diff(psi, y)) - (n - p - C)
    Sn = div(sp_.diff(n, x) - n * sp_.diff(psi, x), sp_.diff(n, y) - n * sp_.diff(psi, y)) - R
    Sp = div(sp_.diff(p, x) + p * sp_.diff(psi, x), sp_.diff(p, y) + p * sp_.diff(psi, y)) - R
    return [sp_.lambdify((x, y), e, "numpy") for e in (psi, n, p, C, Spsi, Sn, Sp)]


class _SRH:
    def rate(self, n, p, ni):
        return srh(n, p, UNIT, 1.0, 1.0)


class _Mob:
    def edge(self, Nd_e, Na_e):
        return constant(Nd_e + Na_e, UNIT, "n", 1.0), constant(Nd_e + Na_e, UNIT, "p", 1.0)


def _solve(xs, ys, f):
    fpsi, fn, fp, fC, fS, fSn, fSp = f
    m = Mesh2D(xs, ys)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    C = fC(X, Y)
    cts = [Contact2D("l", m.nodes_where(x=xs[0])), Contact2D("r", m.nodes_where(x=xs[-1])),
           Contact2D("b", m.nodes_where(y=ys[0], xlo=xs[1], xhi=xs[-2])),
           Contact2D("t", m.nodes_where(y=ys[-1], xlo=xs[1], xhi=xs[-2]))]
    s = DDSystem2D(Device2D(m, np.maximum(C, 0), np.maximum(-C, 0), cts), UNIT, _SRH(), _Mob())
    Xr, Yr = X.ravel(), Y.ravel()
    s.source = (fS(Xr, Yr), fSn(Xr, Yr), fSp(Xr, Yr))
    ex = (fpsi(Xr, Yr), fn(Xr, Yr), fp(Xr, Yr))
    pert = 1 + 0.05 * np.sin(7 * np.pi * Xr) * np.cos(3 * np.pi * Yr)
    z = s.pack(ex[0] * pert, ex[1] * pert, ex[2] * pert)
    z, info = newton_solve(s, z, *ex, tol=1e-12)
    u, n, p = s.unpack(z, *ex)
    return [np.max(np.abs(u - ex[0])), np.max(np.abs(n / ex[1] - 1)), np.max(np.abs(p / ex[2] - 1))], info.iterations


@pytest.mark.medium
def test_mms_dd2d_uniform():
    f = _mms()
    hs, errs = [], []
    for N in (32, 64, 128):
        g = np.linspace(0, 1, N + 1)
        e, its = _solve(g, g, f)
        assert its <= 8
        hs.append(1.0 / N)
        errs.append(e)
    errs = np.array(errs)
    for k in range(3):
        assert ls_order(hs, errs[:, k]) >= 1.9


@pytest.mark.medium
def test_mms_dd2d_graded():
    """Nested sinh-graded lines (fine at the x = 0.5 layer, coarse at the ends, fixed grading): still order 2."""
    f = _mms()
    hs, errs = [], []
    for N in (32, 64, 128):
        s = np.linspace(-1, 1, N + 1)
        xs = 0.5 + 0.5 * np.sinh(2.0 * s) / np.sinh(2.0)
        ys = np.linspace(0, 1, N // 2 + 1)
        e, _ = _solve(xs, ys, f)
        hs.append(1.0 / N)
        errs.append(e)
    errs = np.array(errs)
    for k in range(3):
        assert ls_order(hs, errs[:, k]) >= 1.9
