"""D3 manufactured-solution tests through the package's own assembly and Newton (spec D3; tests/SPEC.md D3 rows).

Rows: test_mms_coupled_dd (research/1219/tests/scripts/mms_coupled_dd1d.py: psi, n, p manufactured, SRH,
N = 80, 160, 320; LS order >= 1.9 for each variable, measured 2.000-2.010; Newton <= 6 iterations), and the SG
continuity cases from mms_sg_continuity1d.py: test_mms_sg_strong_field (tanh psi, A = 20, N = 160, 320, 640, order
>= 1.9), test_mms_sg_uniform_field (uniform field, only meshes with <= 1 U_T drop per cell), test_mms_sg_minority_precision
(n = exp(psi - phi), A = 20; error / peak n and relative error, both order >= 1.9 with the package's per-node
density scaling). Sources are derived symbolically here (SymPy), independent of the code under test.
Scaled units: constants with q = k = T = n_i = 1 so U_T = 1, eps = lambda^2, D = mu = 1, tau = 1.
"""
import numpy as np
import scipy.sparse as sps
import scipy.sparse.linalg as spla
import sympy as sp_
from tolerance import ls_order

from drift_diffusion_tcad.constants import Constants
from drift_diffusion_tcad.dd.newton import newton_solve
from drift_diffusion_tcad.dd.solve import build_system
from drift_diffusion_tcad.mesh.grid1d import Mesh1D
from drift_diffusion_tcad.physics.mobility import constant
from drift_diffusion_tcad.physics.recombination import srh
from drift_diffusion_tcad.structure import Contact, Device1D

LAM = 0.1
UNIT = Constants(mode="mms_scaled", q=1.0, k=1.0, eps0=1.0, eps_si=LAM**2, eps_ox=1.0, ni=1.0, T=1.0)


def _coupled_mms():
    x = sp_.symbols("x")
    psi = 3 * sp_.tanh((x - sp_.Rational(1, 2)) / sp_.Rational(1, 10))
    C = 10 * sp_.tanh((x - sp_.Rational(1, 2)) / sp_.Rational(1, 20))
    n = sp_.exp(psi) * (1 + x / 2)
    p = sp_.exp(-psi) * (1 + sp_.Rational(3, 10) * sp_.cos(sp_.pi * x))
    R = (n * p - 1) / (n + p + 2)
    Spsi = LAM**2 * sp_.diff(psi, x, 2) - (n - p - C)
    Sn = sp_.diff(sp_.diff(n, x) - n * sp_.diff(psi, x), x) - R
    Sp = sp_.diff(sp_.diff(p, x) + p * sp_.diff(psi, x), x) - R
    return [sp_.lambdify(x, e, "numpy") for e in (psi, n, p, C, Spsi, Sn, Sp)]


class _ScaledSRH:
    """physics.recombination.srh in the scaled units (tau = 1, n1 = p1 = n_i = 1); None = off. ModelSet.check
    refuses these unit constants (n_i bundle check), so the MMS runs pass duck-typed (rec, mob) objects."""

    def __init__(self, on=True):
        self.on = on

    def rate(self, n, p, ni):
        if not self.on:
            z = np.zeros_like(n)
            return z, z, z
        return srh(n, p, UNIT, 1.0, 1.0)


class _UnitMobility:
    def edge(self, Nd_e, Na_e):
        return constant(Nd_e + Na_e, UNIT, "n", 1.0), constant(Nd_e + Na_e, UNIT, "p", 1.0)


def _system(xn, C, tau=1.0):
    dev = Device1D(Mesh1D(xn), np.maximum(C, 0), np.maximum(-C, 0), [Contact("a", 0), Contact("b", len(xn) - 1)])
    return build_system(dev, UNIT, (_ScaledSRH(tau is not None), _UnitMobility()))[0]


def test_mms_coupled_dd():
    fpsi, fn, fp, fC, fSpsi, fSn, fSp = _coupled_mms()
    hs, errs, its = [], [], []
    for N in (80, 160, 320):
        xn = np.linspace(0, 1, N + 1)
        s = _system(xn, fC(xn))
        s.source = (fSpsi(xn), fSn(xn), fSp(xn))
        ex = (fpsi(xn), fn(xn), fp(xn))
        pert = 1 + 0.05 * np.sin(7 * np.pi * xn)
        z = s.pack(ex[0] * pert, ex[1] * pert, ex[2] * pert)
        z, info = newton_solve(s, z, *ex, tol=1e-12)
        u, n, p = s.unpack(z, *ex)
        errs.append([np.max(np.abs(u - ex[0])), np.max(np.abs(n / ex[1] - 1)), np.max(np.abs(p / ex[2] - 1))])
        hs.append(1.0 / N)
        its.append(info.iterations)
    errs = np.array(errs)
    for k in range(3):
        assert ls_order(hs, errs[:, k]) >= 1.9, (k, errs[:, k])
    assert max(its) <= 6, its


def _sg_case(A, var, N, solve_for="n"):
    """Electron continuity only, given psi: (n' - n psi')' = -G, Dirichlet n at both ends; returns errors."""
    x = sp_.symbols("x")
    psi = 2 * A * x if var == "U" else A * sp_.tanh((x - sp_.Rational(1, 2)) / sp_.Rational(1, 20))
    if var == "Q":
        n = sp_.exp(psi - (2 * x + sp_.Rational(3, 10) * sp_.sin(2 * sp_.pi * x)))
    else:
        n = 1 + sp_.sin(2 * sp_.pi * x) / 2 + sp_.Rational(3, 10) * x
    Sn = sp_.diff(sp_.diff(n, x) - n * sp_.diff(psi, x), x)
    fpsi, fn, fS = (sp_.lambdify(x, e, "numpy") for e in (psi, n, Sn))
    xn = np.linspace(0, 1, N + 1)
    s = _system(xn, np.zeros_like(xn), tau=None)
    psi_n = fpsi(xn) * np.ones_like(xn)
    n_ex = fn(xn) * np.ones_like(xn)
    p_any = np.ones_like(xn)
    s.source = (np.zeros_like(xn), fS(xn) * np.ones_like(xn), np.zeros_like(xn))
    # electron block only (psi and p frozen): Newton on n with the package's per-node density column scaling
    n = n_ex * (1 + 0.05 * np.sin(5 * np.pi * xn))
    n[[0, -1]] = n_ex[[0, -1]]
    for _ in range(40):
        F, Jm = s.residual(psi_n, n, p_any)
        Jn = Jm.tocsr()[1::3, 1::3] @ sps.diags(n[1:-1])
        r = np.abs(Jn).max(axis=1).toarray().ravel()
        y = spla.spsolve((sps.diags(1 / r) @ Jn).tocsc(), -F[1::3] / r)
        n[1:-1] *= 1 + y
        if np.max(np.abs(y)) < 1e-14:
            break
    drop = A * (1.0 / N) / 0.05 if var != "U" else 2 * A / N
    return np.max(np.abs(n / n_ex - 1)), np.max(np.abs(n - n_ex)) / np.max(n_ex), drop


def test_mms_sg_strong_field():
    Ns = (160, 320, 640)
    e = [_sg_case(20, "T", N)[0] for N in Ns]
    assert ls_order([1 / N for N in Ns], e) >= 1.9, e


def test_mms_sg_uniform_field():
    """Uniform field 2A = 40 U_T: meshes with <= 1 U_T per cell are second order."""
    Ns = (40, 80, 160, 320)
    res = [_sg_case(20, "U", N) for N in Ns]
    assert all(r[2] <= 1.0 for r in res)
    assert ls_order([1 / N for N in Ns], [r[0] for r in res]) >= 1.9


def test_mms_sg_minority_precision():
    """n = exp(psi - phi), A = 20 (n spans e^-20 .. e^20): relative and peak-normalised errors both order >= 1.9."""
    Ns = (160, 320, 640)
    res = [_sg_case(20, "Q", N) for N in Ns]
    h = [1 / N for N in Ns]
    assert ls_order(h, [r[0] for r in res]) >= 1.9, [r[0] for r in res]
    assert ls_order(h, [r[1] for r in res]) >= 1.9, [r[1] for r in res]
