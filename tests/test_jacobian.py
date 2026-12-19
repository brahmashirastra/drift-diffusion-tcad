"""D1 Taylor-remainder Jacobian checker (specs/02_kernels.md; SPEC.md D1 test_jacobian_taylor, T7 [3.9, 4.1]).

Kernel-level part here (Bernoulli, SG flux pair, equilibrium Poisson residual). The assembled 1D drift-diffusion
case (1e16/1e17 at 0.5 V, 11 halvings) is in tests/test_dd_jacobian.py once dd/ is on main (BOARD item).
"""
import numpy as np

from drift_diffusion_tcad.kernels.bernoulli import bernoulli_pair
from drift_diffusion_tcad.kernels.jacobian_check import check_jacobian, taylor_ratios


def _ratios_ok(ratios, n=11, lo=3.9, hi=4.1):
    good = (ratios >= lo) & (ratios <= hi)
    return int(np.sum(good[:n])) >= n


def test_taylor_bernoulli():
    x = np.array([0.5, -1.3, 2.7, 10.0, -20.0, 0.3])  # away from the seams

    def F(u):
        return bernoulli_pair(u)[0]

    def J(u):
        return np.diag(bernoulli_pair(u)[1])

    _, _, r = taylor_ratios(F, J, x, h0=1e-3, n_halvings=11)
    assert _ratios_ok(r)


def _sg(u, h=1e-6, mu=1000.0, vt=0.025852):
    """SG electron flux on 4 edges: J = mu vt / h (B(d) n_j - B(-d) n_i), d = (psi_j - psi_i)/vt."""
    psi, n = u[:5], u[5:]
    d = np.diff(psi) / vt
    Bp, dBp = bernoulli_pair(d)
    Bm, dBm = bernoulli_pair(-d)
    c = mu * vt / h
    Jn = c * (Bp * n[1:] - Bm * n[:-1])
    dd = np.zeros((4, 5))
    for i in range(4):
        dd[i, i] = -1 / vt
        dd[i, i + 1] = 1 / vt
    dJ_dd = c * (dBp * n[1:] + dBm * n[:-1])
    Jac = np.zeros((4, 10))
    Jac[:, :5] = dJ_dd[:, None] * dd
    for i in range(4):
        Jac[i, 5 + i] = -c * Bm[i]
        Jac[i, 6 + i] = c * Bp[i]
    return Jn, Jac


def test_taylor_sg_flux():
    u = np.r_[0.0, 0.03, 0.11, 0.2, 0.26, 1.0, 2.0, 5.0, 3.0, 4.0]
    _, _, r = taylor_ratios(lambda v: _sg(v)[0], lambda v: _sg(v)[1], u, h0=1e-3)
    assert _ratios_ok(r)


def test_taylor_wrong_jacobian_detected():
    """A wrong sign in one derivative drops the ratio to 2 (first order): the checker must say False."""
    u = np.r_[0.0, 0.03, 0.11, 0.2, 0.26, 1.0, 2.0, 5.0, 3.0, 4.0]

    def Jbad(v):
        J = _sg(v)[1].copy()
        J[1, 6] *= -1
        return J

    assert check_jacobian(lambda v: _sg(v)[0], lambda v: _sg(v)[1], u, h0=1e-3)
    assert not check_jacobian(lambda v: _sg(v)[0], Jbad, u, h0=1e-3)
    _, _, r = taylor_ratios(lambda v: _sg(v)[0], Jbad, u, h0=1e-3)
    assert np.all(np.abs(r[:8] - 2.0) < 0.2)
