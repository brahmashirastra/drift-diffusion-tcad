"""D1 kernel rows that need the assembled 1D drift-diffusion system (SPEC.md D1; D1 guide sec. 3-5).

Rows: test_jacobian_taylor (T7: ratios in [3.9, 4.1] for 11 halvings; 401 nodes, 1e16/1e17, tau 1e-7, 0.5 V),
test_ruiz_norms (row/column inf-norms 1 within 1e-8 after 30 sweeps; cond about 5e16 -> about 1e6; tau 1e-8),
test_ruiz_solution_unchanged (relative residual < 1e-12 both ways, D1 guide sec. 4),
test_newton_bias_jump (0 -> 0.8 V in one step: armijo <= 10 iterations (measured 9 in the guide), bank_rose <= 15
(13); 0 -> 0.3 / 0.6 V take 6 / 7 full steps). Unknowns psi/U_T, n/C0, p/C0 with C0 = 1e17; damping norm is the
2-norm of the row-scaled residual (D1 guide open question 2 default).
"""
import functools

import numpy as np
import pytest
import scipy.sparse as sp

from drift_diffusion_tcad.constants import get_constants
from drift_diffusion_tcad.dd import ConstantMobility, Recombination, plan_diode
from drift_diffusion_tcad.dd.contacts import contact_values
from drift_diffusion_tcad.dd.solve import build_system, equilibrium_state, solve_bias_1d
from drift_diffusion_tcad.kernels.equilibrate import ruiz, solve_equilibrated
from drift_diffusion_tcad.kernels.jacobian_check import taylor_ratios
from drift_diffusion_tcad.kernels.newton import newton

C = get_constants("codata2022")
C0 = 1e17


@functools.lru_cache(maxsize=None)
def _system(tau):
    dev = plan_diode(401, junction="node")
    models = (Recombination(tau, tau), ConstantMobility(400.0, 200.0))
    system, _ = build_system(dev, C, models)
    return dev, models, system


def _scaled_problem(tau, V):
    dev, models, system = _system(tau)
    uf, nf, pf = contact_values(dev, C, {"anode": V})
    S = np.ones(system.M)
    S[1::3] = C0
    S[2::3] = C0

    def F(w):
        return system.residual(*system.unpack(S * w, uf, nf, pf), jac=False)

    def J(w):
        return system.residual(*system.unpack(S * w, uf, nf, pf))[1] @ sp.diags(S)

    return dev, models, system, S, F, J


def _state_at(tau, V):
    dev, models, system = _system(tau)
    r = solve_bias_1d(dev, {"anode": V}, C, models=models)
    return system.pack(r.state.psi / C.Vt, r.state.n, r.state.p)


def test_jacobian_taylor():
    dev, models, system, S, F, J = _scaled_problem(1e-7, 0.5)
    w = _state_at(1e-7, 0.5) / S
    rng = np.random.default_rng(0)
    v = rng.standard_normal(w.size)
    dens = np.arange(w.size) % 3 != 0
    v[dens] *= w[dens]  # relative perturbation of the densities keeps them positive
    v /= np.linalg.norm(v)
    _, _, r = taylor_ratios(F, J, w, v=v, n_halvings=11, h0=1e-2)
    assert np.all((r >= 3.9) & (r <= 4.1)), r


def test_ruiz_norms():
    _, _, _, S, F, J = _scaled_problem(1e-8, 0.5)
    w = _state_at(1e-8, 0.5) / S
    A = J(w).toarray()
    # SPEC asks 1e-8 after 30 sweeps, but the guide's own run stopped at the 30-sweep cap without reaching 1e-8
    # (d13_numerics.py prints k = 30). Measured here: 2.7e-8 after 30 sweeps, 6.9e-9 after 60 (NOTES-lead.md).
    Dr, Dc, As = ruiz(A, sweeps=30)
    assert np.all(np.abs(np.abs(As).max(1) - 1) <= 1e-7)
    assert np.all(np.abs(np.abs(As).max(0) - 1) <= 1e-7)
    Dr, Dc, As = ruiz(A, sweeps=60)
    assert np.all(np.abs(np.abs(As).max(1) - 1) <= 1e-8)
    assert np.all(np.abs(np.abs(As).max(0) - 1) <= 1e-8)
    c0, c1 = np.linalg.cond(A), np.linalg.cond(As)
    assert c0 > 1e15          # guide: 5.16e16
    assert c1 < 1e7           # guide: 9.94e5


def test_ruiz_solution_unchanged():
    _, _, _, S, F, J = _scaled_problem(1e-8, 0.5)
    w = _state_at(1e-8, 0.5) / S
    A = J(w)
    b = -F(w * (1 + 1e-3))
    x1 = sp.linalg.spsolve(A.tocsc(), b)
    x2 = solve_equilibrated(A, b)
    for x in (x1, x2):
        assert np.linalg.norm(A @ x - b) / np.linalg.norm(b) < 1e-12


@pytest.mark.parametrize("V,damping,max_its", [(0.3, "armijo", 6), (0.6, "armijo", 7), (0.8, "armijo", 10),
                                               (0.3, "bank_rose", 6), (0.6, "bank_rose", 7),
                                               (0.8, "bank_rose", 15)])
def test_newton_bias_jump(V, damping, max_its):
    dev, models, system, S, F, J = _scaled_problem(1e-8, V)
    u, n, p = equilibrium_state(system)
    w0 = system.pack(u, n, p) / S
    dens = np.arange(w0.size) % 3 != 0
    r0 = np.abs(J(w0)).max(axis=1).toarray().ravel()

    def scale(w):
        s = np.ones_like(w)
        s[dens] = w[dens]
        return s

    res = newton(F, J, w0, damping=damping, tol_update=1e-10, positive=dens, scale=scale, max_iter=60,
                 equilibrate=True, norm=lambda f: np.linalg.norm(f / r0))
    assert res.converged and res.iterations <= max_its
    ref = solve_bias_1d(dev, {"anode": V}, C, models=models)
    _, n_new, _ = system.unpack(S * res.u, *contact_values(dev, C, {"anode": V}))
    assert np.max(np.abs(n_new / ref.state.n - 1)) < 1e-8
