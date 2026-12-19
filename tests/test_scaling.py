"""D0 Markowich scaling (specs/01_units_scaling.md; SPEC.md sec. D0).

Rows: test_scaling_round_trip (T6 1e-15), test_scaled_span (0.01 decade), test_psi_block_condition_ratio (T6 1e-8,
Dirichlet nodes eliminated), test_dirichlet_unit_rows_break_invariance (documents D0 guide P1, T8),
test_markowich_benchmark_numbers (D0 guide sec. 3: lambda^2 1.0447e-5, delta^2 1e-7).
"""
import numpy as np
from tolerance import assert_abs, assert_rel

from drift_diffusion_tcad.constants import contact_potential, get_constants
from drift_diffusion_tcad.scaling import Scale


def test_scaling_round_trip():
    rng = np.random.default_rng(1)
    c = get_constants()
    s = Scale.for_device(4e-4, 1e17, c)
    x = rng.uniform(0, 4e-4, 200)
    psi = rng.uniform(-1.2, 1.2, 200)
    n = 10.0 ** rng.uniform(2, 18, 200)
    p = 10.0 ** rng.uniform(2, 18, 200)
    back = s.unscale(*s.scale(x, psi, n, p))
    for a, b in zip(back, (x, psi, n, p)):
        assert_rel(a, b, 1e-15)


def _graded(L, n, h0):
    s = np.linspace(-1, 1, n)
    k = np.arcsinh(L / 2 / (h0 * (n / 2)))
    return np.sinh(k * s) / np.sinh(k) * L / 2


def _psi_block(x, N, consts):
    """Equilibrium psi-block Jacobian (physical units, rows = flux balance in C/cm^2 per V), interior nodes only."""
    eps = consts.eps_si_abs
    q, vt, ni = consts.q, consts.Vt, consts.ni
    h = np.diff(x)
    vol = np.r_[h[0] / 2, (h[1:] + h[:-1]) / 2, h[-1] / 2]
    psi = np.interp(x, x[[0, -1]], contact_potential(N[[0, -1]], consts))
    psi = vt * np.arcsinh(N / (2 * ni))
    m = len(x)
    for _ in range(200):
        n = ni * np.exp(psi / vt)
        p = ni * np.exp(-psi / vt)
        F = np.zeros(m)
        fl = eps * np.diff(psi) / h
        F[:-1] += fl
        F[1:] -= fl
        F += q * vol * (p - n + N)
        A = np.zeros((m, m))
        i = np.arange(m - 1)
        A[i, i] -= eps / h
        A[i + 1, i + 1] -= eps / h
        A[i, i + 1] += eps / h
        A[i + 1, i] += eps / h
        A[np.diag_indices(m)] += -q * vol * (n + p) / vt
        Ai = A[1:-1, 1:-1]
        d = np.linalg.solve(Ai, -F[1:-1])
        psi[1:-1] += np.clip(d, -0.5, 0.5)
        if np.abs(d).max() < 1e-14:
            break
    return psi, A


def test_scaled_span():
    c = get_constants()
    x = _graded(2e-4, 201, 2e-8)
    N = np.where(x < 0, -1e18, 1e18)
    psi, _ = _psi_block(x, N, c)
    n = c.ni * np.exp(psi / c.Vt)
    p = c.ni * np.exp(-psi / c.Vt)
    v = np.r_[n, p]
    for sc in (c.ni, 1e18):  # De Mari (n_i) and Markowich (C0) scalings
        span = np.log10((v / sc).max() / (v / sc).min())
        assert_abs(span, 16.00, 0.01)


def test_psi_block_condition_ratio():
    """Interior psi block (Dirichlet nodes eliminated): physical vs Markowich-scaled condition ratio 1 within 1e-8."""
    c = get_constants()
    x = _graded(2e-4, 201, 2e-8)
    N = np.where(x < 0, -1e18, 1e18)
    _, A = _psi_block(x, N, c)
    Ai = A[1:-1, 1:-1]
    s = Scale.for_device(2e-4, 1e18, c)
    # Markowich: unknown psi^ = psi/U_T, equations divided by q C0 L -> J^ = J * U_T / (q C0 L)
    As = Ai * (s.Vt / (c.q * s.C0 * s.L))
    LD = np.sqrt(c.eps_si_abs * c.Vt / (c.q * c.ni))
    Ad = Ai * (c.Vt / (c.q * c.ni * LD))  # De Mari
    cp, cs, cd = np.linalg.cond(Ai), np.linalg.cond(As), np.linalg.cond(Ad)
    assert_abs(cp / cs, 1.0, 1e-8)
    assert_abs(cs / cd, 1.0, 1e-8)


def test_dirichlet_unit_rows_break_invariance():
    """D0 guide P1: unit Dirichlet rows make the condition number depend on the scaling (ratio far from 1)."""
    c = get_constants()
    x = _graded(2e-4, 201, 2e-8)
    N = np.where(x < 0, -1e18, 1e18)
    _, A = _psi_block(x, N, c)
    s1 = c.Vt / (c.q * 1e18 * 2e-4)
    LD = np.sqrt(c.eps_si_abs * c.Vt / (c.q * c.ni))
    s2 = c.Vt / (c.q * c.ni * LD)

    def with_unit_rows(M):
        M = M.copy()
        M[0, :] = 0
        M[-1, :] = 0
        M[0, 0] = M[-1, -1] = 1.0
        return M

    r = np.linalg.cond(with_unit_rows(A * s1)) / np.linalg.cond(with_unit_rows(A * s2))
    assert abs(r - 1.0) > 0.05


def test_markowich_benchmark_numbers():
    c = get_constants()
    s = Scale.for_device(4e-4, 1e17, c)
    assert_rel(s.lambda2(c.eps_si_abs, c.q), 1.0447e-5, 5e-5)
    assert_rel(s.delta2(c.ni), 1e-7, 1e-15)
