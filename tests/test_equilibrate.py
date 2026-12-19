"""D1 Ruiz equilibration (specs/02_kernels.md; SPEC.md D1 test_ruiz_norms, test_ruiz_solution_unchanged).

Kernel-level part on a badly scaled matrix built like the DD Jacobian (row scales spanning 1e14). The DD-Jacobian
numbers (cond 5.2e16 -> about 1e6 at 0.5 V) are checked in tests/test_dd_jacobian.py once dd/ is on main.
Per the D1 guide sec. 4 pitfall, "solution unchanged" is tested on the relative residual of both solves.
"""
import numpy as np
import scipy.sparse as sp

from drift_diffusion_tcad.kernels.equilibrate import ruiz, solve_equilibrated


def _bad_matrix(n=120, seed=3):
    rng = np.random.default_rng(seed)
    A = sp.diags([rng.uniform(1, 2, n - 1), rng.uniform(-4, -3, n), rng.uniform(1, 2, n - 1)], [-1, 0, 1]).toarray()
    rs = 10.0 ** rng.uniform(-7, 7, n)
    cs = 10.0 ** rng.uniform(-5, 5, n)
    return A * rs[:, None] * cs[None, :]


def test_ruiz_norms():
    A = _bad_matrix()
    Dr, Dc, As = ruiz(A, sweeps=100)  # synthetic 1e14 x 1e10 scale spread needs more sweeps than the DD case
    assert np.all(np.abs(np.abs(As).max(1) - 1) <= 1e-8)
    assert np.all(np.abs(np.abs(As).max(0) - 1) <= 1e-8)
    assert np.allclose(As, A * Dr[:, None] * Dc[None, :], rtol=1e-14, atol=0)
    assert np.linalg.cond(As) < 1e-6 * np.linalg.cond(A)


def test_ruiz_sparse_matches_dense():
    A = _bad_matrix()
    Dr, Dc, As = ruiz(sp.csr_matrix(A))
    Dr2, Dc2, As2 = ruiz(A)
    assert np.allclose(Dr, Dr2, rtol=1e-14) and np.allclose(Dc, Dc2, rtol=1e-14)


def test_ruiz_solution_unchanged():
    A = _bad_matrix()
    x_true = np.random.default_rng(5).standard_normal(A.shape[0])
    b = A @ x_true
    x1 = np.linalg.solve(A, b)
    x2 = solve_equilibrated(A, b)
    x3 = solve_equilibrated(sp.csr_matrix(A), b)
    for x in (x1, x2, x3):
        assert np.linalg.norm(A @ x - b) / np.linalg.norm(b) < 1e-12
    # SPEC's "update difference <= 1e3 eps cond_scaled" is inconsistent with its own measured numbers (4.1e-7 at
    # cond_scaled ~1e6 exceeds 2.2e-7); per the D1 guide sec. 4 the residual test above is the gate (NOTES-lead.md).
