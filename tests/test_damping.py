"""D1 damping: armijo and bank_rose (specs/02_kernels.md; SPEC.md D1 rows test_armijo_sequence (exact),
test_bank_rose_rules (exact; Bank-Rose eq. 2.1, 3.1), and the generic Newton driver.
test_newton_bias_jump (1e16/1e17, 0 -> 0.8 V) lives in tests/test_dd_damping.py once dd/ is on main.
"""
import numpy as np
import pytest

from drift_diffusion_tcad.errors import ConvergenceError
from drift_diffusion_tcad.kernels.damping import BankRose, armijo, positivity_cap
from drift_diffusion_tcad.kernels.newton import newton


def _atan_steps(n=12):
    g = lambda u: np.atleast_1d(np.arctan(u))  # noqa: E731
    u = np.array([10.0])
    ts = []
    for _ in range(n):
        du = -np.arctan(u) * (1 + u ** 2)
        t, u, _ = armijo(g, u, du, c1=1e-4)
        ts.append(t)
    return ts, u


def test_armijo_sequence():
    ts, u = _atan_steps()
    assert ts[:5] == [0.125, 0.125, 0.25, 0.25, 1.0]
    assert all(t == 1.0 for t in ts[4:])
    assert abs(u[0]) < 1e-12


def test_armijo_floor_raises():
    g = lambda u: np.atleast_1d(u * u + 1.0)  # noqa: E731  no root: any step uphill
    with pytest.raises(ConvergenceError):
        armijo(g, np.array([0.0]), np.array([1.0]), max_halvings=5)


def test_positivity_cap():
    assert positivity_cap(np.array([1.0, 2.0]), np.array([-2.0, 1.0]), positive=[0]) == pytest.approx(0.45)
    assert positivity_cap(np.array([1.0]), np.array([1.0]), positive=[0]) == 1.0


def test_bank_rose_rules():
    br = BankRose(delta=1e-4)
    br.reset()
    assert br.K == 0.0
    assert br.t_for(5.0) == 1.0                 # K = 0 -> full step
    br.on_fail()
    assert br.K == 1.0                          # first failure: K <- 1
    assert br.t_for(5.0) == 1.0 / 6.0           # t = 1 / (1 + K |g|)
    br.on_fail()
    assert br.K == 10.0                         # later failures: x10
    br.on_success()
    assert br.K == 1.0                          # success: /10
    # acceptance eq. 3.1: (1 - |g1|/|g0|) / t >= delta
    assert br.accept(1.0, 1.0 - 1e-4 * 0.5 + 1e-12, 0.5) is False
    assert br.accept(1.0, 1.0 - 1e-4 * 0.5 - 1e-12, 0.5) is True
    br.reset()
    assert br.K == 0.0 and br.history == []


def test_bank_rose_scripted_sequence():
    """Scripted residual norms: fail, fail, succeed -> t = 1, 1/(1+|g|), 1/(1+10|g|); K ends at 1."""
    g0 = 2.0
    script = iter([2.5, 2.1, 1.0])

    def g(u):
        return np.array([next(script)])

    br = BankRose()
    t, _, _ = br.search(g, np.array([0.0]), np.array([1.0]), g0_norm=g0)
    assert [h[0] for h in br.history] == [1.0, 1.0 / (1.0 + g0), 1.0 / (1.0 + 10.0 * g0)]
    assert [h[1] for h in br.history] == [False, False, True]
    assert br.K == 1.0


@pytest.mark.parametrize("damping", ["armijo", "bank_rose", "none"])
def test_newton_driver_scalar(damping):
    F = lambda u: np.array([u[0] ** 3 - 8.0, u[1] - 1.0])  # noqa: E731
    J = lambda u: np.array([[3 * u[0] ** 2, 0.0], [0.0, 1.0]])  # noqa: E731
    r = newton(F, J, np.array([3.0, 0.0]), damping=damping, tol_update=1e-14)
    assert r.converged and abs(r.u[0] - 2.0) < 1e-13
