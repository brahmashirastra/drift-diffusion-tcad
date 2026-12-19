"""Newton damping: armijo (default) and bank_rose (D1 guide sec. 5; ch04 sec. dd-kernels).

armijo: t = 1, halve until ||g(u + t du)|| <= (1 - c1 t) ||g(u)||; floor 2^-max_halvings -> ConvergenceError.
Optional positivity cap before the search: t <= 0.9 min(-z_k / dz_k) over the positive unknowns with dz_k < 0.

bank_rose (Bank and Rose 1981 eq. 2.1, 3.1): t_k = 1 / (1 + K ||g_k||); accept when
(1 - ||g_{k+1}|| / ||g_k||) / t_k >= delta; on failure K <- 1 if K == 0 else 10 K; on success K <- K / 10;
K <- 0 at the start of each solve (SPEC D1 test_bank_rose_rules; delta 1e-4).
"""
from __future__ import annotations

import numpy as np

from ..errors import ConvergenceError


def positivity_cap(u, du, positive=None, factor: float = 0.9) -> float:
    """Largest t <= 1 keeping u[positive] + t du[positive] > 0 (times ``factor`` when it binds)."""
    if positive is None:
        return 1.0
    z = np.asarray(u)[positive]
    dz = np.asarray(du)[positive]
    neg = dz < 0
    if not np.any(neg):
        return 1.0
    tmax = np.min(-z[neg] / dz[neg])
    return min(1.0, factor * tmax)


def armijo(g, u, du, g0_norm=None, c1: float = 1e-4, max_halvings: int = 20, positive=None, norm=np.linalg.norm):
    """Return (t, u_new, g_new) for the first accepted step. ``g(u)`` returns the residual vector."""
    u = np.asarray(u, dtype=float)
    if g0_norm is None:
        g0_norm = norm(g(u))
    t = positivity_cap(u, du, positive)
    for _ in range(max_halvings + 1):
        un = u + t * du
        gn = g(un)
        if norm(gn) <= (1.0 - c1 * t) * g0_norm:
            return t, un, gn
        t *= 0.5
    raise ConvergenceError(f"armijo: no acceptable step down to t = {2.0 * t:.3g} (|g| = {g0_norm:.3e})")


class BankRose:
    """Bank-Rose damping state. Call ``reset()`` at the start of each solve, then ``search(g, u, du)`` per step."""

    def __init__(self, delta: float = 1e-4, max_tries: int = 40, norm=np.linalg.norm):
        self.delta = delta
        self.max_tries = max_tries
        self.norm = norm
        self.K = 0.0
        self.history: list[tuple[float, bool]] = []  # (t, accepted)

    def reset(self):
        self.K = 0.0
        self.history = []

    def t_for(self, g_norm: float) -> float:
        return 1.0 / (1.0 + self.K * g_norm)

    def accept(self, g_norm: float, g_new_norm: float, t: float) -> bool:
        return (1.0 - g_new_norm / g_norm) / t >= self.delta

    def on_fail(self):
        self.K = 1.0 if self.K == 0.0 else 10.0 * self.K

    def on_success(self):
        self.K = self.K / 10.0

    def search(self, g, u, du, g0_norm=None, positive=None):
        """Return (t, u_new, g_new) per Bank-Rose; raises ConvergenceError after max_tries failures."""
        u = np.asarray(u, dtype=float)
        if g0_norm is None:
            g0_norm = self.norm(g(u))
        cap = positivity_cap(u, du, positive)
        for _ in range(self.max_tries):
            t = min(self.t_for(g0_norm), cap)
            un = u + t * du
            gn = g(un)
            ok = self.accept(g0_norm, self.norm(gn), t)
            self.history.append((t, ok))
            if ok:
                self.on_success()
                return t, un, gn
            self.on_fail()
        raise ConvergenceError(f"bank_rose: no acceptable step after {self.max_tries} tries (K = {self.K:.3g})")
