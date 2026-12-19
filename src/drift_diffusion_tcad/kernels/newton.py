"""Generic damped Newton driver (D1). dd/ and poisson/ may use it or their own loop.

F(u) -> residual vector; J(u) -> scipy.sparse or dense Jacobian. Stops when the scaled update max-norm
<= tol_update (scale = per-unknown size, e.g. U_T for psi, the node density for n, p) and, if given, the residual
norm <= tol_residual. Linear solves may be Ruiz-equilibrated (equilibrate=True).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from ..errors import ConvergenceError
from .damping import BankRose, armijo, positivity_cap
from .equilibrate import solve_equilibrated


@dataclass
class NewtonResult:
    u: np.ndarray
    iterations: int
    converged: bool
    history: list = field(default_factory=list)  # (|F|, max scaled update, t)


def _solve(A, b, equilibrate):
    if equilibrate:
        return solve_equilibrated(A, b)
    if sp.issparse(A):
        return spla.spsolve(A.tocsc(), b)
    return np.linalg.solve(A, b)


def newton(F, J, u0, damping: str = "armijo", tol_update: float = 1e-10, tol_residual: float | None = None,
           max_iter: int = 50, scale=None, positive=None, equilibrate: bool = False, raise_on_fail: bool = True,
           norm=np.linalg.norm) -> NewtonResult:
    """Damped Newton. ``scale``: callable u -> per-unknown scale array (or array) for the update test.
    ``positive``: index/mask of unknowns that must stay positive (positivity cap before the line search)."""
    u = np.array(u0, dtype=float)
    hist = []
    br = BankRose(norm=norm) if damping == "bank_rose" else None
    g = np.asarray(F(u), dtype=float)
    gnorm = norm(g)
    for it in range(1, max_iter + 1):
        du = _solve(J(u), -g, equilibrate)
        s = scale(u) if callable(scale) else (1.0 if scale is None else scale)
        full = float(np.max(np.abs(du) / s))
        if full <= tol_update and (tol_residual is None or gnorm <= tol_residual):
            # the full Newton update is already below the gate: take it undamped (a line search at the
            # round-off floor of the residual can only fail)
            u = u + du
            g = np.asarray(F(u), dtype=float)
            hist.append((norm(g), full, 1.0))
            return NewtonResult(u, it, True, hist)
        if damping == "armijo":
            t, u_new, g_new = armijo(F, u, du, gnorm, positive=positive, norm=norm)
        elif damping == "bank_rose":
            t, u_new, g_new = br.search(F, u, du, gnorm, positive=positive)
        elif damping == "none":
            t = positivity_cap(u, du, positive)
            u_new = u + t * du
            g_new = np.asarray(F(u_new), dtype=float)
        else:
            raise ValueError(f"unknown damping {damping!r}")
        upd = float(np.max(np.abs(t * du) / s))
        u, g = u_new, np.asarray(g_new, dtype=float)
        gnorm = norm(g)
        hist.append((gnorm, upd, t))
        if upd <= tol_update and (tol_residual is None or gnorm <= tol_residual):
            return NewtonResult(u, it, True, hist)
    if raise_on_fail:
        raise ConvergenceError(f"newton: not converged in {max_iter} iterations (last update {hist[-1][1]:.3e})")
    return NewtonResult(u, max_iter, False, hist)
