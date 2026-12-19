"""Ruiz row/column equilibration (Ruiz 2001, Algorithm 2.1; D1 guide sec. 4).

D_R <- D_R sqrt(max_j |a_ij|), D_C <- D_C sqrt(max_i |a_ij|), A <- D_R^-1 A D_C^-1 until every row and column
inf-norm is within tol of 1 (or ``sweeps``). Returned Dr, Dc are the multipliers: A_scaled = diag(Dr) A diag(Dc).
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def _absmax(A, axis):
    if sp.issparse(A):
        return np.asarray(abs(A).max(axis=axis).todense()).ravel()
    return np.abs(A).max(axis=axis)


def _scale(A, r, c):
    if sp.issparse(A):
        return (sp.diags(r) @ A @ sp.diags(c)).tocsr()
    return A * r[:, None] * c[None, :]


def ruiz(A, sweeps: int = 30, tol: float = 1e-8):
    """Return (Dr, Dc, A_scaled). Zero rows/columns are left unscaled."""
    if sp.issparse(A):
        A = A.tocsr().astype(float)
    else:
        A = np.asarray(A, dtype=float)
    m, n = A.shape
    Dr = np.ones(m)
    Dc = np.ones(n)
    As = A
    for _ in range(sweeps):
        rmax = _absmax(As, 1)
        cmax = _absmax(As, 0)
        if np.all(np.abs(rmax[rmax > 0] - 1.0) <= tol) and np.all(np.abs(cmax[cmax > 0] - 1.0) <= tol):
            break
        r = 1.0 / np.sqrt(np.where(rmax > 0, rmax, 1.0))
        c = 1.0 / np.sqrt(np.where(cmax > 0, cmax, 1.0))
        As = _scale(As, r, c)
        Dr *= r
        Dc *= c
    return Dr, Dc, As


def solve_equilibrated(A, b, sweeps: int = 30, tol: float = 1e-8):
    """Solve A x = b via (Dr A Dc) y = Dr b, x = Dc y."""
    Dr, Dc, As = ruiz(A, sweeps, tol)
    rhs = Dr * np.asarray(b, dtype=float)
    y = spla.spsolve(As.tocsc(), rhs) if sp.issparse(As) else np.linalg.solve(As, rhs)
    return Dc * y
