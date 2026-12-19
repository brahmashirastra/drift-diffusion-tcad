"""Taylor-remainder Jacobian checker (D1 guide sec. 3).

r(h) = ||F(u + h v) - F(u) - h J(u) v||; with a correct Jacobian r(h)/r(h/2) -> 4 until the round-off floor.
"""
from __future__ import annotations

import numpy as np


def _matvec(J, v):
    return J @ v


def taylor_ratios(F, J, u, v=None, n_halvings: int = 11, h0: float = 1e-2, seed: int = 0):
    """Return (h, r, ratios): remainders r(h_k) for h_k = h0 2^-k, k = 0..n_halvings, and ratios r_k / r_{k+1}.

    F(u) -> residual vector; J(u) -> dense or sparse matrix (or a callable v -> J v). v defaults to a random unit
    vector (seeded). Scale v yourself so the perturbed state stays physical (e.g. densities stay positive).
    """
    u = np.asarray(u, dtype=float)
    if v is None:
        v = np.random.default_rng(seed).standard_normal(u.shape)
        v /= np.linalg.norm(v)
    F0 = np.asarray(F(u), dtype=float)
    Jv = np.asarray(J(u) @ v if not callable(J(u)) else J(u)(v), dtype=float)
    hs = h0 * 0.5 ** np.arange(n_halvings + 1)
    r = np.array([np.linalg.norm(np.asarray(F(u + h * v), dtype=float) - F0 - h * Jv) for h in hs])
    return hs, r, r[:-1] / r[1:]


def check_jacobian(F, J, u, v=None, n_halvings: int = 11, h0: float = 1e-2, lo: float = 3.5, hi: float = 4.5,
                   consecutive: int = 3, seed: int = 0) -> bool:
    """True if at least ``consecutive`` successive ratios lie in [lo, hi] (design rule, D1 guide sec. 3)."""
    _, _, ratios = taylor_ratios(F, J, u, v, n_halvings, h0, seed)
    ok = (ratios >= lo) & (ratios <= hi)
    run = best = 0
    for flag in ok:
        run = run + 1 if flag else 0
        best = max(best, run)
    return best >= consecutive
