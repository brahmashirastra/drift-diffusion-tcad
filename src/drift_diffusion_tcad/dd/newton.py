"""Fully coupled damped Newton for the 1D drift-diffusion system (D3; research/1219/solver-report.md recipe).

Linear solve: columns scaled by the current iterate (1 for u, n_i for n, p_i for p: per-node density scaling,
required to reach the 1e-10 update tolerance, solver-report finding 2), then rows by their largest entry, then sparse
LU (SciPy splu). In scaled columns the update y is exactly (du, dn/n, dp/p), so the stopping test is max|y| <= tol.
Damping: a positivity cap (no density may go negative; D3 guide P7) and Armijo halving; a step is accepted when
either the plain residual 2-norm (rows in cm^-2, the D3 prototype's merit) or the row-scaled norm decreases enough.
The plain norm alone stalls near convergence (continuity rows carry rounding noise of eps J0/q, about 1e9 cm^-2);
the scaled norm alone rejects good full steps on large bias jumps (0 -> 0.3 V took 8 iterations instead of 6).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.linalg import solve_banded

from ..errors import ConvergenceError


@dataclass
class NewtonInfo:
    iterations: int = 0
    history: list = field(default_factory=list)   # (iteration, |F|, step t, max scaled update)
    converged: bool = False


def scaled_newton_step(system, u, n, p):
    """One Newton direction. Returns (F, row_scale, y, colscale) with dz = colscale * y.

    Systems that declare ``bandwidth = (kl, ku)`` (the 1D assembly: |row - col| <= 5) are solved by banded LU with
    partial pivoting (LAPACK gbsv via scipy.linalg.solve_banded) on the same row- and column-scaled matrix; others
    by sparse LU. Same scaling, same answer to rounding; the banded path is about 3x faster on 1D diodes."""
    fr = system.free
    S = np.empty(system.M)
    S[0::3] = 1.0
    S[1::3] = n[fr]
    S[2::3] = p[fr]
    bw = getattr(system, "bandwidth", None)
    if bw is not None:
        F, (rr, cc, vv) = system.residual(u, n, p, jac="coo")
        v = vv * S[cc]
        r = np.zeros(system.M)
        np.maximum.at(r, rr, np.abs(v))
        r[r == 0] = 1.0
        v /= r[rr]
        kl, ku = bw
        ab = np.zeros((kl + ku + 1, system.M))
        np.add.at(ab, (ku + rr - cc, cc), v)
        y = solve_banded((kl, ku), ab, -F / r, check_finite=False)
        return F, r, y, S
    F, Jm = system.residual(u, n, p)
    A = Jm @ sp.diags(S)
    A = A.tocsr()
    r = np.abs(A).max(axis=1).toarray().ravel()
    r[r == 0] = 1.0
    A = sp.diags(1.0 / r) @ A
    lu = spla.splu(A.tocsc())
    y = lu.solve(-F / r)
    return F, r, y, S


def newton_solve(system, z, ufix, nfix, pfix, tol=1e-10, maxit=60, info: NewtonInfo | None = None):
    """Solve F(z) = 0 from z (free vector [u, n, p]); fixed contact values in ufix, nfix, pfix (full arrays).

    Returns (z, NewtonInfo). Raises ConvergenceError if maxit is reached or the line search fails.
    Iteration count convention (matches the D3 prototype): a step whose full update is already below tol is
    applied and counted, then the loop stops.
    """
    info = info or NewtonInfo()
    dens = np.arange(system.M) % 3 != 0
    for it in range(1, maxit + 1):
        u, n, p = system.unpack(z, ufix, nfix, pfix)
        F, r, y, S = scaled_newton_step(system, u, n, p)
        dz = S * y
        f0 = np.linalg.norm(F)
        g0 = np.linalg.norm(F / r)
        smax = float(np.max(np.abs(y))) if y.size else 0.0
        if not np.all(np.isfinite(dz)):
            raise ConvergenceError("non-finite Newton update")
        if smax < tol:
            info.iterations += it
            info.history.append((it, f0, 1.0, smax))
            info.converged = True
            return z + dz, info
        t = 1.0
        neg = dens & (dz < 0)
        t_cap = 1.0 if not neg.any() else min(1.0, 0.9 * float(np.min(-z[neg] / dz[neg])))
        # A density that the linear step would cut by more than half is updated in log space instead,
        # c <- c exp(t dc/c): never negative, same first-order step, so quadratic convergence is kept near the
        # solution. Only used when the positivity cap alone would force t < 0.5 (reverse-bias jumps, where minority
        # densities fall by decades); otherwise the plain capped step of the D3 prototype is taken.
        use_log = t_cap < 0.5
        if not use_log:
            t = t_cap
        logm = dens & (y < -0.5) if use_log else None
        while True:
            zt = z + t * dz
            if use_log:
                zt[logm] = z[logm] * np.exp(t * y[logm])
            ok = np.all(zt[1::3] > 0) and np.all(zt[2::3] > 0)
            if ok:
                ut, nt, pt = system.unpack(zt, ufix, nfix, pfix)
                Ft = system.residual(ut, nt, pt, jac=False)
                c = 1.0 - 1e-4 * t
                if np.linalg.norm(Ft) <= c * f0 or np.linalg.norm(Ft / r) <= c * g0:
                    break
            t *= 0.5
            if t < 2.0**-30:
                info.iterations += it
                raise ConvergenceError(f"Newton line search failed at iteration {it} (|F| {f0:.3e})")
        z = zt
        step = t * smax
        info.history.append((it, f0, t, step))
        if step < tol:
            info.iterations += it
            info.converged = True
            return z, info
    info.iterations += maxit
    raise ConvergenceError(f"Newton did not converge in {maxit} iterations (last scaled update {step:.3e})")
