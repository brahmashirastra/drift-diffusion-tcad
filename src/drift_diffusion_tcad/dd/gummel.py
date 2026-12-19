"""Gummel (nonlinear block Gauss-Seidel) start for the drift-diffusion Newton (D3 guide sec. 4; d13_numerics.py).

One sweep: (1) Poisson with n = n_old e^{u - u_old}, p = p_old e^{-(u - u_old)} (frozen quasi-Fermi levels),
solved by Newton on u with the Jacobian J_uu + J_un diag(n) - J_up diag(p), update clipped to |du| <= 1;
(2) one linear solve of the electron block with u fixed; (3) the same for holes. Sweeps stop when the scaled
update max(|du|, |dn|/n, |dp|/p) is below ``switch_tol`` (1e-3 default), then Newton takes over.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from ..errors import ConvergenceError

TINY = 1e-300


def _scaled_change(z_old, z_new):
    d = np.abs(z_new - z_old)
    d[1::3] /= np.maximum(np.abs(z_old[1::3]), TINY)
    d[2::3] /= np.maximum(np.abs(z_old[2::3]), TINY)
    return float(d.max()) if d.size else 0.0


def gummel_sweeps(system, z, ufix, nfix, pfix, switch_tol=1e-3, max_sweeps=500, inner_tol=1e-12):
    """Run Gummel sweeps from z until the scaled update < switch_tol. Returns (z, number of sweeps)."""
    z = z.copy()
    for sweep in range(1, max_sweeps + 1):
        z_old = z.copy()
        u_old = z_old[0::3]
        for _ in range(50):
            du_tot = z[0::3] - u_old
            z[1::3] = z_old[1::3] * np.exp(du_tot)
            z[2::3] = z_old[2::3] * np.exp(-du_tot)
            u, n, p = system.unpack(z, ufix, nfix, pfix)
            F, Jm = system.residual(u, n, p)
            Jm = Jm.tocsr()
            nf, pf = z[1::3], z[2::3]
            Juu = Jm[0::3, 0::3] + Jm[0::3, 1::3] @ sp.diags(nf) - Jm[0::3, 2::3] @ sp.diags(pf)
            du = spla.spsolve(Juu.tocsc(), -F[0::3])
            du = np.clip(du, -1.0, 1.0)
            z[0::3] += du
            if np.abs(du).max() < inner_tol:
                break
        du_tot = z[0::3] - u_old
        z[1::3] = z_old[1::3] * np.exp(du_tot)
        z[2::3] = z_old[2::3] * np.exp(-du_tot)
        for k in (1, 2):
            u, n, p = system.unpack(z, ufix, nfix, pfix)
            F, Jm = system.residual(u, n, p)
            Jm = Jm.tocsr()
            dk = spla.spsolve(Jm[k::3, k::3].tocsc(), -F[k::3])
            z[k::3] = np.maximum(z[k::3] + dk, TINY)
        if not np.all(np.isfinite(z)):
            raise ConvergenceError("Gummel produced a non-finite state")
        if _scaled_change(z_old, z) < switch_tol:
            return z, sweep
    raise ConvergenceError(f"Gummel did not reach {switch_tol} in {max_sweeps} sweeps")
