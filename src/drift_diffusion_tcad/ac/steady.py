"""DC states consistent with the small-signal linearisation (D8 helper, owner d8-cv).

The AC solver needs the dc state and its quasi-Fermi levels. Two paths, both written on the same residual as
:mod:`.small_signal` (so the linearisation is exactly the Jacobian of this residual):

- :func:`equilibrium_state`: zero-current state (MOS capacitor at any gate bias, diode at 0 V). Exact for a
  capacitor at dc (J = 0, phi_n = phi_p = body Fermi level, cv-report s2.1); Newton on psi only, phi given exactly.
- :func:`dc_state`: coupled Newton in (psi, phi_n, phi_p) for biased two-contact 1D devices (diode at forward or
  reverse bias), continuation from equilibrium in voltage steps.

Production dc is ``dd.solve_bias_1d`` (owner d3-diode); these exist so the AC module can be tested on its own and so
the two dc solvers can be checked against each other (same state to solver tolerance).
Boundary conditions: ohmic psi = U_T asinh(C/2 n_i) + V, phi_n = phi_p = V; gate psi = V_G - phi_ms + psi_bulk
(referee fix 1, psi_bulk = contact potential of the first ohmic contact).
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sps
import scipy.sparse.linalg as spla

from ..constants import contact_potential
from ..errors import ConvergenceError, RefusalError
from ..structure import State1D
from .small_signal import SmallSignalModel, _default_transport

__all__ = ["boundary_values", "dc_state", "equilibrium_state"]


def boundary_values(device, consts, bias=None):
    """Dict node -> (psi, phi) for every contact at the given bias {name: V}."""
    bias = bias or {}
    ohm = [c for c in device.contacts if c.kind == "ohmic"]
    if not ohm:
        raise RefusalError("need at least one ohmic contact")
    psi_bulk = float(contact_potential(device.net[ohm[0].node], consts))
    out = {}
    for c in device.contacts:
        V = float(bias.get(c.name, 0.0))
        if not np.isfinite(V):
            raise RefusalError(f"bias on {c.name!r} not finite")
        if c.kind == "ohmic":
            out[c.node] = (float(contact_potential(device.net[c.node], consts)) + V, V)
        elif c.kind == "gate":
            out[c.node] = (V - (c.phi_ms or 0.0) + psi_bulk + float(bias.get(ohm[0].name, 0.0)), None)
        else:
            raise RefusalError(f"contact kind {c.kind!r} not supported here")
    return out


def _initial_psi(device, consts, bv):
    mesh = device.mesh
    carrier = mesh.vol_by_material("Si") > 0
    psi = np.where(carrier, contact_potential(device.net, consts), 0.0).astype(float)
    nodes = sorted(bv)
    # oxide: linear between the gate and the first silicon node
    for c in device.contacts:
        if c.kind == "gate":
            g = c.node
            si = np.where(carrier)[0]
            j = si[0] if si[0] > g else si[-1]
            lo, hi = sorted((g, j))
            psi[lo:hi + 1] = np.linspace(bv[g][0] if lo == g else psi[lo], bv[g][0] if hi == g else psi[hi],
                                         hi - lo + 1)
    for k in nodes:
        psi[k] = bv[k][0]
    return psi


def equilibrium_state(device, consts, bias=None, psi0=None, tol=1e-13, max_iter=200):
    """Zero-current state: phi_n = phi_p = V_body everywhere (all ohmic biases must be equal).

    Returns (State1D, phi) with phi in V (scalar). Newton on psi with Poisson-Boltzmann charge; update clipped to
    10 U_T per step."""
    bias = bias or {}
    ohm = [c for c in device.contacts if c.kind == "ohmic"]
    vb = {float(bias.get(c.name, 0.0)) for c in ohm}
    if len(vb) > 1:
        raise RefusalError("equilibrium_state needs equal ohmic biases; use dc_state")
    phi = vb.pop()
    bv = boundary_values(device, consts, bias)
    mesh = device.mesh
    N = mesh.n_nodes
    q, Vt, ni = consts.q, consts.Vt, consts.ni
    h = mesh.h
    mat = np.asarray(mesh.material)
    eps_e = np.where(mat == "Si", consts.eps_si_abs, consts.eps_ox_abs)
    vsi = mesh.vol_by_material("Si")
    carrier = vsi > 0
    iface = np.where(carrier & (mesh.vol_by_material("SiO2") > 0))[0]
    qf = q * (device.Qf or 0.0)
    psi = _initial_psi(device, consts, bv) if psi0 is None else np.array(psi0, float)
    for k, (pv, _) in bv.items():
        psi[k] = pv
    fixed = np.array(sorted(bv))
    c = eps_e / h
    for it in range(max_iter):
        u = (psi - phi) / Vt
        n = np.where(carrier, ni * np.exp(u), 0.0)
        p = np.where(carrier, ni * np.exp(-u), 0.0)
        F = np.zeros(N)
        fl = c * (psi[1:] - psi[:-1])
        F[:-1] += fl
        F[1:] -= fl
        F += q * vsi * (p - n + device.net)
        F[iface] += qf
        main = np.zeros(N)
        main[:-1] -= c
        main[1:] -= c
        main -= q * vsi * (n + p) / Vt
        A = sps.diags([c, main, c], [-1, 0, 1], format="lil")
        F[fixed] = 0.0
        for k in fixed:
            A.rows[k] = [int(k)]
            A.data[k] = [1.0]
        A = A.tocsr()
        s = np.asarray(abs(A).max(axis=1).todense()).ravel()
        d = spla.spsolve((sps.diags(1 / s) @ A).tocsc(), -F / s)
        d = np.clip(d, -10 * Vt, 10 * Vt)
        psi = psi + d
        if np.max(np.abs(d)) < tol:
            break
    else:
        raise ConvergenceError("equilibrium Newton did not converge")
    u = (psi - phi) / Vt
    st = State1D(psi, np.where(carrier, ni * np.exp(u), 0.0), np.where(carrier, ni * np.exp(-u), 0.0))
    return st, phi


def dc_state(device, bias, consts, models=None, *, mobility=None, lifetime=None, step=0.05, tol=1e-12,
             max_iter=60, start=None):
    """Coupled Newton in (psi, phi_n/U_T, phi_p/U_T) with voltage continuation from equilibrium.

    Returns (State1D, phi_n, phi_p, bias) with phi in V. ``start``: a previous return value to continue from."""
    mu_n, mu_p, tau_n, tau_p = _default_transport(device, consts, models, mobility, lifetime)
    Vt = consts.Vt
    N = device.mesh.n_nodes
    if start is None:
        zero = {c.name: 0.0 for c in device.contacts}
        st, phi = equilibrium_state(device, consts, zero)
        psi, fn, fp = st.psi.copy(), np.full(N, phi / Vt), np.full(N, phi / Vt)
        cur = dict(zero)
    else:
        st, pn, pp = start[:3]
        psi, fn, fp = st.psi.copy(), np.asarray(pn, float) / Vt, np.asarray(pp, float) / Vt
        cur = {c.name: 0.0 for c in device.contacts}
        cur.update(start[3] if len(start) > 3 else {})
    target = {c.name: float(bias.get(c.name, 0.0)) for c in device.contacts}
    span = max(abs(target[k] - cur.get(k, 0.0)) for k in target)
    nsteps = max(1, int(np.ceil(span / step - 1e-12)))
    base = {k: cur.get(k, 0.0) for k in target}
    for s_ in range(1, nsteps + 1):
        bstep = {k: base[k] + (target[k] - base[k]) * s_ / nsteps for k in target}
        bv = boundary_values(device, consts, bstep)
        for k, (pv, ph) in bv.items():
            psi[k] = pv
            if ph is not None:
                fn[k] = fp[k] = ph / Vt
        for it in range(max_iter):
            m = SmallSignalModel(device, psi, fn * Vt, fp * Vt, consts, mu_n, mu_p, tau_n, tau_p, cumulative=())
            F = m.F.copy()
            dr = m.dirichlet_rows()
            F[dr] = 0.0
            keep = np.ones(m.nU)
            keep[dr] = 0.0
            A = (sps.diags(keep) @ m.J + sps.diags(1.0 - keep)).tocsr()
            sr = np.asarray(abs(A).max(axis=1).todense()).ravel()
            sr[sr == 0] = 1.0
            A = sps.diags(1 / sr) @ A
            sc = np.asarray(abs(A).max(axis=0).todense()).ravel()
            sc[sc == 0] = 1.0
            A = A @ sps.diags(1 / sc)
            d = spla.spsolve(A.tocsc(), -F / sr) / sc
            dp, dfn, dfp = d[:N], d[N:2 * N], d[2 * N:]
            mx = max(np.max(np.abs(dp)) / Vt, np.max(np.abs(dfn)), np.max(np.abs(dfp)))
            t = 1.0 if mx < 5.0 else 5.0 / mx
            psi = psi + t * dp
            fn = fn + t * dfn
            fp = fp + t * dfp
            if mx < tol / Vt * 10 and t == 1.0:
                break
        else:
            raise ConvergenceError(f"dc_state Newton did not converge at {bstep}")
    m = SmallSignalModel(device, psi, fn * Vt, fp * Vt, consts, mu_n, mu_p, tau_n, tau_p, cumulative=())
    carrier = m.carrier
    st = State1D(psi, m.n, m.p)
    phin, phip = np.where(carrier, fn * Vt, 0.0), np.where(carrier, fp * Vt, 0.0)
    return st, phin, phip, dict(target)
