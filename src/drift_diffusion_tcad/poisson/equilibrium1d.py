"""1D equilibrium Poisson by the box method and Newton (milestone D2; guide research/1219/guides/D2.md sec. 2).

Equation, per node i (charge per unit area, C/cm^2):

    F_i = eps_{i}   (psi_{i+1} - psi_i)/h_i - eps_{i-1} (psi_i - psi_{i-1})/h_{i-1}
          + q [ V_i^Si n_i (e^{(phi_p - psi_i)/U_T} - e^{(psi_i - phi_n)/U_T}) + V_i^Si C_i + Q_f,i ] = 0

eps per edge (Si or SiO2), V_i^Si the part of the control volume in silicon (carriers and doping live only there),
C_i the node doping from ``grid1d.node_doping`` (half-cell average: a node on an abrupt step carries half of each
side; elsewhere the doping is lumped at the node like the carriers), Q_f,i a fixed sheet charge (cm^-2) at a Si/SiO2
interface node. Contact nodes are Dirichlet: ohmic psi = U_T asinh(C/2n_i) (charge neutral), gate
psi = V_G - phi_ms + psi_bulk (referee fix 1). They are removed from the Newton unknowns (identity rows, zero update).

Newton: tridiagonal Jacobian, Armijo backtracking on the residual 2-norm of the free nodes, start from the
charge-neutral guess psi = U_T asinh(C/2n_i). Stops when the largest update is below ``tol`` thermal voltages and the
largest free-node residual is below 1e-12 of the largest flux term (verify list B: stopping gate).

Fields: the face field E_{i+1/2} = -(psi_{i+1} - psi_i)/h_i is first order at a node that sits on a junction (guide
pitfall P1); :func:`gauss_field` recovers a second-order field at a node from the discrete Gauss law. With the
junction at a face midpoint (the default mesh rule) the face field there is already second order.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.linalg import solve_banded

from ..constants import Constants, contact_potential
from ..errors import ConvergenceError, RefusalError
from ..mesh.grid1d import half_volumes
from ..structure import Device1D, Result, State1D

__all__ = ["solve_equilibrium_1d", "poisson_residual", "gauss_field", "face_field", "vbi", "solve_box_poisson",
           "edge_permittivity", "fixed_potentials"]


# ---------------------------------------------------------------------------------------------------------------
# generic box-method kernel (also used by the manufactured-solution tests in scaled units)
# ---------------------------------------------------------------------------------------------------------------
def _residual(psi, x, eps_e, vol_c, Q, ni, Vt, q, phi_n, phi_p):
    h = np.diff(x)
    flux = eps_e * np.diff(psi) / h
    F = np.zeros_like(psi)
    F[:-1] += flux
    F[1:] -= flux
    with np.errstate(over="ignore", invalid="ignore"):   # a trial step may overflow; the line search rejects it
        en = np.exp((psi - phi_n) / Vt)
        ep = np.exp((phi_p - psi) / Vt)
        F += q * (vol_c * ni * (ep - en) + Q)
    return F, flux, en, ep


def _jac_bands(psi, x, eps_e, vol_c, ni, Vt, q, en, ep):
    h = np.diff(x)
    c = eps_e / h
    diag = -q * vol_c * ni * (en + ep) / Vt
    diag[:-1] -= c
    diag[1:] -= c
    return c, diag  # off-diagonals (symmetric), diagonal


def solve_box_poisson(x, eps_e, vol_c, Q, fixed: dict, ni: float, Vt: float, q: float, psi0=None, phi_n=0.0,
                      phi_p=0.0, tol: float = 1e-12, max_iter: int = 100, residual_gate: float = 1e-12):
    """Newton solve of the box-discretised Poisson equation with Boltzmann carriers.

    x (cm), eps_e permittivity per edge (F/cm), vol_c carrier/doping volume per node (cm), Q doping+sheet charge
    integral per node (cm^-2, i.e. sum of V C and Q_f), fixed = {node: psi}. Any consistent unit system works (the
    MMS tests use q = U_T = n_i = 1). Returns dict(psi, n, p, iterations, converged, history, residual_ratio)."""
    x = np.asarray(x, float)
    N = len(x)
    eps_e = np.broadcast_to(np.asarray(eps_e, float), (N - 1,))
    vol_c = np.asarray(vol_c, float)
    Q = np.asarray(Q, float)
    phi_n = np.broadcast_to(np.asarray(phi_n, float), (N,))
    phi_p = np.broadcast_to(np.asarray(phi_p, float), (N,))
    free = np.ones(N, bool)
    for k in fixed:
        free[int(k)] = False
    if psi0 is None:
        psi = np.zeros(N)
        semi = vol_c > 0
        C = np.where(semi, Q / np.where(semi, vol_c, 1.0), 0.0)
        psi[semi] = Vt * np.arcsinh(C[semi] / (2.0 * ni)) + 0.5 * (phi_n[semi] + phi_p[semi])
        known = semi.copy()
        for k, v in fixed.items():
            psi[int(k)] = v
            known[int(k)] = True
        if not known.all():
            psi[~known] = np.interp(x[~known], x[known], psi[known])
    else:
        psi = np.array(psi0, float)
        if psi.shape != (N,) or not np.all(np.isfinite(psi)):
            raise RefusalError("psi0 must be finite with one value per node")
        # maximum principle: the solution lies between the smallest and largest charge-neutral (or fixed) potential,
        # so clamping a user guess into that band loses nothing and keeps an extreme guess from overflowing e^(psi/U_T)
        semi = vol_c > 0
        Cn = np.where(semi, Q / np.where(semi, vol_c, 1.0), 0.0)
        bounds = list(Vt * np.arcsinh(Cn[semi] / (2.0 * ni)) + 0.5 * (phi_n[semi] + phi_p[semi]))
        bounds += [float(v) for v in fixed.values()]
        if bounds:
            psi = np.clip(psi, min(bounds), max(bounds))
    for k, v in fixed.items():
        psi[int(k)] = float(v)

    def fnorm(F):
        with np.errstate(over="ignore", invalid="ignore"):
            return float(np.linalg.norm(F[free]))

    F, flux, en, ep = _residual(psi, x, eps_e, vol_c, Q, ni, Vt, q, phi_n, phi_p)
    history = []
    converged = False
    its = 0
    ratio = np.inf
    for its in range(1, max_iter + 1):
        off, diag = _jac_bands(psi, x, eps_e, vol_c, ni, Vt, q, en, ep)
        ab = np.zeros((3, N))
        up = off.copy()
        lo = off.copy()
        d = diag.copy()
        d[~free] = 1.0
        up[~free[:-1]] = 0.0          # row i fixed -> no coupling to i+1
        lo[~free[1:]] = 0.0           # row i+1 fixed -> no coupling to i
        ab[0, 1:] = up
        ab[1] = d
        ab[2, :-1] = lo
        rhs = -np.where(free, F, 0.0)
        du = solve_banded((1, 1), ab, rhs)
        f0 = fnorm(F)
        scale = max(float(np.max(np.abs(flux))) if flux.size else 0.0, float(np.max(np.abs(q * Q))), 1e-300)
        ratio = float(np.max(np.abs(F[free]))) / scale if free.any() else 0.0
        if float(np.max(np.abs(du))) / Vt < tol and ratio <= residual_gate:
            psi = psi + du                 # Newton step at round-off level; take it and stop
            F, flux, en, ep = _residual(psi, x, eps_e, vol_c, Q, ni, Vt, q, phi_n, phi_p)
            history.append(dict(update=float(np.max(np.abs(du))) / Vt, residual_ratio=ratio, damping=1.0))
            converged = True
            break
        t = 1.0
        for _ in range(40):
            trial = psi + t * du
            Ft, fluxt, ent, ept = _residual(trial, x, eps_e, vol_c, Q, ni, Vt, q, phi_n, phi_p)
            ft = fnorm(Ft)
            if np.isfinite(ft) and ft <= (1.0 - 1e-4 * t) * f0:
                break
            if f0 == 0.0 and np.isfinite(ft):
                break
            t *= 0.5
        else:
            if ratio <= 1e-10:   # at round-off: no decrease is possible, the state is already converged
                converged = True
                break
            raise ConvergenceError("Armijo line search found no decrease")
        psi, F, flux, en, ep = trial, Ft, fluxt, ent, ept
        upd = float(np.max(np.abs(t * du))) / Vt
        scale = max(float(np.max(np.abs(flux))) if flux.size else 0.0, float(np.max(np.abs(q * Q))), 1e-300)
        ratio = float(np.max(np.abs(F[free]))) / scale if free.any() else 0.0
        history.append(dict(update=upd, residual_ratio=ratio, damping=t))
        if upd < tol and ratio <= residual_gate:
            converged = True
            break
    n = ni * en
    p = ni * ep
    return dict(psi=psi, n=n, p=p, iterations=its, converged=converged, history=history, residual_ratio=ratio,
                residual=F)


# ---------------------------------------------------------------------------------------------------------------
# device level
# ---------------------------------------------------------------------------------------------------------------
_PERMITTIVITY = {"Si": "eps_si_abs", "SiO2": "eps_ox_abs"}


def edge_permittivity(device: Device1D, consts: Constants) -> np.ndarray:
    """Absolute permittivity per edge (F/cm) from each edge's material."""
    out = np.empty(device.mesh.n_nodes - 1)
    for i, m in enumerate(device.mesh.material):
        if m not in _PERMITTIVITY:
            raise RefusalError(f"no permittivity for material {m!r} (known: {sorted(_PERMITTIVITY)})")
        out[i] = getattr(consts, _PERMITTIVITY[m])
    return out


def _charge_terms(device: Device1D):
    mesh = device.mesh
    vol_c = mesh.vol_by_material("Si")
    Q = vol_c * device.net
    if device.Qf:
        si = mesh.material == "Si"
        ox = mesh.material == "SiO2"
        for i in range(1, mesh.n_nodes - 1):
            if (si[i - 1] and ox[i]) or (ox[i - 1] and si[i]):
                Q[i] += device.Qf
    return vol_c, Q


def _bulk_potential(device: Device1D, consts: Constants) -> float:
    for c in device.contacts:
        if c.kind == "ohmic":
            return float(contact_potential(device.net[c.node], consts))
    raise RefusalError("a gate contact needs an ohmic (substrate) contact to define the bulk potential")


def fixed_potentials(device: Device1D, consts: Constants, gate_bias: dict | None = None,
                     bias: dict | None = None) -> dict:
    """Dirichlet potentials {node: psi} for the contacts at equilibrium (or with ``bias`` added to ohmic contacts).
    ohmic: U_T asinh(C/2n_i) + V; gate: V_G - phi_ms + psi_bulk (psi_bulk from the first ohmic contact)."""
    gate_bias = gate_bias or {}
    bias = bias or {}
    if not device.contacts:
        raise RefusalError("device has no contacts")
    out = {}
    for c in device.contacts:
        if c.kind == "ohmic":
            out[c.node] = float(contact_potential(device.net[c.node], consts)) + float(bias.get(c.name, 0.0))
        elif c.kind == "gate":
            if c.phi_ms is None:
                raise RefusalError(f"gate contact {c.name!r} needs phi_ms")
            out[c.node] = float(gate_bias.get(c.name, 0.0)) - float(c.phi_ms) + _bulk_potential(device, consts)
        else:
            raise RefusalError(f"contact kind {c.kind!r} is not handled by the equilibrium Poisson solver")
    return out


def poisson_residual(psi, device: Device1D, consts: Constants, phi_n=0.0, phi_p=0.0):
    """Box residual F (C/cm^2, one row per node) and its Jacobian dF/dpsi (scipy.sparse CSR, F/cm^2 per V).
    Contact rows are left unmodified; at a converged state the row of a contact equals minus that contact's charge
    (e.g. gate: F[0] = eps_ox (psi_1 - psi_0)/h_0 = -Q_G), and all rows sum to zero with the space charge. The caller
    removes Dirichlet nodes."""
    psi = np.asarray(psi, float)
    mesh = device.mesh
    eps_e = edge_permittivity(device, consts)
    vol_c, Q = _charge_terms(device)
    N = mesh.n_nodes
    phi_n = np.broadcast_to(np.asarray(phi_n, float), (N,))
    phi_p = np.broadcast_to(np.asarray(phi_p, float), (N,))
    F, _, en, ep = _residual(psi, mesh.x, eps_e, vol_c, Q, consts.ni, consts.Vt, consts.q, phi_n, phi_p)
    off, diag = _jac_bands(psi, mesh.x, eps_e, vol_c, consts.ni, consts.Vt, consts.q, en, ep)
    J = sparse.diags([off, diag, off], [-1, 0, 1], format="csr")
    return F, J


def solve_equilibrium_1d(device: Device1D, consts: Constants, tol: float = 1e-12, max_iter: int = 100, psi0=None,
                         gate_bias: dict | None = None) -> Result:
    """Equilibrium (phi_n = phi_p = 0) Poisson solution. Returns Result(State1D(psi, n, p), provenance, iterations,
    converged). Raises ConvergenceError if the stopping gate is not reached in ``max_iter`` iterations."""
    if not tol > 0:
        raise RefusalError("tol must be > 0")
    mesh = device.mesh
    eps_e = edge_permittivity(device, consts)
    vol_c, Q = _charge_terms(device)
    fixed = fixed_potentials(device, consts, gate_bias)
    sol = solve_box_poisson(mesh.x, eps_e, vol_c, Q, fixed, consts.ni, consts.Vt, consts.q, psi0=psi0, tol=tol,
                            max_iter=max_iter)
    if not sol["converged"]:
        raise ConvergenceError(f"equilibrium Poisson: stopping gate not reached in {max_iter} iterations "
                               f"(last update {sol['history'][-1]['update']:.2e} U_T, residual ratio "
                               f"{sol['residual_ratio']:.2e})")
    si = mesh.vol_by_material("Si") > 0
    n = np.where(si, sol["n"], 0.0)
    p = np.where(si, sol["p"], 0.0)
    prov = dict(consts.provenance())
    prov.update(solver="poisson.equilibrium1d (box method, Newton, Armijo)", doping_convention="half-cell average",
                stopping=dict(tol_update_Vt=tol, residual_gate=1e-12, residual_ratio=sol["residual_ratio"]),
                n_nodes=mesh.n_nodes, gate_bias=dict(gate_bias or {}))
    return Result(State1D(sol["psi"], n, p), prov, sol["iterations"], True)


# ---------------------------------------------------------------------------------------------------------------
# post-processing
# ---------------------------------------------------------------------------------------------------------------
def face_field(result: Result, device: Device1D) -> np.ndarray:
    """Face (edge) field E_{i+1/2} = -(psi_{i+1} - psi_i)/h_i in V/cm, at the edge midpoints."""
    return -np.diff(result.state.psi) / device.mesh.h


def gauss_field(result: Result, device: Device1D, consts: Constants, node: int) -> float:
    """Field at a node (V/cm) recovered from the discrete Gauss law: E_j = E_{j-1/2} + (q/eps) V_L (p - n + C_L)_j.

    C_L, the doping on the node's left half, is rebuilt from the half-cell average as
    C_L = (V_j C_j - V_R C_{j+1}) / V_L (assumes the right half carries the right neighbour's value): exact on an
    abrupt step that sits on the node, and off by O(h C') for smooth doping, so the field stays second order either
    way (the face field is first order at a junction node, guide D2 P1)."""
    mesh = device.mesh
    j = int(node)
    N = mesh.n_nodes
    if not 0 <= j < N:
        raise RefusalError("node index out of range")
    if mesh.material[min(j, N - 2)] != "Si" or (j > 0 and mesh.material[j - 1] != "Si"):
        raise RefusalError("gauss_field is defined for silicon nodes away from material interfaces")
    vl, vr = half_volumes(mesh)
    st = result.state
    E = face_field(result, device)
    eps = consts.eps_si_abs
    C = device.net
    carriers = st.p[j] - st.n[j]
    if j == 0:
        return float(E[0] - consts.q / eps * vr[0] * (carriers + C[0]))
    if j < N - 1:
        CL = (mesh.vol[j] * C[j] - vr[j] * C[j + 1]) / vl[j]
    else:
        CL = C[j]
    return float(E[j - 1] + consts.q / eps * vl[j] * (carriers + CL))


def vbi(device: Device1D, consts: Constants) -> float:
    """Built-in potential between the first and last ohmic contacts, |psi_c(last) - psi_c(first)| in V, with
    psi_c = U_T asinh(C/2n_i) (equals U_T ln(N_A N_D / n_i^2) to ~1e-14 at the benchmark doping)."""
    oh = [c for c in device.contacts if c.kind == "ohmic"]
    if len(oh) < 2:
        raise RefusalError("vbi needs two ohmic contacts")
    a = float(contact_potential(device.net[oh[0].node], consts))
    b = float(contact_potential(device.net[oh[-1].node], consts))
    return abs(b - a)
