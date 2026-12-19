"""2D equilibrium (or frozen quasi-Fermi) Poisson on a tensor box-method mesh (D6; owner d6-2d).

Guide: research/1219/guides/D6.md sec. 2; ch04 sec. dd-poisson "2D equilibrium". Residual at node k (C/cm):

    F_k = sum_edges G_e (psi_nbr - psi_k) + q (p - n + N_D - N_A)_k A^Si_k + q Q_f L^if_k = 0

G_e = sum_m eps_m geom_m (half-face rule), A^Si = silicon part of the node's control area, n = n_i exp((psi -
phi_n)/U_T), p = n_i exp((phi_p - psi)/U_T) (Boltzmann), carriers only on semiconductor area, L^if = interface
length share for the fixed sheet charge Q_f (cm^-2). Dirichlet: ohmic psi = V + U_T asinh(C/2n_i), gate psi = V -
phi_mi. Every other boundary node is zero-flux by construction. Nodes touching no cell (void) are left at 0 and
excluded.

Contact charge (C/cm): Q_c = -sum_{k in c} F_k(psi), so that sum_c Q_c + (space + sheet charge over all nodes) = 0
(Gauss law, an identity of the symmetric zero-row-sum assembly); a gate above the silicon potential carries Q_c > 0.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from ..constants import Constants
from ..errors import ConvergenceError, RefusalError
from ..structure2d import Device2D, Result2D


def laplacian(n_nodes, edges, g) -> sp.csr_matrix:
    """Symmetric, zero-row-sum matrix L with (L psi)_k = sum_e g_e (psi_nbr - psi_k)."""
    i, j = edges[:, 0], edges[:, 1]
    rows = np.r_[i, j, i, j]
    cols = np.r_[j, i, i, j]
    vals = np.r_[g, g, -g, -g]
    return sp.coo_matrix((vals, (rows, cols)), shape=(n_nodes, n_nodes)).tocsr()


def dirichlet_values(device: Device2D, consts: Constants, bias: dict | None = None) -> tuple:
    """(nodes, values, owner) of all contact nodes. ``bias`` {contact: V}, default 0 V."""
    bias = dict(bias or {})
    unknown = set(bias) - {c.name for c in device.contacts}
    if unknown:
        raise RefusalError(f"bias for unknown contact(s) {sorted(unknown)}")
    C = device.net.ravel()
    nodes, vals, owner = [], [], []
    for c in device.contacts:
        V = float(bias.get(c.name, 0.0))
        if c.kind == "ohmic":
            v = V + consts.Vt * np.arcsinh(C[c.nodes] / (2.0 * consts.ni))
        else:
            v = np.full(c.nodes.size, V - c.phi_mi)
        nodes.append(c.nodes)
        vals.append(v)
        owner += [c.name] * c.nodes.size
    if not nodes:
        return np.zeros(0, np.int64), np.zeros(0), []
    return np.concatenate(nodes), np.concatenate(vals), owner


class Poisson2D:
    """Assembled operator and charge model for one device (reused by drift-diffusion and C-V)."""

    def __init__(self, device: Device2D, consts: Constants, face_rule: str = "arithmetic"):
        self.device, self.consts = device, consts
        mesh = device.mesh
        self.N = mesh.n_nodes
        edges, length, _ = mesh.edge_arrays()
        g = mesh.couple(device.eps_by_material(consts), face_rule=face_rule)
        keep = g != 0.0
        self.edges, self.g, self.length = edges[keep], g[keep], length[keep]
        self.L = laplacian(self.N, self.edges, self.g)
        self.vol_si = mesh.vol_by_material(device.semiconductor)
        self.active = mesh.graph().active()
        self.C = device.net.ravel()
        mats = mesh.materials()
        self.sheet = np.zeros(self.N)
        if device.Qf != 0.0 and "SiO2" in mats and device.semiconductor in mats:
            self.sheet = consts.q * device.Qf * mesh.interface_length(device.semiconductor, "SiO2")

    def carriers(self, psi, phi_n=0.0, phi_p=0.0):
        Vt, ni = self.consts.Vt, self.consts.ni
        n = ni * np.exp(np.clip((psi - phi_n) / Vt, -700, 700))
        p = ni * np.exp(np.clip((phi_p - psi) / Vt, -700, 700))
        semi = self.vol_si > 0
        return np.where(semi, n, 0.0), np.where(semi, p, 0.0)

    def rho_area(self, psi, phi_n=0.0, phi_p=0.0):
        """q (p - n + C) A^Si + sheet (C/cm) per node."""
        n, p = self.carriers(psi, phi_n, phi_p)
        return self.consts.q * (p - n + self.C) * self.vol_si + self.sheet

    def residual(self, psi, phi_n=0.0, phi_p=0.0):
        return self.L @ psi + self.rho_area(psi, phi_n, phi_p)

    def jacobian(self, psi, phi_n=0.0, phi_p=0.0):
        n, p = self.carriers(psi, phi_n, phi_p)
        d = -self.consts.q * (n + p) * self.vol_si / self.consts.Vt
        return (self.L + sp.diags(d)).tocsr()


def solve_equilibrium_2d(device: Device2D, consts: Constants, gate_bias: dict | None = None, tol: float = 1e-12,
                         bias: dict | None = None, phi_n=0.0, phi_p=0.0, psi0=None, max_iter: int = 100,
                         face_rule: str = "arithmetic") -> Result2D:
    """Solve 2D Poisson by damped Newton.

    gate_bias / bias: {contact: V} (merged; gate_bias kept for the INTERFACE name). phi_n, phi_p: quasi-Fermi
    levels (V, scalar or (nx, ny)); 0 = thermal equilibrium. For a reverse-biased junction with negligible current
    use phi_n = V_n and phi_p = V_p everywhere (mesh pitfall 7). Stops when max |d psi| <= tol (V).
    """
    if not tol > 0:
        raise RefusalError("tol must be positive")
    allb = dict(bias or {})
    allb.update(gate_bias or {})
    P = Poisson2D(device, consts, face_rule=face_rule)
    shp = device.mesh.shape
    phn = np.broadcast_to(np.asarray(phi_n, float), shp).ravel()
    php = np.broadcast_to(np.asarray(phi_p, float), shp).ravel()
    dn, dv, owner = dirichlet_values(device, consts, allb)
    Vt, ni = consts.Vt, consts.ni
    if psi0 is None:
        psi = np.where(P.vol_si > 0, Vt * np.arcsinh(P.C / (2 * ni)) + np.where(P.C > 0, phn, php), 0.0)
    else:
        psi = np.asarray(psi0, float).ravel().copy()
    psi[dn] = dv
    free = P.active.copy()
    free[dn] = False
    fidx = np.nonzero(free)[0]
    if fidx.size == 0:
        raise RefusalError("no free nodes")
    rowscale = 1.0 / np.maximum(np.abs(P.L.diagonal()[fidx]), 1e-300)

    def fnorm(ps):
        return float(np.max(np.abs(P.residual(ps, phn, php)[fidx]) * rowscale))

    hist = []
    converged = False
    it = 0
    f0 = fnorm(psi)
    for it in range(1, max_iter + 1):
        F = P.residual(psi, phn, php)[fidx]
        J = P.jacobian(psi, phn, php)[fidx][:, fidx].tocsc()
        d = spla.splu(J).solve(-F)
        dmax = float(np.max(np.abs(d)))
        t = min(1.0, 1.0 / dmax) if dmax > 1.0 else 1.0   # never move a node more than 1 V per step
        for _ in range(40):
            trial = psi.copy()
            trial[fidx] += t * d
            f1 = fnorm(trial)
            if f1 <= (1 - 1e-4 * t) * f0 or dmax * t <= 1e3 * tol:
                break
            t *= 0.5
        psi = trial
        f0 = f1
        hist.append((dmax, t, f1))
        if dmax * t <= tol and t == 1.0:
            converged = True
            break
    if not converged:
        raise ConvergenceError(f"2D Poisson: no convergence in {max_iter} iterations (last |dpsi| {hist[-1][0]:.3e})")
    n, p = P.carriers(psi, phn, php)
    Fall = P.residual(psi, phn, php)
    charge = {}
    own = np.array(owner, dtype=object)
    for c in device.contacts:
        charge[c.name] = float(-Fall[dn[own == c.name]].sum())
    space = P.rho_area(psi, phn, php)
    gres = abs(sum(charge.values()) + space.sum())
    gscale = float(np.abs(space).sum() + sum(abs(v) for v in charge.values()))
    prov = consts.provenance()
    prov.update({"solver": "poisson.equilibrium2d", "face_rule": face_rule, "nodes": int(P.N),
                 "dopant_n": device.dopant_n, "dopant_p": device.dopant_p, "Qf": device.Qf, "tol": tol,
                 "newton_history": hist})
    return Result2D(psi=psi.reshape(shp), n=n.reshape(shp), p=p.reshape(shp), provenance=prov, iterations=it,
                    converged=True, contact_charge=charge, gauss_residual=gres, gauss_scale=gscale, bias=allb)


def gate_charge(result: Result2D, name: str) -> float:
    """Charge on contact ``name`` (C/cm), sign: positive when the contact is above the device potential."""
    return result.contact_charge[name]


def space_charge(result: Result2D, device: Device2D, consts: Constants, positive_only=False) -> float:
    """q sum (p - n + C) A^Si (C/cm); ``positive_only`` sums only nodes with positive charge density (Q+)."""
    vol = device.mesh.vol_by_material(device.semiconductor)
    rho = (result.p - result.n + device.net).ravel()
    if positive_only:
        rho = np.maximum(rho, 0.0)
    return float(consts.q * (rho * vol).sum())
