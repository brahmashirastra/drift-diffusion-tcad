"""Coupled 1D drift-diffusion residual and analytic Jacobian (D3; ch04 sec. dd; research/1219/guides/D3.md sec. 2).

Unknowns per free (non-contact) node, interleaved [u, n, p] with u = psi/U_T (dimensionless) and n, p in cm^-3.
Contact nodes are fixed (Dirichlet) and removed from the unknown vector (D0 guide: keeping them breaks conditioning).
Equations are divided by q, so every row is in cm^-2 (1D: per unit cross-section area):

  Poisson  : (eps U_T/q) [Delta_i/h_i - Delta_{i-1}/h_{i-1}] + (p_i - n_i + C_i) V_i = 0
  electrons: Fn_{i+1/2} - Fn_{i-1/2} - R_i V_i = 0
  holes    : Fp_{i+1/2} - Fp_{i-1/2} + R_i V_i = 0

with Delta_i = u_{i+1} - u_i and Scharfetter-Gummel fluxes (J/q, cm^-2 s^-1):
  Fn_{i+1/2} = (mu_n U_T/h_i) [B(Delta) n_{i+1} - B(-Delta) n_i]     (Jn = q Fn)
  Fp_{i+1/2} = (mu_p U_T/h_i) [B(Delta) p_i - B(-Delta) p_{i+1}]     (Jp = q Fp)
Positive Fn, Fp is conventional current in +x. B(-x) = B(x) + x is used for both branches (exact identity).
Mobility is evaluated per edge from the edge-averaged donor and acceptor totals (referee fix 6: total, not net).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from ..errors import RefusalError
from ..kernels.bernoulli import bernoulli_pair as _bern


@dataclass
class EdgeFluxes:
    """SG pieces on every edge (length N-1). Fn, Fp in cm^-2 s^-1."""
    d: np.ndarray
    Bp: np.ndarray
    Bm: np.ndarray
    dB: np.ndarray
    dBm: np.ndarray
    cn: np.ndarray
    cp: np.ndarray
    Fn: np.ndarray
    Fp: np.ndarray

    def largest_term(self, n, p) -> float:
        """J0/q: the largest single one-sided SG term on the mesh (the scale of the numbers that cancel)."""
        return float(np.max(np.abs(np.r_[self.cn * self.Bp * n[1:], self.cn * self.Bm * n[:-1],
                                         self.cp * self.Bp * p[:-1], self.cp * self.Bm * p[1:]])))


class DDSystem1D:
    """Discrete drift-diffusion system on an all-silicon 1D device.

    device : structure.Device1D (node doping Nd, Na >= 0, contacts on nodes)
    consts : constants.Constants
    recombination : object with ``rate(n, p, ni) -> (R, dR/dn, dR/dp)``
    mobility : object with ``edge(Nd_edge, Na_edge) -> (mu_n, mu_p)`` (cm^2/Vs per edge). Optional D7 field
        dependence: if it has ``field_edge(mu_n, mu_p, E) -> (mu_n(E), dmu_n/dE, mu_p(E), dmu_p/dE)`` and
        ``field_on`` is true, the edge mobilities follow the edge field E = -(psi_{i+1} - psi_i)/h (V/cm) at every
        residual call and the Jacobian gets the chain-rule terms (d7-models).
    """

    def __init__(self, device, consts, recombination, mobility, image_force=False, Nc=None, Nv=None):
        mesh = device.mesh
        if np.any(mesh.material != "Si"):
            raise RefusalError("the 1D drift-diffusion solver takes an all-silicon mesh (oxide is D5)")
        if len(device.contacts) < 1:
            raise RefusalError("drift-diffusion needs at least one contact")
        if len({c.node for c in device.contacts}) != len(device.contacts):
            raise RefusalError("two contacts on one node")
        for c in device.contacts:
            if c.kind not in ("ohmic", "schottky"):
                raise RefusalError(f"contact {c.name!r}: kind {c.kind!r} not supported in drift-diffusion")
            if c.node not in (0, mesh.n_nodes - 1):
                raise RefusalError(f"contact {c.name!r}: 1D contacts sit on the first or last node")
        self.device = device
        self.consts = consts
        self.rec = recombination
        self.mob = mobility
        self.x = mesh.x
        self.h = mesh.h
        self.N = mesh.n_nodes
        self.vol = mesh.vol
        self.Vt = consts.Vt
        self.ni = consts.ni
        self.C = device.net
        self.Cvol = self.vol * self.C
        Nd_e = 0.5 * (device.Nd[1:] + device.Nd[:-1])
        Na_e = 0.5 * (device.Na[1:] + device.Na[:-1])
        mu_n, mu_p = mobility.edge(Nd_e, Na_e)
        self.mu_n = np.broadcast_to(np.asarray(mu_n, float), self.h.shape).copy()
        self.mu_p = np.broadcast_to(np.asarray(mu_p, float), self.h.shape).copy()
        if np.any(self.mu_n <= 0) or np.any(self.mu_p <= 0):
            raise RefusalError("mobility must be positive")
        self.mu_n0 = self.mu_n.copy()   # low-field edge mobilities
        self.mu_p0 = self.mu_p.copy()
        self.field_on = bool(getattr(mobility, "field_on", False))
        self.g = consts.eps_si_abs * self.Vt / consts.q / self.h  # Poisson edge coupling, cm^-2
        # Contact rows. Dirichlet ohmic contacts are removed from the unknowns. Flux (Robin) contacts keep their node
        # as unknowns: psi by an identity row, and per carrier either a Robin flux added to the bulk row (outflux
        # v (c - c0), carriers leave when c > c0) or an identity row (majority carrier of an ohmic contact with
        # finite surface recombination velocity). contacts-report.md sec. 2 blocks A/B, 3.2, 3.4.
        from .contacts import flux_contact_params
        self.image_force = bool(image_force)
        self.flux_kw = {"Nc": Nc, "Nv": Nv}
        fixed = np.zeros(self.N, bool)
        self.robin = {}
        for c in device.contacts:
            if self.image_force and c.kind == "schottky" and device.net[c.node] <= 0:
                raise RefusalError("image-force lowering is coded for n-type Schottky contacts only")
            prm = flux_contact_params(c, device, consts, **self.flux_kw)
            if prm is None:
                fixed[c.node] = True
            else:
                self.robin[c.node] = prm
        self.fixed = fixed
        self.interior = np.arange(1, self.N - 1)
        self.free = np.flatnonzero(~fixed)
        self.index = -np.ones(self.N, int)
        self.index[self.free] = np.arange(self.free.size)
        self.M = 3 * self.free.size
        # optional node-lumped volume sources (S_psi, S_n, S_p), full-length, per unit volume; used by the MMS tests:
        # Poisson row -= V S_psi, electron row -= V S_n, hole row += V S_p (MMS sign conventions, tests/scripts)
        self.source = None
        self.bc = None   # (ufix, nfix, pfix) of the last unpack: identity-row targets at flux-contact nodes
        dr = np.zeros(self.M, bool)
        for node, prm in self.robin.items():
            k = 3 * self.index[node]
            dr[k] = True
            dr[k + 1] = prm.vn is None
            dr[k + 2] = prm.vp is None
        self.identity_rows = dr

    def flux_params_at(self, contact, V):
        """Flux parameters of ``contact`` at bias V (image-force lowering if on); stored for the residual."""
        from .contacts import flux_contact_params, image_force_dphi
        dphi = 0.0
        if self.image_force and contact.kind == "schottky":
            dphi = image_force_dphi(contact, self.device, self.consts, V, Nc=self.flux_kw["Nc"])
        prm = flux_contact_params(contact, self.device, self.consts, dphi=dphi, **self.flux_kw)
        if prm is not None:
            self.robin[contact.node] = prm
        return prm

    def contact_nodes(self):
        """(first, last) contact node indices (sorted; equal for a one-contact device). A device end without a
        contact is an insulating / symmetry edge: zero carrier flux and zero normal field, which the box method
        gives with no extra code (contacts-report sec. 3.5)."""
        nodes = sorted(c.node for c in self.device.contacts)
        return nodes[0], nodes[-1]

    # ---------------------------------------------------------------- state packing
    def pack(self, u, n, p):
        z = np.empty(self.M)
        z[0::3] = u[self.free]
        z[1::3] = n[self.free]
        z[2::3] = p[self.free]
        return z

    def unpack(self, z, ufix, nfix, pfix):
        """Full node arrays from the free vector z and the fixed (contact) node values (full-length arrays)."""
        u = ufix.copy()
        n = nfix.copy()
        p = pfix.copy()
        u[self.free] = z[0::3]
        n[self.free] = z[1::3]
        p[self.free] = z[2::3]
        self.bc = (ufix, nfix, pfix)
        return u, n, p

    # ---------------------------------------------------------------- physics pieces
    def field_mobility(self, u):
        """Edge mobilities and d mu / d E at the edge field of u (scaled potential); low field if not field_on."""
        if not self.field_on:
            z = np.zeros_like(self.mu_n0)
            return self.mu_n0, z, self.mu_p0, z
        E = -self.Vt * np.diff(u) / self.h
        return self.mob.field_edge(self.mu_n0, self.mu_p0, E)

    def fluxes(self, u, n, p) -> EdgeFluxes:
        d = np.diff(u)
        Bp, dB = _bern(d)
        Bm = Bp + d
        dBm = dB + 1.0
        if self.field_on:
            self.mu_n, _, self.mu_p, _ = self.field_mobility(u)
        cn = self.mu_n * self.Vt / self.h
        cp = self.mu_p * self.Vt / self.h
        Fn = cn * (Bp * n[1:] - Bm * n[:-1])
        Fp = cp * (Bp * p[:-1] - Bm * p[1:])
        return EdgeFluxes(d, Bp, Bm, dB, dBm, cn, cp, Fn, Fp)

    def node_residuals(self, u, n, p, ef: EdgeFluxes | None = None):
        """Full-length node residuals (FP, FN, FH) in cm^-2 (contact rows included, for diagnostics)."""
        if ef is None:
            ef = self.fluxes(u, n, p)
        R, _, _ = self.rec.rate(n, p, self.ni)
        N = self.N
        gd = self.g * ef.d
        FP = np.zeros(N)
        FP[:-1] += gd
        FP[1:] -= gd
        FP += (p - n) * self.vol + self.Cvol
        FN = np.zeros(N)
        FN[:-1] += ef.Fn
        FN[1:] -= ef.Fn
        FN -= R * self.vol
        FH = np.zeros(N)
        FH[:-1] += ef.Fp
        FH[1:] -= ef.Fp
        FH += R * self.vol
        if self.source is not None:
            Sps, Sn, Sp = self.source
            FP -= Sps * self.vol
            FN -= Sn * self.vol
            FH += Sp * self.vol
        for node, prm in self.robin.items():   # surface outflux (left and right alike: see contacts.py)
            if prm.vn is not None:
                FN[node] -= prm.vn * (n[node] - prm.n0)
            if prm.vp is not None:
                FH[node] += prm.vp * (p[node] - prm.p0)
        return FP, FN, FH, R

    def residual(self, u, n, p, jac=True):
        """Residual F (length M) on free nodes and, if jac, the sparse Jacobian dF/d(u, n, p) (CSC)."""
        ef = self.fluxes(u, n, p)
        FP, FN, FH, _ = self.node_residuals(u, n, p, ef)
        fr = self.free
        F = np.empty(self.M)
        F[0::3] = FP[fr]
        F[1::3] = FN[fr]
        F[2::3] = FH[fr]
        if self.robin:
            F = self._identity_residual(F, u, n, p)
        if not jac:
            return F
        _, Rn, Rp = self.rec.rate(n, p, self.ni)
        N = self.N
        idx = self.index
        rows, cols, vals = [], [], []

        def add(eq, var, i, j, v):
            ii = idx[i]
            jj = idx[j]
            m = (ii >= 0) & (jj >= 0)
            rows.append(3 * ii[m] + eq)
            cols.append(3 * jj[m] + var)
            vals.append(np.broadcast_to(v, i.shape)[m])

        I = np.arange(N - 1)
        J = I + 1
        nd = np.arange(N)
        g = self.g
        add(0, 0, I, I, -g)
        add(0, 0, I, J, g)
        add(0, 0, J, J, -g)
        add(0, 0, J, I, g)
        add(0, 1, nd, nd, -self.vol)
        add(0, 2, nd, nd, self.vol)
        dFn_du = ef.cn * (ef.dB * n[1:] - ef.dBm * n[:-1])   # d Fn / d u_J = - d Fn / d u_I
        dFn_dnJ = ef.cn * ef.Bp
        dFn_dnI = -ef.cn * ef.Bm
        dFp_du = ef.cp * (ef.dB * p[:-1] - ef.dBm * p[1:])
        dFp_dpI = ef.cp * ef.Bp
        dFp_dpJ = -ef.cp * ef.Bm
        if self.field_on:   # mu_k(E_k), E_k = -Vt (u_J - u_I)/h: dF/du_J += F/mu dmu/dE (-Vt/h) (antisymmetric in I, J)
            mun, dmun, mup, dmup = self.field_mobility(u)
            dFn_du = dFn_du + ef.Fn / mun * dmun * (-self.Vt / self.h)
            dFp_du = dFp_du + ef.Fp / mup * dmup * (-self.Vt / self.h)
        for eqn, sgn in ((I, 1.0), (J, -1.0)):
            add(1, 0, eqn, J, sgn * dFn_du)
            add(1, 0, eqn, I, -sgn * dFn_du)
            add(1, 1, eqn, J, sgn * dFn_dnJ)
            add(1, 1, eqn, I, sgn * dFn_dnI)
            add(2, 0, eqn, J, sgn * dFp_du)
            add(2, 0, eqn, I, -sgn * dFp_du)
            add(2, 2, eqn, I, sgn * dFp_dpI)
            add(2, 2, eqn, J, sgn * dFp_dpJ)
        add(1, 1, nd, nd, -Rn * self.vol)
        add(1, 2, nd, nd, -Rp * self.vol)
        add(2, 1, nd, nd, Rn * self.vol)
        add(2, 2, nd, nd, Rp * self.vol)
        for node, prm in self.robin.items():
            k = np.array([node])
            if prm.vn is not None:
                add(1, 1, k, k, -prm.vn)
            if prm.vp is not None:
                add(2, 2, k, k, prm.vp)
        Jm = sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                           shape=(self.M, self.M))
        if self.robin:
            keep = (~self.identity_rows).astype(float)
            Jm = (sp.diags(keep) @ Jm + sp.diags(self._identity_scale())).tocsc()
        return F, Jm

    def _identity_scale(self):
        """Row weights of the identity rows (well scaled against the bulk rows: g for psi, vol-free 1 for densities
        is fine because rows are equilibrated before the solve)."""
        w = np.zeros(self.M)
        for node in self.robin:
            k = 3 * self.index[node]
            e = 0 if node == 0 else self.N - 2
            w[k] = self.g[e]
            w[k + 1] = 1.0 if self.identity_rows[k + 1] else 0.0
            w[k + 2] = 1.0 if self.identity_rows[k + 2] else 0.0
        return w

    def _identity_residual(self, F, u, n, p):
        if self.bc is None:
            raise RuntimeError("flux contacts need the boundary values: call unpack(z, ufix, nfix, pfix) first")
        ub, nb, pb = self.bc
        F = F.copy()
        w = self._identity_scale()
        for node in self.robin:
            k = 3 * self.index[node]
            F[k] = w[k] * (u[node] - ub[node])
            if self.identity_rows[k + 1]:
                F[k + 1] = n[node] - nb[node]
            if self.identity_rows[k + 2]:
                F[k + 2] = p[node] - pb[node]
        return F
