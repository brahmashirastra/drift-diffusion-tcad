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
    # hole-flux Bernoulli pieces: the same arrays as the electron ones unless band-gap narrowing shifts the
    # carriers' effective potentials apart (u + theta for electrons, u - theta for holes; d7-models)
    hBp: np.ndarray | None = None
    hBm: np.ndarray | None = None
    hdB: np.ndarray | None = None
    hdBm: np.ndarray | None = None

    def __post_init__(self):
        if self.hBp is None:
            self.hBp, self.hBm, self.hdB, self.hdBm = self.Bp, self.Bm, self.dB, self.dBm

    def largest_term(self, n, p) -> float:
        """J0/q: the largest single one-sided SG term on the mesh (the scale of the numbers that cancel)."""
        return float(np.max(np.abs(np.r_[self.cn * self.Bp * n[1:], self.cn * self.Bm * n[:-1],
                                         self.cp * self.hBp * p[:-1], self.cp * self.hBm * p[1:]])))


class DDSystem1D:
    """Discrete drift-diffusion system on an all-silicon 1D device.

    device : structure.Device1D (node doping Nd, Na >= 0, contacts on nodes)
    consts : constants.Constants
    recombination : object with ``rate(n, p, ni) -> (R, dR/dn, dR/dp)``
    mobility : object with ``edge(Nd_edge, Na_edge) -> (mu_n, mu_p)`` (cm^2/Vs per edge). Optional (d7-models):
        - ``carrier_dependent`` true and ``node(n, p) -> (mu_n, dmu_n/dn, dmu_n/dp, mu_p, dmu_p/dn, dmu_p/dp)`` per
          node (Klaassen): the low-field edge mobility is the geometric mean of the two node values (DEVSIM
          Klaassen.py CreateGeometricMean), re-evaluated at every residual call;
        - ``field_on`` true and ``field_edge(mu_n, mu_p, E) -> (mu_n(E), dmu_n/dE, dmu_n/dmu_L, mu_p(E), ...)``
          (Canali, D7): the edge mobility follows the edge field E = -(psi_{i+1} - psi_i)/h (V/cm).
        The Jacobian gets the chain-rule terms F/mu dmu/d(var) for both.
    """

    def __init__(self, device, consts, recombination, mobility, image_force=False, Nc=None, Nv=None, ni_nodes=None):
        """ni_nodes: effective intrinsic density n_ie per node (band-gap narrowing bundle, physics.bgn). Then
        n = n_ie e^u, p = n_ie e^-u at equilibrium and the SG fluxes use u + theta (electrons) and u - theta
        (holes), theta = ln(n_ie/n_i) (symmetric split of the apparent narrowing between the bands).
        image_force, Nc, Nv: Schottky options (dd/contacts.py)."""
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
        self.dtheta = None
        if ni_nodes is not None:
            nie = np.broadcast_to(np.asarray(ni_nodes, float), (self.N,)).copy()
            if np.any(~(nie > 0)):
                raise RefusalError("effective intrinsic density must be positive")
            self.ni = nie
            th = np.log(nie / consts.ni)
            self.dtheta = np.diff(th) if np.any(th != 0) else None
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
        self.carrier_dep = bool(getattr(mobility, "carrier_dependent", False))
        self.variable_mobility = self.field_on or self.carrier_dep
        self.qf_lagged = bool(getattr(mobility, "qf_lagged", False))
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
        # interleaved [u, n, p] per node with nearest-neighbour coupling: |row - col| <= 5 (banded LU in Newton)
        self.bandwidth = (5, 5)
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
    def edge_mobility(self, u, n, p):
        """Edge mobilities and their derivatives for the current state (dict of per-edge arrays).

        Keys: mu_n, mu_p; dn_du (d mu_n / d u_J; d/d u_I is the negative), dn_nI, dn_nJ, dn_pI, dn_pJ and the same
        with dp_ for holes. All zero when the mobility is constant on the edges."""
        z = np.zeros_like(self.mu_n0)
        out = dict(mu_n=self.mu_n0, mu_p=self.mu_p0)
        for k in ("dn_du", "dn_nI", "dn_nJ", "dn_pI", "dn_pJ", "dp_du", "dp_nI", "dp_nJ", "dp_pI", "dp_pJ"):
            out[k] = z
        if self.carrier_dep:
            mn, mn_n, mn_p, mp, mp_n, mp_p = self.mob.node(n, p)
            en = np.sqrt(mn[:-1] * mn[1:])
            ep = np.sqrt(mp[:-1] * mp[1:])
            out.update(mu_n=en, mu_p=ep,
                       dn_nI=0.5 * en / mn[:-1] * mn_n[:-1], dn_nJ=0.5 * en / mn[1:] * mn_n[1:],
                       dn_pI=0.5 * en / mn[:-1] * mn_p[:-1], dn_pJ=0.5 * en / mn[1:] * mn_p[1:],
                       dp_nI=0.5 * ep / mp[:-1] * mp_n[:-1], dp_nJ=0.5 * ep / mp[1:] * mp_n[1:],
                       dp_pI=0.5 * ep / mp[:-1] * mp_p[:-1], dp_pJ=0.5 * ep / mp[1:] * mp_p[1:])
        if self.field_on:
            E = -self.Vt * np.diff(u) / self.h
            mn, dn_dE, dn_dL, mp, dp_dE, dp_dL = self.mob.field_edge(out["mu_n"], out["mu_p"], E)
            for k in ("dn_nI", "dn_nJ", "dn_pI", "dn_pJ"):
                out[k] = out[k] * dn_dL
            for k in ("dp_nI", "dp_nJ", "dp_pI", "dp_pJ"):
                out[k] = out[k] * dp_dL
            out.update(mu_n=mn, mu_p=mp, dn_du=dn_dE * (-self.Vt / self.h), dp_du=dp_dE * (-self.Vt / self.h))
        return out

    def freeze_qf_mobility(self, u, n, p) -> float:
        """Lagged quasi-Fermi driving force (D7 guide P2): set the edge mobilities to Canali at the quasi-Fermi
        gradients of the state (u, n, p) and return the largest relative change. phi_n = psi - U_T ln(n/n_ie),
        phi_p = psi + U_T ln(p/n_ie); G = (phi_{i+1} - phi_i)/h."""
        ni = self.ni
        phin = self.Vt * (u - np.log(n / ni))
        phip = self.Vt * (u + np.log(p / ni))
        mn, mp = self.mob.qf_edge(self.mu_n0, self.mu_p0, np.diff(phin) / self.h, np.diff(phip) / self.h)
        change = float(max(np.max(np.abs(mn / self.mu_n - 1)), np.max(np.abs(mp / self.mu_p - 1))))
        self.mu_n, self.mu_p = np.asarray(mn, float), np.asarray(mp, float)
        return change

    def fluxes(self, u, n, p) -> EdgeFluxes:
        d = np.diff(u)
        Bp, dB = _bern(d)
        Bm = Bp + d
        dBm = dB + 1.0
        if self.variable_mobility:
            m = self.edge_mobility(u, n, p)
            self.mu_n, self.mu_p = m["mu_n"], m["mu_p"]
        cn = self.mu_n * self.Vt / self.h
        cp = self.mu_p * self.Vt / self.h
        if self.dtheta is None:
            Fn = cn * (Bp * n[1:] - Bm * n[:-1])
            Fp = cp * (Bp * p[:-1] - Bm * p[1:])
            return EdgeFluxes(d, Bp, Bm, dB, dBm, cn, cp, Fn, Fp)
        dn_ = d + self.dtheta
        dh_ = d - self.dtheta
        eBp, edB = _bern(dn_)
        eBm = eBp + dn_
        hBp, hdB = _bern(dh_)
        hBm = hBp + dh_
        Fn = cn * (eBp * n[1:] - eBm * n[:-1])
        Fp = cp * (hBp * p[:-1] - hBm * p[1:])
        return EdgeFluxes(d, eBp, eBm, edB, edB + 1.0, cn, cp, Fn, Fp, hBp, hBm, hdB, hdB + 1.0)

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
        """Residual F (length M) on free nodes and, if jac, the sparse Jacobian dF/d(u, n, p) (CSC); with
        jac="coo" the Jacobian comes as (rows, cols, vals) with duplicates to be summed (banded Newton path)."""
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
        # the sparsity pattern is fixed for a system: compute the (rows, cols, mask) of each add() call once
        pat = getattr(self, "_pattern", None)
        build = pat is None
        if build:
            pat = []
        ncall = [0]

        def add(eq, var, i, j, v):
            if build:
                ii = idx[i]
                jj = idx[j]
                m = (ii >= 0) & (jj >= 0)
                pat.append((3 * ii[m] + eq, 3 * jj[m] + var, m, i.shape))
            r_, c_, m, shp = pat[ncall[0]]
            ncall[0] += 1
            rows.append(r_)
            cols.append(c_)
            vals.append(np.broadcast_to(v, shp)[m])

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
        dFp_du = ef.cp * (ef.hdB * p[:-1] - ef.hdBm * p[1:])
        dFp_dpI = ef.cp * ef.hBp
        dFp_dpJ = -ef.cp * ef.hBm
        mvar = self.edge_mobility(u, n, p) if self.variable_mobility else None
        if mvar is not None:   # F = mu(...) G: dF/dvar += F/mu dmu/dvar; the field term is antisymmetric in I, J
            rn = ef.Fn / mvar["mu_n"]
            rp = ef.Fp / mvar["mu_p"]
            dFn_du = dFn_du + rn * mvar["dn_du"]
            dFp_du = dFp_du + rp * mvar["dp_du"]
        for eqn, sgn in ((I, 1.0), (J, -1.0)):
            add(1, 0, eqn, J, sgn * dFn_du)
            add(1, 0, eqn, I, -sgn * dFn_du)
            add(1, 1, eqn, J, sgn * dFn_dnJ)
            add(1, 1, eqn, I, sgn * dFn_dnI)
            add(2, 0, eqn, J, sgn * dFp_du)
            add(2, 0, eqn, I, -sgn * dFp_du)
            add(2, 2, eqn, I, sgn * dFp_dpI)
            add(2, 2, eqn, J, sgn * dFp_dpJ)
        if mvar is not None and self.carrier_dep:
            for eqn, sgn in ((I, 1.0), (J, -1.0)):
                add(1, 1, eqn, I, sgn * rn * mvar["dn_nI"])
                add(1, 1, eqn, J, sgn * rn * mvar["dn_nJ"])
                add(1, 2, eqn, I, sgn * rn * mvar["dn_pI"])
                add(1, 2, eqn, J, sgn * rn * mvar["dn_pJ"])
                add(2, 1, eqn, I, sgn * rp * mvar["dp_nI"])
                add(2, 1, eqn, J, sgn * rp * mvar["dp_nJ"])
                add(2, 2, eqn, I, sgn * rp * mvar["dp_pI"])
                add(2, 2, eqn, J, sgn * rp * mvar["dp_pJ"])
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
        if build:
            self._pattern = pat
        rr = np.concatenate(rows)
        cc = np.concatenate(cols)
        vv = np.concatenate(vals)
        if self.robin:   # identity rows: drop the bulk entries, put the row weight on the diagonal
            keep = ~self.identity_rows[rr]
            w = self._identity_scale()
            k = np.flatnonzero(w)
            rr = np.r_[rr[keep], k]
            cc = np.r_[cc[keep], k]
            vv = np.r_[vv[keep], w[k]]
        if jac == "coo":
            return F, (rr, cc, vv)
        return F, sp.csc_matrix((vv, (rr, cc)), shape=(self.M, self.M))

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
