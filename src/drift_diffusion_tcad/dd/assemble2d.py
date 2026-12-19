"""Coupled 2D drift-diffusion residual and analytic Jacobian on a tensor box-method mesh (D6; owner d6-2d).

Same equations and unknown layout as the 1D system (dd/assemble1d.py, D3 guide sec. 2), on the edge graph of a
Mesh2D: unknowns per free node interleaved [u, n, p], u = psi/U_T, rows divided by q, so every row is in cm^-1 (per cm
of depth):

  Poisson  : sum_e (G_e U_T/q)(u_nbr - u_k) + (p - n + C)_k A^Si_k (+ Q_f L^if_k) = 0
  electrons: sum_e Fn_e(out of k) - R_k A^Si_k = 0
  holes    : sum_e Fp_e(out of k) + R_k A^Si_k = 0

G_e = half-face electrostatic coupling (sum_m eps_m geom_m, referee fix 9); Scharfetter-Gummel edge fluxes use only
the semiconductor half-faces, Fn_e = mu_n U_T w^Si_e [B(D) n_b - B(-D) n_a], Fp_e = mu_p U_T w^Si_e [B(D) p_a - B(-D)
p_b], D = u_b - u_a, positive from a to b (the 1D kernel with 1/h replaced by w^Si = dual face / edge length).
Nodes with no semiconductor area (oxide) keep only psi: their n, p entries are dummies pinned at n_i by the rows
n - n_i = 0 and p - n_i = 0, so the 1D Newton (dd/newton.py, per-node density scaling, positivity cap, Armijo) is
reused unchanged. Contacts: ohmic nodes fix (u, n, p) (stable majority-first densities), gate nodes fix u.
Mobility per edge from the edge-averaged donor and acceptor totals (referee fix 6), via the same model objects as 1D.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from ..constants import contact_densities, contact_potential
from ..errors import RefusalError
from ..structure2d import Device2D

try:  # shared D1 kernel
    from ..kernels.bernoulli import bernoulli_pair as _bern  # type: ignore
except Exception:  # pragma: no cover
    from .bernoulli_local import bernoulli_and_derivative as _bern


class DDSystem2D:
    """Discrete 2D drift-diffusion system; method names follow DDSystem1D so dd.newton.newton_solve applies."""

    def __init__(self, device: Device2D, consts, recombination, mobility):
        if len(device.contacts) < 2:
            raise RefusalError("drift-diffusion needs at least two contacts")
        self.device, self.consts, self.rec, self.mob = device, consts, recombination, mobility
        mesh = device.mesh
        self.N = mesh.n_nodes
        self.Vt, self.ni = consts.Vt, consts.ni
        edges, length, _ = mesh.edge_arrays()
        G = mesh.couple(device.eps_by_material(consts))
        ws = mesh.half_face_geom(device.semiconductor) if device.semiconductor in mesh.materials() else 0.0 * G
        keep = G != 0.0
        self.edges, self.length = edges[keep], length[keep]
        self.a, self.b = self.edges[:, 0], self.edges[:, 1]
        self.g = G[keep] * self.Vt / consts.q              # cm^-1 per unit u
        self.ws = ws[keep]
        self.vol = mesh.vol_by_material(device.semiconductor)
        self.semi = self.vol > 0
        self.active = mesh.graph().active()
        Nd, Na = device.Nd.ravel(), device.Na.ravel()
        self.C = Nd - Na
        self.Cvol = self.C * self.vol
        mats = mesh.materials()
        self.sheet = np.zeros(self.N)
        if device.Qf != 0.0 and "SiO2" in mats and device.semiconductor in mats:
            self.sheet = device.Qf * mesh.interface_length(device.semiconductor, "SiO2")
        mu_n, mu_p = mobility.edge(0.5 * (Nd[self.a] + Nd[self.b]), 0.5 * (Na[self.a] + Na[self.b]))
        self.mu_n = np.broadcast_to(np.asarray(mu_n, float), self.ws.shape).copy()
        self.mu_p = np.broadcast_to(np.asarray(mu_p, float), self.ws.shape).copy()
        if np.any(self.mu_n[self.ws > 0] <= 0) or np.any(self.mu_p[self.ws > 0] <= 0):
            raise RefusalError("mobility must be positive")
        fixed = ~self.active
        self.kind = {}
        for c in device.contacts:
            fixed[c.nodes] = True
            for k in c.nodes:
                self.kind[int(k)] = c.kind
        self.fixed = fixed
        self.free = np.flatnonzero(~fixed)
        self.index = -np.ones(self.N, int)
        self.index[self.free] = np.arange(self.free.size)
        self.M = 3 * self.free.size
        self.dummy = ~self.semi                                  # nodes whose n, p are pinned dummies
        self.source = None

    # ---------------------------------------------------------------- contacts and packing
    def contact_values(self, bias: dict):
        """Full-length (u, n, p) with fixed values on contact nodes and n_i elsewhere."""
        names = {c.name for c in self.device.contacts}
        for k, v in bias.items():
            if k not in names:
                raise RefusalError(f"bias names unknown contact {k!r}; contacts are {sorted(names)}")
            if not np.isfinite(v):
                raise RefusalError(f"bias on {k!r} is not finite")
        u = np.zeros(self.N)
        n = np.full(self.N, self.ni)
        p = np.full(self.N, self.ni)
        for c in self.device.contacts:
            V = float(bias.get(c.name, 0.0))
            if c.kind == "ohmic":
                C = self.C[c.nodes]
                u[c.nodes] = contact_potential(C, self.consts) / self.Vt + V / self.Vt
                nc, pc = contact_densities(C, self.consts)
                n[c.nodes], p[c.nodes] = nc, pc
            else:
                u[c.nodes] = (V - c.phi_mi) / self.Vt
        return u, n, p

    def pack(self, u, n, p):
        z = np.empty(self.M)
        z[0::3] = u[self.free]
        z[1::3] = n[self.free]
        z[2::3] = p[self.free]
        return z

    def unpack(self, z, ufix, nfix, pfix):
        u, n, p = ufix.copy(), nfix.copy(), pfix.copy()
        u[self.free] = z[0::3]
        n[self.free] = z[1::3]
        p[self.free] = z[2::3]
        return u, n, p

    # ---------------------------------------------------------------- physics
    def fluxes(self, u, n, p):
        d = u[self.b] - u[self.a]
        Bp, dB = _bern(d)
        Bm = Bp + d
        cn = self.mu_n * self.Vt * self.ws
        cp = self.mu_p * self.Vt * self.ws
        Fn = cn * (Bp * n[self.b] - Bm * n[self.a])
        Fp = cp * (Bp * p[self.a] - Bm * p[self.b])
        return d, Bp, Bm, dB, cn, cp, Fn, Fp

    def largest_term(self, u, n, p) -> float:
        d, Bp, Bm, dB, cn, cp, Fn, Fp = self.fluxes(u, n, p)
        return float(np.max(np.abs(np.r_[cn * Bp * n[self.b], cn * Bm * n[self.a], cp * Bp * p[self.a],
                                         cp * Bm * p[self.b]])))

    def _scatter(self, F):
        out = np.zeros(self.N)
        np.add.at(out, self.a, F)
        np.add.at(out, self.b, -F)
        return out

    def node_residuals(self, u, n, p):
        """Full-length (FP, FN, FH, R): Poisson, electron, hole rows in cm^-1 (contact rows included)."""
        d, Bp, Bm, dB, cn, cp, Fn, Fp = self.fluxes(u, n, p)
        R, _, _ = self.rec.rate(n, p, self.ni)
        R = np.where(self.semi, R, 0.0)
        FP = self._scatter(self.g * d) + (p - n) * self.vol + self.Cvol + self.sheet
        FN = self._scatter(Fn) - R * self.vol
        FH = self._scatter(Fp) + R * self.vol
        FN = np.where(self.dummy, n - self.ni, FN)
        FH = np.where(self.dummy, p - self.ni, FH)
        if self.source is not None:
            Sps, Sn, Sp = self.source
            FP = FP - Sps * self.vol
            FN = FN - Sn * self.vol
            FH = FH + Sp * self.vol
        return FP, FN, FH, R

    def residual(self, u, n, p, jac=True):
        FP, FN, FH, _ = self.node_residuals(u, n, p)
        fr = self.free
        F = np.empty(self.M)
        F[0::3] = FP[fr]
        F[1::3] = FN[fr]
        F[2::3] = FH[fr]
        if not jac:
            return F
        d, Bp, Bm, dB, cn, cp, Fn, Fp = self.fluxes(u, n, p)
        _, Rn, Rp = self.rec.rate(n, p, self.ni)
        Rn = np.where(self.semi, Rn, 0.0)
        Rp = np.where(self.semi, Rp, 0.0)
        idx = self.index
        rows, cols, vals = [], [], []

        def add(eq, var, i, j, v):
            ii, jj = idx[i], idx[j]
            m = (ii >= 0) & (jj >= 0)
            if eq > 0:
                m &= ~self.dummy[i]
            rows.append(3 * ii[m] + eq)
            cols.append(3 * jj[m] + var)
            vals.append(np.broadcast_to(v, i.shape)[m])

        a, b = self.a, self.b
        nd = np.arange(self.N)
        add(0, 0, a, a, -self.g)
        add(0, 0, a, b, self.g)
        add(0, 0, b, b, -self.g)
        add(0, 0, b, a, self.g)
        add(0, 1, nd, nd, -self.vol)
        add(0, 2, nd, nd, self.vol)
        dFn_du = cn * (dB * n[b] - (dB + 1.0) * n[a])        # dFn/du_b = -dFn/du_a
        dFp_du = cp * (dB * p[a] - (dB + 1.0) * p[b])
        for eqn, sgn in ((a, 1.0), (b, -1.0)):
            add(1, 0, eqn, b, sgn * dFn_du)
            add(1, 0, eqn, a, -sgn * dFn_du)
            add(1, 1, eqn, b, sgn * cn * Bp)
            add(1, 1, eqn, a, -sgn * cn * Bm)
            add(2, 0, eqn, b, sgn * dFp_du)
            add(2, 0, eqn, a, -sgn * dFp_du)
            add(2, 2, eqn, a, sgn * cp * Bp)
            add(2, 2, eqn, b, -sgn * cp * Bm)
        add(1, 1, nd, nd, -Rn * self.vol)
        add(1, 2, nd, nd, -Rp * self.vol)
        add(2, 1, nd, nd, Rn * self.vol)
        add(2, 2, nd, nd, Rp * self.vol)
        dm = np.flatnonzero(self.dummy & (idx >= 0))
        rows += [3 * idx[dm] + 1, 3 * idx[dm] + 2]
        cols += [3 * idx[dm] + 1, 3 * idx[dm] + 2]
        vals += [np.ones(dm.size), np.ones(dm.size)]
        return F, sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                                shape=(self.M, self.M))

    # ---------------------------------------------------------------- currents
    def edge_outflow(self, u, n, p):
        """Pure edge outflows (O^n, O^p) per node (cm^-1 s^-1), conventional-current sense."""
        d, Bp, Bm, dB, cn, cp, Fn, Fp = self.fluxes(u, n, p)
        return self._scatter(Fn), self._scatter(Fp)

    def contact_currents(self, u, n, p, method="auto") -> dict:
        """{contact: current from the contact into the device} (A/cm).

        "residual": I_c = q sum_{k in c} (O^n_k + O^p_k) (edge outflow from the contact nodes; exact Kirchhoff sum).
        "minority" (two ohmic contacts of opposite type; the D3 estimator in 2D): with p-type contact A and n-type B,
        I_A = q [sum_A O^n - sum_B O^p + sum_free R A^Si], I_B = -I_A. Both are identities of the converged discrete
        system; the minority form avoids the cancellation of majority fluxes of size J0 at low bias (D3 P4).
        "auto" picks minority when it applies.
        """
        On, Op = self.edge_outflow(u, n, p)
        q = self.consts.q
        cts = self.device.contacts
        ohm = [c for c in cts if c.kind == "ohmic"]
        use_min = False
        if method in ("auto", "minority") and len(cts) == 2 and len(ohm) == 2:
            s = [np.sign(self.C[c.nodes]).mean() for c in ohm]
            use_min = s[0] * s[1] < 0 and all(abs(v) == 1 for v in s)
        if method == "minority" and not use_min:
            raise RefusalError("minority-current form needs two ohmic contacts of opposite doping type")
        if use_min:
            A, B = (ohm[0], ohm[1]) if s[0] < 0 else (ohm[1], ohm[0])
            R, _, _ = self.rec.rate(n, p, self.ni)
            rsum = float(np.sum(np.where(self.semi, R, 0.0)[self.free] * self.vol[self.free]))
            IA = q * (float(On[A.nodes].sum()) - float(Op[B.nodes].sum()) + rsum)
            return {A.name: IA, B.name: -IA}
        return {c.name: q * float((On[c.nodes] + Op[c.nodes]).sum()) for c in cts}
