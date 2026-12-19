"""Independent 1D drift-diffusion reference for the DEVSIM parity tests (not part of the package).

Purpose: a second, separately written implementation of exactly the equations DEVSIM 2.13.0 solves in diode_1d.py
(simple_physics.py / simple_dd.py; research/1219/guides/D4.md sec. 2-3, port of guides/scripts/d4_indep_diode.py),
so that the fixtures, the minority-flux current estimator and the B2 decomposition are checked without DEVSIM and
before the package solver exists. The package solver (dd.solve_bias_1d) is tested against the same fixtures.

Equations (node-centred finite volumes, node i, edge i = (i, i+1), h_i, control length V_i):
  F_psi,i = eps (psi_{i+1}-psi_i)/h_i - eps (psi_i-psi_{i-1})/h_{i-1} + q (p_i - n_i + C_i) V_i
  F_n,i   = Jn_{i+1/2} - Jn_{i-1/2} - q R_i V_i,     F_p,i = Jp_{i+1/2} - Jp_{i-1/2} + q R_i V_i
  Jn_{i+1/2} = (q mu_n V_t / h_i) [n_{i+1} B(du) - n_i B(-du)],  Jp_{i+1/2} = (q mu_p V_t / h_i) [p_i B(du) - p_{i+1} B(-du)]
  du = (psi_{i+1} - psi_i)/V_t; R = (np - n_i^2)/(tau_p (n + n_i) + tau_n (p + n_i)).
  Dirichlet contacts: psi = V + V_t asinh(C/2n_i), n, p = neutral values (majority from the root, minority n_i^2/maj).
Edge fluxes Jn, Jp are conventional current densities positive in +x (A/cm^2).
Terminal current into the first contact (minority-flux estimator, D4 guide P3; verify list B5):
  J_top = Jn_{1/2} + Jp_{N-1/2} + q sum_i R_i V_i   (exact identity in 1D steady state; no cancellation).
"""
from __future__ import annotations

import math

import numpy as np
import scipy.sparse as sps
import scipy.sparse.linalg as spla


def bern(z):
    """B(z) = z/(e^z - 1), series near 0."""
    z = np.asarray(z, float)
    out = np.empty_like(z)
    s = np.abs(z) < 1e-4
    out[s] = 1 - z[s] / 2 + z[s] ** 2 / 12
    zl = z[~s]
    out[~s] = zl / np.expm1(zl)
    return out


def dbern(z):
    z = np.asarray(z, float)
    out = np.empty_like(z)
    s = np.abs(z) < 1e-4
    out[s] = -0.5 + z[s] / 6
    zl = z[~s]
    B = zl / np.expm1(zl)
    out[~s] = B * (1 - B) / zl - B
    return out


class Diode1D:
    """Coupled Newton solver on a fixed node list. Parameters in cm, V, s units (parity defaults)."""

    def __init__(self, x, Nd, Na, q=1.6e-19, k=1.3806503e-23, eps0=8.85e-14, eps_r=11.1, ni=1e10, mun=400.0,
                 mup=200.0, taun=1e-8, taup=1e-8, T=300.0):
        self.x = np.asarray(x, float)
        self.C = np.asarray(Nd, float) - np.asarray(Na, float)
        self.q, self.ni, self.mun, self.mup, self.taun, self.taup = q, ni, mun, mup, taun, taup
        self.Vt = k * T / q
        self.eps = eps_r * eps0
        self.h = np.diff(self.x)
        self.vol = np.zeros_like(self.x)
        self.vol[:-1] += self.h / 2
        self.vol[1:] += self.h / 2
        self.M = self.x.size

    def neutral(self, C):
        C = np.asarray(C, float)
        s = np.sqrt(C * C + 4 * self.ni ** 2)
        maj_n = np.where(C >= 0, (C + s) / 2, 0.0)
        maj_p = np.where(C < 0, (s - C) / 2, 0.0)
        n = np.where(C >= 0, maj_n, self.ni ** 2 / np.where(C < 0, maj_p, 1.0))
        p = np.where(C < 0, maj_p, self.ni ** 2 / np.where(C >= 0, maj_n, 1.0))
        return n, p

    def fluxes(self, psi, n, p):
        du = (psi[1:] - psi[:-1]) / self.Vt
        Bp, Bm = bern(du), bern(-du)
        Jn = self.q * self.mun * self.Vt / self.h * (n[1:] * Bp - n[:-1] * Bm)
        Jp = self.q * self.mup * self.Vt / self.h * (p[:-1] * Bp - p[1:] * Bm)
        return Jn, Jp, du, Bp, Bm

    def srh(self, n, p):
        den = self.taup * (n + self.ni) + self.taun * (p + self.ni)
        num = n * p - self.ni ** 2
        R = num / den
        return R, (p * den - num * self.taup) / den ** 2, (n * den - num * self.taun) / den ** 2

    def _system(self, u, V):
        M, q, Vt = self.M, self.q, self.Vt
        psi, n, p = u[:M], u[M:2 * M], u[2 * M:]
        Jn, Jp, du, Bp, Bm = self.fluxes(psi, n, p)
        dBp, dBm = dbern(du), -dbern(-du)
        D = self.eps * (psi[1:] - psi[:-1]) / self.h
        R, dRn, dRp = self.srh(n, p)
        F = np.zeros(3 * M)
        Fpsi = q * (p - n + self.C) * self.vol
        Fpsi[:-1] += D
        Fpsi[1:] -= D
        Fn = -q * R * self.vol
        Fn[:-1] += Jn
        Fn[1:] -= Jn
        Fp = q * R * self.vol
        Fp[:-1] += Jp
        Fp[1:] -= Jp
        F[:M], F[M:2 * M], F[2 * M:] = Fpsi, Fn, Fp
        rows, cols, vals = [], [], []

        def add(r, c, v):
            rows.append(r)
            cols.append(c)
            vals.append(np.broadcast_to(v, np.shape(r)))

        idx = np.arange(M)
        add(idx, M + idx, -q * self.vol)
        add(idx, 2 * M + idx, q * self.vol)
        add(M + idx, M + idx, -q * self.vol * dRn)
        add(M + idx, 2 * M + idx, -q * self.vol * dRp)
        add(2 * M + idx, M + idx, q * self.vol * dRn)
        add(2 * M + idx, 2 * M + idx, q * self.vol * dRp)
        a, b = idx[:-1], idx[1:]
        cn = q * self.mun * Vt / self.h
        cp = q * self.mup * Vt / self.h
        dJn_da = cn * (n[1:] * dBp - n[:-1] * dBm) * (-1 / Vt)
        dJp_da = cp * (p[:-1] * dBp - p[1:] * dBm) * (-1 / Vt)
        for s, node in ((1.0, a), (-1.0, b)):
            add(node, a, -s * self.eps / self.h)
            add(node, b, s * self.eps / self.h)
            add(M + node, a, s * dJn_da)
            add(M + node, b, -s * dJn_da)
            add(M + node, M + b, s * cn * Bp)
            add(M + node, M + a, -s * cn * Bm)
            add(2 * M + node, a, s * dJp_da)
            add(2 * M + node, b, -s * dJp_da)
            add(2 * M + node, 2 * M + a, s * cp * Bp)
            add(2 * M + node, 2 * M + b, -s * cp * Bm)
        J = sps.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                           shape=(3 * M, 3 * M)).tocsr().tolil()
        nc, pc = self.neutral(self.C[[0, -1]])
        targets = {0: (V + Vt * math.asinh(self.C[0] / (2 * self.ni)), nc[0], pc[0]),
                   M - 1: (Vt * math.asinh(self.C[-1] / (2 * self.ni)), nc[1], pc[1])}
        for node, vals3 in targets.items():
            for off, val in zip((0, M, 2 * M), vals3):
                r = off + node
                J.rows[r], J.data[r] = [r], [1.0]
                F[r] = u[r] - val
        return F, J.tocsc()

    def initial(self):
        n0, p0 = self.neutral(self.C)
        return np.concatenate([self.Vt * np.arcsinh(self.C / (2 * self.ni)), n0, p0])

    def solve(self, V, u=None, max_iter=80, rtol=1e-14):
        """Newton with DEVSIM-like updates (log damping on psi, positivity on n, p). Returns (u, iterations)."""
        M = self.M
        u = self.initial() if u is None else u.copy()
        for it in range(max_iter):
            F, J = self._system(u, V)
            d = -spla.spsolve(J, F)
            dpsi = np.sign(d[:M]) * self.Vt * np.log1p(np.abs(d[:M]) / self.Vt)
            dc, cur = d[M:], u[M:]
            neg = cur + dc <= 0
            fac = np.ones_like(dc)
            fac[neg] = 0.5 * cur[neg] / np.abs(dc[neg])
            dc = dc * np.minimum(fac, 1.0)
            u = u + np.concatenate([dpsi, dc])
            rel = max(np.max(np.abs(dpsi)) / 1.0, np.max(np.abs(dc) / (np.abs(u[M:]) + 1e-3)))
            if rel < rtol and it > 2:
                return u, it + 1
        raise RuntimeError(f"reference Newton did not converge at V = {V}")

    def split(self, u):
        M = self.M
        return u[:M], u[M:2 * M], u[2 * M:]

    def terminal_current(self, psi, n, p):
        """Minority-flux estimator, A/cm^2 into the first contact; also returns (diffusion part, q int R)."""
        Jn, Jp, *_ = self.fluxes(psi, n, p)
        R, *_ = self.srh(n, p)
        diff = Jn[0] + Jp[-1]
        rec = self.q * float(np.sum(R * self.vol))
        return diff + rec, diff, rec


def sweep(dev: Diode1D, voltages):
    """Solve at each bias, stepping from the previous solution. Returns list of dicts (V, psi, n, p, J, diff, rec)."""
    out, u = [], None
    for V in voltages:
        u, its = dev.solve(V, u)
        psi, n, p = dev.split(u)
        J, diff, rec = dev.terminal_current(psi, n, p)
        out.append({"V": V, "psi": psi, "n": n, "p": p, "J": J, "diff": diff, "rec": rec, "iterations": its})
    return out
