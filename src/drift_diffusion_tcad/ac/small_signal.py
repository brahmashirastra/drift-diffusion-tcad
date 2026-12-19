"""Small-signal (AC) analysis on the 1D box-method drift-diffusion model (D8, owner d8-cv).

Sources: Laux 1985 (doi 10.1109/T-ED.1985.22235) eq. 9-13, sinusoidal steady state (J + j w M) X = B on the dc
Jacobian; research/1219/cv-report.md sec. 2.4 (formulation that works in inversion), guides/D8.md sec. 2-3.

Formulation (cv-report s2.4). Unknowns are the potential and the quasi-Fermi levels in thermal-voltage units,
Y = [d psi (all nodes), f_n = d phi_n / U_T, f_p = d phi_p / U_T]. With n = n_i exp((psi - phi_n)/U_T) the
Scharfetter-Gummel flux is written as

    J_n/q = (D_n/h) B(D) n_i e^{psi_b/U_T} (e^{-phi_nb/U_T} - e^{-phi_na/U_T}),    D = (psi_b - psi_a)/U_T

so its d psi coefficients carry the factor (n_b - n_a e^D), computed from the quasi-Fermi difference. At zero dc
current that factor is exactly zero and the d psi terms in the carrier rows cancel exactly (holes alike; SRH as
n p - n_i^2 = n_i^2 expm1((phi_p - phi_n)/U_T)). The carrier rows are then replaced by running current balances:
row i is the exact (analytically built, never floating-point summed) sum of rows s..i, so only the flux of edge
i+1/2 (and the segment's entry edge, which is zero next to an oxide) survives. Round-off in the huge inversion-layer
conductances then cannot create minority carriers; without this the low-frequency inversion capacitance is noise
(cv-report finding 1, also in DEVSIM).

Residual signs (box method, x in cm, densities cm^-3, conventional current densities A/cm^2):
  Poisson (all nodes):  sum_e eps_e (psi_j - psi_i)/h_e + q V_i^Si (p - n + N_D - N_A) [+ q Qf at the interface] = 0
  electrons (Si nodes): (J_n,i+1/2 - J_n,i-1/2)/q - V_i (R_i + dn_i/dt) = 0
  holes     (Si nodes): -(J_p,i+1/2 - J_p,i-1/2)/q - V_i (R_i + dp_i/dt) = 0
Contacts: ohmic d psi = V_ac, f_n = f_p = V_ac/U_T (equals Laux's dn = dp = 0); gate d psi = V_ac, no carriers.

Terminal current (guides/D8.md s3): in 1D the total small-signal current J_n + J_p + j w eps (psi_a - psi_b)/h is
the same on every edge in exact arithmetic. It is read at the edge with the smallest (mu_n n + mu_p p)/h (an oxide
edge for a MOS gate, the junction for a diode), and the spread over all edges is reported as the extraction error.
Admittance Y[c, d] = current flowing from contact c into the device per volt applied at contact d (S/cm^2 in 1D).
C = Im Y / w and G = Re Y. At f = 0 the first-order term in w is computed exactly (J X1 = -M X0, Laux p2).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sps
import scipy.sparse.linalg as spla

from ..constants import Constants
from ..errors import RefusalError

__all__ = [
    "ACResult",
    "SmallSignalModel",
    "ac_solve",
    "admittance",
    "gate_charge_response",
    "hf_capacitance",
    "linearize",
]


# ----------------------------------------------------------------------------------------------- Bernoulli
def _bern(x):
    """B(x) = x/(e^x - 1), vectorised, series near 0."""
    x = np.asarray(x, float)
    out = np.empty_like(x)
    small = np.abs(x) < 1e-5
    xs = x[small]
    out[small] = 1.0 - xs / 2.0 + xs * xs / 12.0
    xl = x[~small]
    out[~small] = xl / np.expm1(xl)
    return out


def _dbern(x):
    """dB/dx, vectorised."""
    x = np.asarray(x, float)
    out = np.empty_like(x)
    small = np.abs(x) < 1e-4
    xs = x[small]
    out[small] = -0.5 + xs / 6.0 - xs ** 3 / 180.0
    xl = x[~small]
    big = xl > 700
    xm = np.where(big, 0.0, xl)
    em1 = np.expm1(xm)
    val = (em1 - xm * (em1 + 1.0)) / (em1 * em1)
    val = np.where(big, -xl * np.exp(-np.minimum(xl, 1e300)), val)  # B'(x) ~ -x e^{-x} for large x
    out[~small] = val
    return out


try:  # prefer the package kernel once the lead fills it in (same function; local copy is the fallback)
    from ..kernels.bernoulli import bernoulli as _kb  # type: ignore
    from ..kernels.bernoulli import bernoulli_deriv as _kdb
    _bern_k, _dbern_k = _kb, _kdb
except Exception:  # pragma: no cover - kernel not landed yet
    _bern_k, _dbern_k = _bern, _dbern


# ----------------------------------------------------------------------------------------------- traps
@dataclass
class InterfaceTraps:
    """Discrete interface-trap levels at one silicon node for the AC solve. E (eV from E_i), N (cm^-2 per level),
    kind (+1 donor, -1 acceptor; the small-signal charge is -q N d f either way), capture cross sections (cm^2) and
    thermal velocity (cm/s). Defaults: (100) steam oxide sigma_n 8.1e-16, sigma_p 4.3e-16, v_th 1e7 (traps-report,
    sze_ng2007 p390 read in that run; not re-read here)."""
    node: int
    E: np.ndarray
    N: np.ndarray
    kind: np.ndarray = None
    sigma_n: float = 8.1e-16
    sigma_p: float = 4.3e-16
    v_th: float = 1e7

    def __post_init__(self):
        self.E = np.atleast_1d(np.asarray(self.E, float))
        self.N = np.atleast_1d(np.asarray(self.N, float))
        if self.kind is None:
            self.kind = np.where(self.E < 0, 1.0, -1.0)
        if self.E.shape != self.N.shape or np.any(self.N < 0) or not np.all(np.isfinite(self.E)):
            raise RefusalError("trap levels: E and N same length, N >= 0, finite")
        if min(self.sigma_n, self.sigma_p, self.v_th) <= 0:
            raise RefusalError("cross sections and v_th must be > 0")

    @classmethod
    def from_spectrum(cls, node, spec, **kw):
        """From a D5 ``mos.oxide_charge.TrapSpectrum``."""
        return cls(node, spec.E, spec.N, spec.kind, **kw)


# ----------------------------------------------------------------------------------------------- results
@dataclass
class ACResult:
    """Small-signal result per frequency. Y[(i, j)] is a complex array over f (S/cm^2 in 1D): current from contact
    i into the device per volt at contact j. C[(i, j)] = Im Y / w (F/cm^2), G[(i, j)] = Re Y (S/cm^2).
    extraction_error[(i, j)]: max |J~(edge) - J~(chosen edge)| over edges (A/cm^2 per V), the current-read floor."""
    f: np.ndarray
    contacts: list
    Y: dict = field(default_factory=dict)
    C: dict = field(default_factory=dict)
    G: dict = field(default_factory=dict)
    extraction_error: dict = field(default_factory=dict)
    provenance: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------------------------- model
class SmallSignalModel:
    """Linearisation of the 1D drift-diffusion residual at a dc state, in quasi-Fermi unknowns.

    Build with :func:`linearize`. Attributes: ``J`` (steady Jacobian), ``M`` (d/d(j w) part), both with Dirichlet
    rows left in (set by :meth:`system`), index helpers, edge current coefficients ``Kc`` (conduction) and ``Kd``
    (displacement) per edge, as sparse row blocks over the unknowns.
    """

    def __init__(self, device, psi, phi_n, phi_p, consts: Constants, mu_n, mu_p, tau_n, tau_p, cumulative=("n", "p"),
                 balance="prefix", traps=None):
        mesh = device.mesh
        N = mesh.n_nodes
        self.device, self.consts, self.N = device, consts, N
        q, Vt, ni = consts.q, consts.Vt, consts.ni
        self.Vt = Vt
        x = mesh.x
        h = np.diff(x)
        mat = np.asarray(mesh.material)
        si_edge = mat == "Si"
        eps_e = np.where(si_edge, consts.eps_si_abs, np.where(mat == "SiO2", consts.eps_ox_abs, np.nan))
        if np.any(~np.isfinite(eps_e)):
            raise RefusalError(f"unknown edge material(s) {sorted(set(mat[~np.isfinite(eps_e)]))}")
        vsi = mesh.vol_by_material("Si")
        carrier = vsi > 0
        self.h, self.eps_e, self.si_edge, self.vsi, self.carrier = h, eps_e, si_edge, vsi, carrier

        psi = np.asarray(psi, float)
        fn = np.asarray(phi_n, float) / Vt * np.ones(N)
        fp = np.asarray(phi_p, float) / Vt * np.ones(N)
        u = psi / Vt
        n = np.where(carrier, ni * np.exp(u - fn), 0.0)
        p = np.where(carrier, ni * np.exp(fp - u), 0.0)
        self.psi, self.n, self.p, self.fn0, self.fp0 = psi, n, p, fn, fp

        # mobilities per edge
        mu_n = np.broadcast_to(np.asarray(mu_n, float), (N - 1,)).copy()
        mu_p = np.broadcast_to(np.asarray(mu_p, float), (N - 1,)).copy()
        self.mu_n, self.mu_p = mu_n, mu_p
        tau_n = np.broadcast_to(np.asarray(tau_n, float), (N,)).copy()
        tau_p = np.broadcast_to(np.asarray(tau_p, float), (N,)).copy()

        # Dirichlet nodes (contacts)
        self.contacts = list(device.contacts)
        dir_psi = np.zeros(N, bool)
        dir_car = ~carrier.copy()               # carrier unknowns fixed (identity rows) outside Si and at ohmics
        for c in self.contacts:
            if c.kind == "ohmic":
                if not carrier[c.node]:
                    raise RefusalError(f"ohmic contact {c.name!r} not on a silicon node")
                dir_psi[c.node] = True
                dir_car[c.node] = True
            elif c.kind == "gate":
                if carrier[c.node]:
                    raise RefusalError(f"gate contact {c.name!r} must sit on an oxide node")
                dir_psi[c.node] = True
            else:
                raise RefusalError(f"contact kind {c.kind!r} not supported by the AC solver yet")
        self.dir_psi, self.dir_car = dir_psi, dir_car

        iP = np.arange(N)
        iN = N + np.arange(N)
        iQ = 2 * N + np.arange(N)
        self.iP, self.iN, self.iQ = iP, iN, iQ
        self.cumulative = tuple(cumulative or ())
        if balance not in ("prefix", "dense"):
            raise RefusalError(f"balance must be 'prefix' or 'dense', not {balance!r}")
        self.balance = balance
        self.dir_car = dir_car
        nfree = sum(e - s + 1 for (s, e) in self._segments() if self._closed_entry(s))
        self.n_aux = nfree * len(self.cumulative) if balance == "prefix" else 0
        self.traps = traps
        self.n_trap = 0 if traps is None else int(np.size(traps.E))
        nU = 3 * N + self.n_aux + self.n_trap
        self.nU = nU
        self._aux_next = 3 * N

        # ---------------- edge fluxes (carrier edges only): coefficients on (psi_a, psi_b, f_a, f_b) ----------------
        a = np.arange(N - 1)
        b = a + 1
        D = (psi[b] - psi[a]) / Vt
        B, dB = _bern_k(D), _dbern_k(D)
        Dn, Dp = mu_n * Vt, mu_p * Vt
        ce = si_edge & carrier[a] & carrier[b]
        self.ce = ce
        # electrons: Jn/q = Dn/h B(D) Delta_n, Delta_n = n_b - n_a e^D = -n_b expm1(fn_b - fn_a)
        dfn = np.where(ce, fn[b] - fn[a], 0.0)
        Dl_n = np.where(ce, -n[b] * np.expm1(dfn), 0.0)
        gn = np.where(ce, Dn / h * B * n[b], 0.0)                       # coefficient of -(f_b) ...
        self.jn_dc = np.where(ce, q * Dn / h * B * Dl_n, 0.0)          # A/cm^2, +x
        cn_pa = np.where(ce, -Dn / (h * Vt) * dB * Dl_n, 0.0)
        cn_pb = np.where(ce, Dn / (h * Vt) * (dB + B) * Dl_n, 0.0)
        cn_fa = np.where(ce, gn * np.exp(dfn), 0.0)                     # = Dn/h B(-D) n_a
        cn_fb = -gn
        # holes: Jp/q = Dp/h B(D) Delta_p, Delta_p = p_a - p_b e^D = -p_a expm1(fp_b - fp_a)
        dfp = np.where(ce, fp[b] - fp[a], 0.0)
        Dl_p = np.where(ce, -p[a] * np.expm1(dfp), 0.0)
        gp = np.where(ce, Dp / h * B * p[a], 0.0)
        self.jp_dc = np.where(ce, q * Dp / h * B * Dl_p, 0.0)
        cp_pa = np.where(ce, -Dp / (h * Vt) * (dB + B) * Dl_p, 0.0)
        cp_pb = np.where(ce, Dp / (h * Vt) * dB * Dl_p, 0.0)
        cp_fa = gp
        cp_fb = np.where(ce, -gp * np.exp(dfp), 0.0)                    # = -Dp/h B(-D) p_b
        self.gn, self.gp = gn, gp

        # edge flux row blocks (per edge e, over unknowns): Fn_e = d(Jn/q), Fp_e = d(Jp/q)
        er = np.repeat(np.arange(N - 1), 4)
        self.flux = {
            "n": (np.column_stack([iP[a], iP[b], iN[a], iN[b]]), np.column_stack([cn_pa, cn_pb, cn_fa, cn_fb])),
            "p": (np.column_stack([iP[a], iP[b], iQ[a], iQ[b]]), np.column_stack([cp_pa, cp_pb, cp_fa, cp_fb])),
        }
        self.Fn = sps.csr_matrix((self.flux["n"][1].ravel(), (er, self.flux["n"][0].ravel())), shape=(N - 1, nU))
        self.Fp = sps.csr_matrix((self.flux["p"][1].ravel(), (er, self.flux["p"][0].ravel())), shape=(N - 1, nU))
        # displacement current per edge (coefficient of j w): eps (psi_a - psi_b)/h
        self.Kd = sps.csr_matrix((np.column_stack([eps_e / h, -eps_e / h]).ravel(),
                                  (np.repeat(np.arange(N - 1), 2), np.column_stack([iP[a], iP[b]]).ravel())),
                                 shape=(N - 1, nU))
        self.Kc = q * (self.Fn + self.Fp)

        # ---------------- local node terms: SRH and time ----------------
        tn = np.where(carrier, tau_n, 1.0)
        tp = np.where(carrier, tau_p, 1.0)
        n1 = p1 = ni
        den = np.where(carrier, tp * (n + n1) + tn * (p + p1), 1.0)
        dphi = np.where(carrier, fp - fn, 0.0)
        np_ = np.where(carrier, ni * ni * np.exp(dphi), 0.0)
        R = np.where(carrier, ni * ni * np.expm1(dphi) / den, 0.0)
        self.R = R
        # dR = np/den (f_p - f_n) - R/den [tau_p n (dpsi/Vt - f_n) + tau_n p (f_p - dpsi/Vt)]
        rp = -R / den * (tp * n / Vt - tn * p / Vt)
        rfn = -np_ / den + R / den * tp * n
        rfp = np_ / den - R / den * tn * p
        # local term L_k = V_k (dR_k + j w dn_k) for electrons; V_k (dR_k + j w dp_k) for holes
        V = vsi
        self.loc_J = {"n": (V * rp, V * rfn, V * rfp), "p": (V * rp, V * rfn, V * rfp)}
        # dn = n (dpsi/Vt - f_n); dp = p (f_p - dpsi/Vt)
        self.loc_M = {"n": (V * n / Vt, -V * n, np.zeros(N)), "p": (-V * p / Vt, np.zeros(N), V * p)}

        # ---------------- residual (dc) ----------------
        qf = getattr(device, "Qf", 0.0) or 0.0
        Fpsi = np.zeros(N)
        fl = eps_e * (psi[b] - psi[a]) / h
        Fpsi[a] += fl
        Fpsi[b] -= fl
        Fpsi += q * vsi * (p - n + device.net)
        if qf:
            iface = np.where(carrier & (mesh.vol_by_material("SiO2") > 0))[0]
            Fpsi[iface] += q * qf
        Jn_q, Jp_q = self.jn_dc / q, self.jp_dc / q
        Fn = np.zeros(N)
        Fn[a] += Jn_q
        Fn[b] -= Jn_q
        Fn -= vsi * R
        Fp = np.zeros(N)
        Fp[a] -= Jp_q
        Fp[b] += Jp_q
        Fp -= vsi * R
        self.F = np.concatenate([Fpsi, np.where(carrier, Fn, 0.0), np.where(carrier, Fp, 0.0)])  # original rows

        # ---------------- Poisson rows ----------------
        rows, cols, vals = [], [], []

        def add(r, c, v):
            rows.append(np.asarray(r).ravel())
            cols.append(np.asarray(c).ravel())
            vals.append(np.asarray(v, float).ravel())

        ce_ = eps_e / h
        add(iP[a], iP[a], -ce_)
        add(iP[a], iP[b], ce_)
        add(iP[b], iP[b], -ce_)
        add(iP[b], iP[a], ce_)
        qv = q * vsi
        add(iP, iP, -qv * (n + p) / Vt)
        add(iP, iN, qv * n)
        add(iP, iQ, qv * p)
        Jpois = sps.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(nU, nU))

        # ---------------- carrier rows ----------------
        self._local_rows = {"n": [], "p": []}
        Jn_rows, Mn_rows = self._carrier_rows("n", +1.0, "n" in self.cumulative)
        Jp_rows, Mp_rows = self._carrier_rows("p", -1.0, "p" in self.cumulative)
        self.J = (Jpois + Jn_rows + Jp_rows).tocsr()
        self.M = (Mn_rows + Mp_rows).tocsr()
        if self.n_trap:
            Jt, Mt = self._trap_blocks()
            self.J = (self.J + Jt).tocsr()
            self.M = (self.M + Mt).tocsr()

    # ------------------------------------------------------------------------------------------
    def _segments(self):
        """Contiguous runs of free carrier nodes [s, e]."""
        free = self.carrier & ~self.dir_car
        segs, s = [], None
        for i, f in enumerate(free):
            if f and s is None:
                s = i
            if (not f) and s is not None:
                segs.append((s, i - 1))
                s = None
        if s is not None:
            segs.append((s, len(free) - 1))
        return segs

    def _closed_entry(self, s):
        """True if the segment starting at node s has no carrier flux entering at its left end (mesh end or an
        insulator next to it). Only such segments get running balances: there the entry flux is exactly zero, which
        is what removes the large-flux round-off (cv-report s2.4). Segments entered from an ohmic contact keep the
        plain rows: their capacitance is far above the floor and the running sum would carry the majority-carrier
        charging terms (measured: C(0 Hz) off by 1.2e-4 on the 0.1 um diode with running sums, 1e-13 without)."""
        return s == 0 or not self.carrier[s - 1]

    def _carrier_rows(self, kind, sgn, cumulative):
        """Rows of one carrier's continuity equation over unknowns: sgn (F_{i+1/2} - F_{i-1/2}) - L_i, with L_i the
        local term (J part and M part separately). Cumulative: row i = sgn (F_{i+1/2} - F_{s-1/2}) - sum_{k=s..i} L_k,
        built analytically (each local term placed once per row; no floating-point sums of large entries)."""
        N, nU = self.N, self.nU
        off = N if kind == "n" else 2 * N
        lJ, lM = self.loc_J[kind], self.loc_M[kind]
        fcols, fvals = self.flux[kind]
        rJ, cJ, vJ = [], [], []
        rM, cM, vM = [], [], []

        def put_edges(rows_, edges_, w):
            ok = (edges_ >= 0) & (edges_ < N - 1)
            rows_, edges_ = rows_[ok], edges_[ok]
            rJ.append(np.repeat(off + rows_, 4))
            cJ.append(fcols[edges_].ravel())
            vJ.append((w * fvals[edges_]).ravel())

        for (s, e) in self._segments():
            nodes = np.arange(s, e + 1)
            put_edges(nodes, nodes, sgn)
            cum = cumulative and self._closed_entry(s)
            if cum and self.balance == "prefix":
                # aux unknowns S_i = sum_{k=s..i} L_k: carrier row i = sgn (F_{i+1/2} - F_{s-1/2}) - S_i,
                # aux row: S_i - S_{i-1} - L_i = 0. Same equations as 'dense', kept sparse.
                put_edges(nodes, np.full(nodes.size, s - 1), -sgn)
                aux = self._aux_next + np.arange(nodes.size)
                self._aux_next += nodes.size
                rJ.append(off + nodes)
                cJ.append(aux)
                vJ.append(-np.ones(nodes.size))
                rJ.append(aux)
                cJ.append(aux)
                vJ.append(np.ones(nodes.size))
                rJ.append(aux[1:])
                cJ.append(aux[:-1])
                vJ.append(-np.ones(nodes.size - 1))
                ri, kn = aux, nodes
                self._local_rows[kind].append((ri, kn))
            elif cum:
                put_edges(nodes, np.full(nodes.size, s - 1), -sgn)
                ii, kk = np.tril_indices(len(nodes))
                ri, kn = off + nodes[ii], nodes[kk]
                self._local_rows[kind].append((ri, kn))
            else:
                put_edges(nodes, nodes - 1, -sgn)
                ri, kn = off + nodes, nodes
                self._local_rows[kind].append((ri, kn))
            for col_off, cj, cm in ((0, lJ[0], lM[0]), (N, lJ[1], lM[1]), (2 * N, lJ[2], lM[2])):
                rJ.append(ri)
                cJ.append(col_off + kn)
                vJ.append(-cj[kn])
                if np.any(cm[kn] != 0):
                    rM.append(ri)
                    cM.append(col_off + kn)
                    vM.append(-cm[kn])
        def cat(L):
            return np.concatenate(L) if L else np.zeros(0)

        Jr = sps.csr_matrix((cat(vJ), (cat(rJ).astype(int), cat(cJ).astype(int))), shape=(nU, nU))
        Mr = sps.csr_matrix((cat(vM), (cat(rM).astype(int), cat(cM).astype(int))), shape=(nU, nU))
        return Jr, Mr

    def local_rows(self, kind, node):
        """Row indices that carry node ``node``'s local terms in carrier ``kind``'s equations (one row for plain rows,
        the prefix-sum row, or every running-balance row at or after the node in the dense form)."""
        out = [ri[kn == node] for ri, kn in self._local_rows[kind]]
        return np.concatenate(out) if out else np.zeros(0, int)

    def _trap_blocks(self):
        """Interface traps at one silicon node (SRH capture and emission, N&B ch. 5): unknowns d f_k appended last.
        Rate: j w d f = c_n (1 - f) d n - c_p f d p - [c_n (n + n1) + c_p (p + p1)] d f, c = sigma v_th,
        n1 = n_i e^{E/U_T}, p1 = n_i e^{-E/U_T} (E from E_i). Charge q N_k (1 - f) donor, -q N_k f acceptor, so
        Poisson gets -q N_k d f_k either way. Capture terms d U_n = N [c_n (1 - f) d n - c_n (n + n1) d f] and
        d U_p = N [c_p f d p + c_p (p + p1) d f] enter the electron and hole equations as local terms (minus sign)."""
        t = self.traps
        N, nU, Vt, q, ni = self.N, self.nU, self.Vt, self.consts.q, self.consts.ni
        k = int(t.node)
        if not (self.carrier[k] and not self.dir_car[k]):
            raise RefusalError("interface traps must sit on a free silicon node")
        E = np.atleast_1d(np.asarray(t.E, float))
        Nt = np.atleast_1d(np.asarray(t.N, float))
        cn, cp = t.sigma_n * t.v_th, t.sigma_p * t.v_th
        n, p = self.n[k], self.p[k]
        n1, p1 = ni * np.exp(E / Vt), ni * np.exp(-E / Vt)
        A = cn * (n + n1) + cp * (p + p1)
        f = (cn * n + cp * p1) / A                     # steady-state occupancy (= n/(n + n1) at equilibrium)
        g = (cn * n1 + cp * p) / A                     # 1 - f, computed without cancellation
        self.trap_f, self.trap_tau = f, 1.0 / A
        it = 3 * N + self.n_aux + np.arange(E.size)
        self.iT = it
        rows, cols, vals = [], [], []

        def add(r, c, v):
            rows.append(np.atleast_1d(r))
            cols.append(np.atleast_1d(c))
            vals.append(np.atleast_1d(np.asarray(v, float)))

        # trap rate rows
        add(it, it, A)
        add(it, np.full(E.size, self.iP[k]), -(cn * g * n + cp * f * p) / Vt)
        add(it, np.full(E.size, self.iN[k]), cn * g * n)
        add(it, np.full(E.size, self.iQ[k]), cp * f * p)
        # Poisson
        add(np.full(E.size, self.iP[k]), it, -q * Nt)
        # carrier equations: - d U at the rows holding node k's local terms. Per level, the carrier that exchanges
        # faster with the trap (larger c (n + n1) or c (p + p1)) has d U = (small d U of the other) +- j w N d f (the
        # rate equation itself); its direct form is a difference of two huge, nearly equal terms (the trap follows it
        # within ps) and loses ~1e-5 of the inversion capacitance in round-off.
        Un = {"psi": Nt * cn * g * n / Vt, "fn": -Nt * cn * g * n, "fp": np.zeros(E.size), "df": -Nt * cn * (n + n1)}
        Up = {"psi": -Nt * cp * f * p / Vt, "fn": np.zeros(E.size), "fp": Nt * cp * f * p, "df": Nt * cp * (p + p1)}
        e_fast = cn * (n + n1) >= cp * (p + p1)
        colmap = {"psi": self.iP[k], "fn": self.iN[k], "fp": self.iQ[k]}
        mrows, mcols, mvals = [], [], []
        for kind in ("n", "p"):
            direct = Un if kind == "n" else Up
            other = Up if kind == "n" else Un
            sgn_m = 1.0 if kind == "n" else -1.0      # d U_n = d U_p + j w N d f ; d U_p = d U_n - j w N d f
            use_other = e_fast if kind == "n" else ~e_fast
            coef = {key: np.where(use_other, other[key], direct[key]) for key in direct}
            mcoef = np.where(use_other, sgn_m * Nt, 0.0)
            for r in self.local_rows(kind, k):
                for key in ("psi", "fn", "fp"):
                    add(r, colmap[key], -np.sum(coef[key]))
                add(np.full(E.size, r), it, -coef["df"])
                mrows.append(np.full(E.size, r))
                mcols.append(it)
                mvals.append(-mcoef)
        J = sps.csr_matrix((np.concatenate(vals), (np.concatenate(rows).astype(int), np.concatenate(cols).astype(int))),
                           shape=(nU, nU))
        M = sps.csr_matrix((np.concatenate([np.ones(E.size)] + mvals),
                            (np.concatenate([it] + mrows).astype(int), np.concatenate([it] + mcols).astype(int))),
                           shape=(nU, nU))
        return J, M

    # ------------------------------------------------------------------------------------------
    def dirichlet_rows(self):
        """Indices of Dirichlet rows: contact potentials, fixed carrier unknowns."""
        return np.concatenate([self.iP[self.dir_psi], self.iN[self.dir_car], self.iQ[self.dir_car]])

    def excitation(self, contact_name):
        """Dirichlet values for 1 V small-signal at one contact (others grounded)."""
        b = np.zeros(self.nU, complex)
        c = next(c for c in self.contacts if c.name == contact_name)
        b[self.iP[c.node]] = 1.0
        if c.kind == "ohmic":
            b[self.iN[c.node]] = 1.0 / self.Vt
            b[self.iQ[c.node]] = 1.0 / self.Vt
        return b

    def system(self, omega):
        """Complex matrix J + j w M with Dirichlet rows set to identity, row-equilibrated. Returns (A, s)."""
        A = (self.J + 1j * omega * self.M) if omega else self.J.astype(complex)
        keep = np.ones(self.nU)
        dr = self.dirichlet_rows()
        keep[dr] = 0.0
        ident = np.zeros(self.nU)
        ident[dr] = 1.0
        A = (sps.diags(keep) @ A + sps.diags(ident)).tocsr()
        A.eliminate_zeros()
        s = np.asarray(abs(A).max(axis=1).todense()).ravel()
        s[s == 0] = 1.0
        return sps.diags(1.0 / s) @ A, s

    def edge_currents(self, Y, omega):
        """Total small-signal current per edge (+x), A/cm^2 per V: Kc Y + j w Kd Y."""
        return self.Kc @ Y + 1j * omega * (self.Kd @ Y)

    def best_edge(self):
        """Edge with the smallest carrier conductance (mu_n n + mu_p p)/h (oxide edges have zero)."""
        cond = np.where(self.ce, (self.mu_n * (self.n[:-1] + self.n[1:]) + self.mu_p * (self.p[:-1] + self.p[1:]))
                        / 2.0 / self.h, 0.0)
        return int(np.argmin(cond))


def _default_transport(device, consts, models, mobility, lifetime):
    """Mobility per edge and SRH lifetimes for the linearisation. Explicit ``mobility``/``lifetime`` win; else the
    models set as the dc solver resolves it (dd.solve.resolve_models: None -> constant mobility in devsim_parity mode,
    the INTERFACE default ModelSet (Masetti, named dopants) in codata2022). Paths the AC linearisation does not carry
    (Auger, doping-dependent lifetime, field mobility, trap-assisted extras) are refused rather than dropped."""
    N = device.mesh.n_nodes
    ms = models
    if ms is None and (mobility is None or lifetime is None):
        from ..physics.models import ModelSet
        ms = ModelSet(mobility="constant") if consts.mode == "devsim_parity" else ModelSet()
    if mobility is not None:
        mu_n, mu_p = mobility
    elif consts.mu_n is not None and getattr(ms, "mobility", "constant") == "constant":
        mu_n, mu_p = consts.mu_n, consts.mu_p
    else:
        if getattr(ms, "field_mobility", None) is not None:
            raise RefusalError("field-dependent mobility is not linearised in the AC solve")
        from ..dd.solve import resolve_models
        _, mob, _ = resolve_models(ms, consts, device)
        # edge-averaged doping, as dd/assemble1d.py passes it (the ModelSet adapter now reads its arguments)
        Nd_e = 0.5 * (device.Nd[1:] + device.Nd[:-1])
        Na_e = 0.5 * (device.Na[1:] + device.Na[:-1])
        mu_n, mu_p = mob.edge(Nd_e, Na_e)
        mu_n, mu_p = np.asarray(mu_n, float), np.asarray(mu_p, float)
        if mu_n.size == N:
            mu_n, mu_p = 0.5 * (mu_n[:-1] + mu_n[1:]), 0.5 * (mu_p[:-1] + mu_p[1:])
    if lifetime is not None:
        tau_n, tau_p = lifetime
    else:
        rec = tuple(getattr(ms, "recombination", ("srh",)) or ())
        if getattr(ms, "auger", False) or getattr(ms, "has_auger", False) or any(r != "srh" for r in rec) \
                or getattr(ms, "lifetime", "constant") != "constant":
            raise RefusalError("the AC linearisation carries constant-lifetime SRH only; pass lifetime= or a ModelSet "
                               "without Auger / doping-dependent lifetime")
        tau_n = getattr(ms, "tau_n", None) or consts.tau_n or 1e-5
        tau_p = getattr(ms, "tau_p", None) or consts.tau_p or 1e-5
    return mu_n, mu_p, tau_n, tau_p


def _state_of(state):
    st = getattr(state, "state", state)
    return st


def linearize(device, state, consts, models=None, *, mobility=None, lifetime=None, phi_n=None, phi_p=None,
              cumulative=("n", "p"), balance="prefix", traps=None):
    """Build the small-signal model at a dc state.

    state: State1D or a Result carrying ``.state``. phi_n, phi_p (V): quasi-Fermi levels; give them exactly when
    known (e.g. 0 for an equilibrium MOS state) so the zero-current cancellation is exact; else they are computed
    from n, p. mobility: (mu_n, mu_p) per edge or scalar; lifetime: (tau_n, tau_p)."""
    st = _state_of(state)
    Vt, ni = consts.Vt, consts.ni
    carrier = device.mesh.vol_by_material("Si") > 0
    if phi_n is None:
        with np.errstate(divide="ignore", invalid="ignore"):
            phi_n = np.where(carrier, st.psi - Vt * np.log(np.asarray(st.n) / ni), 0.0)
            phi_p = np.where(carrier, st.psi + Vt * np.log(np.asarray(st.p) / ni), 0.0)
    mu_n, mu_p, tau_n, tau_p = _default_transport(device, consts, models, mobility, lifetime)
    return SmallSignalModel(device, st.psi, phi_n, phi_p, consts, mu_n, mu_p, tau_n, tau_p, cumulative=cumulative,
                            balance=balance, traps=traps)


def _check_freqs(freqs):
    f = np.atleast_1d(np.asarray(freqs, float))
    if np.any(~np.isfinite(f)) or np.any(f < 0):
        raise RefusalError("frequencies must be finite and >= 0 Hz")
    return f


def _local_row(model, kind, part, nodes):
    """Sparse 1 x nU row: sum over ``nodes`` of the local term (part 'J': V dR, part 'M': V d(density))."""
    N = model.N
    loc = (model.loc_J if part == "J" else model.loc_M)[kind]
    cols = np.concatenate([model.iP[nodes], N + nodes, 2 * N + nodes])
    vals = np.concatenate([loc[0][nodes], loc[1][nodes], loc[2][nodes]])
    return sps.csr_matrix((vals, (np.zeros(cols.size, int), cols)), shape=(1, model.nU))


def current_rows(model: SmallSignalModel, extractor="auto"):
    """Per contact, (A_c, B_c) sparse rows with I_c = A_c Y + j w B_c Y = current from contact c into the device.

    extractor 'minority' (two ohmic end contacts, default there): each carrier is read where it is the minority
    (smaller edge conductance) and moved to the other end with its own continuity sum (local recombination and
    charging terms only), so no majority contact-edge flux enters (guides/D8.md s3; INTERFACE terminal-current rule).
    extractor 'edge': the total current at the edge with the smallest carrier conductance (oxide edge for a gate)."""
    N, q = model.N, model.consts.q
    cts = model.contacts
    ends = sorted(c.node for c in cts)
    two_ohmic = (len(cts) == 2 and all(c.kind == "ohmic" for c in cts) and ends == [0, N - 1])
    if extractor == "auto":
        extractor = "minority" if two_ohmic else "edge"
    rows = {}
    if extractor == "edge":
        k = model.best_edge()
        for c in cts:
            sg = 1.0 if c.node <= k else -1.0
            rows[c.name] = (sg * model.Kc[k], sg * model.Kd[k])
        return rows, extractor
    if not two_ohmic:
        raise RefusalError("minority extractor needs a 1D device with ohmic contacts at both ends")
    free = np.where(model.carrier & ~model.dir_car)[0]
    LnJ, LnM = _local_row(model, "n", "J", free), _local_row(model, "n", "M", free)
    LpJ, LpM = _local_row(model, "p", "J", free), _local_row(model, "p", "M", free)
    e0, e1 = 0, N - 2
    zero = sps.csr_matrix((1, model.nU))
    for c in cts:
        left = c.node == 0
        here, there = (e0, e1) if left else (e1, e0)
        A = zero.copy()              # conduction part / q
        Bc = zero.copy()             # charging part of the transported carrier / q
        # electrons: Jn(e0) = Jn(e1) - sum L_n ;  holes: Jp(e0) = Jp(e1) + sum L_p   (units of q)
        for kind, F, g, sgn_e0 in (("n", model.Fn, model.gn, -1.0), ("p", model.Fp, model.gp, +1.0)):
            LJ, LM = (LnJ, LnM) if kind == "n" else (LpJ, LpM)
            if g[here] <= g[there]:
                A = A + F[here]
            else:
                s_ = sgn_e0 if left else -sgn_e0
                A = A + F[there] + s_ * LJ
                Bc = Bc + s_ * LM
        sg = 1.0 if left else -1.0
        rows[c.name] = (sg * (q * A).tocsr(), sg * (model.Kd[here] + q * Bc).tocsr())
    return rows, extractor


def admittance(model: SmallSignalModel, freqs, drive=None, extractor="auto"):
    """Admittance matrix of all contacts over ``freqs`` (Hz). drive: contact names to excite (default all).

    extraction_error: spread of the total current over all edges for the same solution (the floor of a single-edge
    read); with the minority extractor the KCL residual |sum_c I_c| is reported instead when larger."""
    f = _check_freqs(freqs)
    names = [c.name for c in model.contacts]
    drive = names if drive is None else list(drive)
    crow, used = current_rows(model, extractor)
    res = ACResult(f=f, contacts=names)
    for d in drive:
        for c in names:
            res.Y[(c, d)] = np.zeros(f.size, complex)
            res.C[(c, d)] = np.zeros(f.size)
            res.G[(c, d)] = np.zeros(f.size)
            res.extraction_error[(c, d)] = np.zeros(f.size)
    for m_, fr in enumerate(f):
        w = 2.0 * np.pi * fr
        A, s = model.system(w)
        lu = spla.splu(A.tocsc())
        for d in drive:
            Y = lu.solve(model.excitation(d) / s)
            Je = model.edge_currents(Y, w)
            cur = {c: complex((crow[c][0] @ Y)[0] + 1j * w * (crow[c][1] @ Y)[0]) for c in names}
            err = max(float(np.max(np.abs(Je - Je[model.best_edge()]))), abs(sum(cur.values())))
            if fr == 0.0:   # first-order term in w: J X1 = -M X0 (Dirichlet rows homogeneous)
                rhs = -(model.M @ Y)
                rhs[model.dirichlet_rows()] = 0.0
                X1 = lu.solve(rhs / s)
                dI = {c: complex((crow[c][0] @ X1)[0] + (crow[c][1] @ Y)[0]) for c in names}
            for c in names:
                res.Y[(c, d)][m_] = cur[c]
                res.G[(c, d)][m_] = cur[c].real
                res.C[(c, d)][m_] = cur[c].imag / w if fr > 0 else dI[c].real
                res.extraction_error[(c, d)][m_] = err
    res.provenance = dict(model.consts.provenance(), method="small-signal, quasi-Fermi unknowns, running balances "
                          f"{model.cumulative} ({model.balance}) on closed segments", extractor=used)
    return res


def ac_solve(bias_result, device, consts, models=None, freqs=(1.0,), **kw):
    """INTERFACE entry point: admittance at a dc bias result. Returns ACResult (Y, C, G per contact pair)."""
    model = linearize(device, bias_result, consts, models, **kw)
    return admittance(model, freqs)


def gate_charge_response(model: SmallSignalModel, freqs, gate=None):
    """Small-signal gate charge dQ_G per volt on the gate (complex, C/cm^2/V) over freqs. C = Re, G = -w Im.
    Read on the first oxide edge next to the gate: dQ_G = eps_ox (dpsi_g - dpsi_{g+-1})/h."""
    f = _check_freqs(freqs)
    gc = next(c for c in model.contacts if c.kind == "gate") if gate is None else model.device.contact(gate)
    g = gc.node
    e = g if g < model.N - 1 and not model.si_edge[g] else g - 1
    out = np.zeros(f.size, complex)
    for m_, fr in enumerate(f):
        w = 2.0 * np.pi * fr
        A, s = model.system(w)
        Y = spla.spsolve(A.tocsc(), model.excitation(gc.name) / s)
        dpsi = Y[model.iP]
        out[m_] = model.eps_e[e] * (dpsi[e] - dpsi[e + 1]) / model.h[e] * (1.0 if e == g else -1.0)
    return out


def hf_capacitance(model: SmallSignalModel, mode="brews", gate=None):
    """Quasi-static Poisson linearisations at the dc state (cv-report s2.3), gate C per area (F/cm^2).

    mode 'lf': both carriers follow at fixed quasi-Fermi levels (quasi-static LF);
         'brews' (default HF): majority follows; minority follows the potential with ONE common quasi-Fermi shift s
                 fixed by an extra row sum_i V_i d n_min,i = 0 (total inversion charge unchanged), body node excluded;
         'frozen': d n_min = 0 everywhere.
    Minority = electrons where the body is p-type (net < 0 at the ohmic contact), holes otherwise."""
    if mode not in ("lf", "brews", "frozen"):
        raise RefusalError(f"unknown HF mode {mode!r}")
    dev, N, q, Vt = model.device, model.N, model.consts.q, model.Vt
    gc = next(c for c in model.contacts if c.kind == "gate") if gate is None else dev.contact(gate)
    body = next(c for c in model.contacts if c.kind == "ohmic")
    ptype = dev.net[body.node] < 0
    mino, maj = (model.n, model.p) if ptype else (model.p, model.n)
    h, eps_e, vol = model.h, model.eps_e, model.vsi
    c = eps_e / h
    main = np.zeros(N)
    main[:-1] -= c
    main[1:] -= c
    main -= vol * q * maj / Vt
    if mode in ("lf", "brews"):
        main -= vol * q * mino / Vt
    extra = mode == "brews"
    Mn = N + 1 if extra else N
    A = sps.lil_matrix((Mn, Mn))
    A.setdiag(np.concatenate([main, [0.0]]) if extra else main)
    for e in range(N - 1):
        A[e, e + 1] = c[e]
        A[e + 1, e] = c[e]
    free = model.carrier & ~model.dir_car
    if extra:
        idx = np.where(free)[0]
        for i in idx:
            A[i, N] = vol[i] * q * mino[i] / Vt
            A[N, i] = vol[i] * mino[i] / Vt
        A[N, N] = -np.sum(vol[idx] * mino[idx]) / Vt
    b = np.zeros(Mn)
    for cc in model.contacts:
        A.rows[cc.node] = [cc.node]
        A.data[cc.node] = [1.0]
    b[gc.node] = 1.0
    A = A.tocsr()
    s = np.asarray(abs(A).max(axis=1).todense()).ravel()
    d = spla.spsolve((sps.diags(1.0 / s) @ A).tocsc(), b / s)
    g = gc.node
    e = g if g < N - 1 and not model.si_edge[g] else g - 1
    return eps_e[e] * (d[e] - d[e + 1]) / h[e] * (1.0 if e == g else -1.0)


def junction_capacitance(device, consts, V, models=None, contact=None, f=1.0, **kw):
    """Small-signal capacitance (F/cm^2) of a two-contact 1D device at dc bias V on ``contact`` (default: the first
    contact), read at frequency f (Hz; 0 = exact quasi-static limit). Dc state from :func:`.steady.dc_state` (same
    residual as the linearisation). Returns (C, G) as floats."""
    from .steady import dc_state
    name = contact or device.contacts[0].name
    vals = np.atleast_1d(np.asarray(V, float))
    out_c, out_g, start = [], [], None
    for v in vals:
        start = dc_state(device, {name: float(v)}, consts, models, start=start, **kw)
        st, pn, pp, _ = start
        r = admittance(linearize(device, st, consts, models, phi_n=pn, phi_p=pp, **kw), [f], drive=[name])
        out_c.append(r.C[(name, name)][0])
        out_g.append(r.G[(name, name)][0])
    if np.ndim(V) == 0:
        return float(out_c[0]), float(out_g[0])
    return np.array(out_c), np.array(out_g)
