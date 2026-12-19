"""Small-signal (AC) admittance of a 1D MOS capacitor in quasi-Fermi variables (milestone D8 cross-check of D5;
research/1219/cv-report.md sec. 2.4; Laux 1985 sinusoidal steady state).

Why this form: written in raw densities, round-off in the huge inversion-layer conductances invents minority carriers
and the AC capacitance in inversion comes out as noise (cv-report finding 1; DEVSIM has the same problem). In
quasi-Fermi increments with cumulative minority rows the solve matches the quasi-static LF curve at low frequency and
Brews' HF rule at high frequency.

DC state: equilibrium Poisson-Boltzmann (a capacitor carries no dc current), from D5's ``MOSCapacitor1D``.

Unknowns (gate excited with V_ac = 1 V): dpsi at every node (V), f_n = dphi_n/U_T and f_p = dphi_p/U_T at silicon
nodes. With n = n_i e^{(psi-phi_n)/U_T}, p = n_i e^{(phi_p-psi)/U_T} at equilibrium:
  dn = n (dpsi/U_T - f_n),  dp = p (f_p - dpsi/U_T),  dR_SRH = n_i^2/[tau_p (n + n_1) + tau_n (p + p_1)] (f_p - f_n)
  SG edge increments (no dpsi term at zero dc current):
  dFn = -(D_n/h) B(D) n_b (f_n,b - f_n,a),   dFp = -(D_p/h) B(D) p_a (f_p,b - f_p,a),   D = (psi_b - psi_a)/U_T
Rows:
  Poisson (all interior nodes): sum_e eps_e (dpsi_j - dpsi_i)/h_e + q V_i (dp_i - dn_i) = 0
  electrons, cumulative (row i = sum of node rows 0..i from the interface, so only edge i+1/2 survives):
      dFn_{i+1/2} - sum_{k<=i} V_k [dR_k + j w dn_k] = 0
  holes, cumulative: -dFp_{i+1/2} - sum_{k<=i} V_k [dR_k + j w dp_k] = 0
Contacts: gate dpsi = 1; body (ohmic) dpsi = 0, f_n = f_p = 0.
Admittance: dQ_G = eps_ox (dpsi_0 - dpsi_1)/h_0, Y = j w dQ_G, so C = Re dQ_G, G = -w Im dQ_G (per cm^2).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from ..errors import RefusalError
from ..kernels.bernoulli import bernoulli


@dataclass
class MOSACResult:
    """Gate admittance per cm^2 at one gate voltage: f (Hz), C (F/cm^2), G (S/cm^2), dQ (complex C/cm^2 per V)."""

    VG: float
    f: np.ndarray
    C: np.ndarray
    G: np.ndarray
    dQ: np.ndarray
    provenance: dict = field(default_factory=dict)


def _cumulative(rows_local):
    """Lower-triangular running sum operator applied to a sparse block (rows summed from the interface)."""
    return sp.csr_matrix(np.cumsum(rows_local.toarray(), axis=0)) if sp.issparse(rows_local) else np.cumsum(
        rows_local, axis=0)


def mos_ac(device, VG: float, freqs, mu_n: float | None = None, mu_p: float | None = None, tau_n: float = 1e-5,
           tau_p: float = 1e-5, n1: float | None = None, p1: float | None = None) -> MOSACResult:
    """AC gate admittance of a D5 ``MOSCapacitor1D`` (``device``) at gate voltage VG for the frequencies ``freqs``.

    mu_n, mu_p (cm^2/Vs): constant mobilities (default: the constants set's, else 400/200 as DEVSIM simple_physics);
    they set only the transition frequencies, not the LF or HF limits. tau_n, tau_p (s): SRH lifetimes; n1 = p1 = n_i
    (midgap trap) by default. Interface traps (Dit) have no AC model here and are refused."""
    st = device.stack
    if st.Dit is not None:
        raise RefusalError("interface-trap AC response is not modelled (D8 cross-check covers trap-free stacks)")
    freqs = np.atleast_1d(np.asarray(freqs, float))
    if np.any(~np.isfinite(freqs)) or np.any(freqs < 0):
        raise RefusalError("frequencies must be finite and >= 0 Hz")
    if not (tau_n > 0 and tau_p > 0):
        raise RefusalError("lifetimes must be positive")
    c = device.c
    mu_n = float(mu_n if mu_n is not None else (c.mu_n or 400.0))
    mu_p = float(mu_p if mu_p is not None else (c.mu_p or 200.0))
    if not (mu_n > 0 and mu_p > 0):
        raise RefusalError("mobilities must be positive")
    device.solve(VG)
    q, Vt, ni = c.q, c.Vt, c.ni
    n1 = ni if n1 is None else float(n1)
    p1 = ni if p1 is None else float(p1)
    psi = device.psi
    N = device.N
    k0 = device.iif                                     # first silicon node (interface)
    ns = N - k0
    h = device.h
    eps = device.eps
    V = device.Vsi[k0:]                                 # silicon control volumes
    ps = psi[k0:]
    n = ni * np.exp(ps / Vt)
    p = ni * np.exp(-ps / Vt)
    hs = h[k0:]
    D = np.diff(ps) / Vt
    B = bernoulli(D)
    gn = mu_n * Vt / hs * B * n[1:]                     # electron edge conductance (cm^-2 s^-1)
    gp = mu_p * Vt / hs * B * p[:-1]
    gR = ni * ni / (tau_p * (n + n1) + tau_n * (p + p1))

    # --- Poisson block (rows 0..N-1), columns: dpsi (0..N-1), f_n (N..N+ns-1), f_p (N+ns..N+2ns-1)
    iN = N + np.arange(ns)
    iP = N + ns + np.arange(ns)
    si = k0 + np.arange(ns)
    cpl = eps / h
    e = np.arange(N - 1)
    rows = [e, e, e + 1, e + 1, si, si, si]
    cols = [e, e + 1, e + 1, e, si, iN, iP]
    vals = [-cpl, cpl, -cpl, cpl, -q * V * (n + p) / Vt, q * V * n, q * V * p]
    Jpois = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                          shape=(N, N + 2 * ns))

    # --- local (node) terms of the carrier rows, before the running sum
    jj = np.arange(ns)
    # electrons: -V dR - j w V dn ; holes: -V dR - j w V dp
    R_loc = sp.csr_matrix((np.r_[-V * gR, V * gR], (np.r_[jj, jj], np.r_[iP, iN])), shape=(ns, N + 2 * ns))
    Mn_loc = sp.csr_matrix((np.r_[-V * n / Vt, V * n], (np.r_[jj, jj], np.r_[si, iN])), shape=(ns, N + 2 * ns))
    Mp_loc = sp.csr_matrix((np.r_[-V * p, V * p / Vt], (np.r_[jj, jj], np.r_[iP, si])), shape=(ns, N + 2 * ns))
    Rc = _cumulative(R_loc)
    Mnc = _cumulative(Mn_loc)
    Mpc = _cumulative(Mp_loc)
    # surviving edge flux of cumulative row i (edge i+1/2), i = 0..ns-2
    ie = np.arange(ns - 1)
    Fn_edge = sp.csr_matrix((np.r_[-gn, gn], (np.r_[ie, ie], np.r_[iN[ie + 1], iN[ie]])), shape=(ns, N + 2 * ns))
    Fp_edge = sp.csr_matrix((np.r_[gp, -gp], (np.r_[ie, ie], np.r_[iP[ie + 1], iP[ie]])), shape=(ns, N + 2 * ns))
    Jn = Fn_edge + Rc
    Jh = Fp_edge + Rc

    # Dirichlet rows: gate psi (row 0), body psi (row N-1), body f_n (last electron row), body f_p (last hole row)
    nU = N + 2 * ns
    bc_rows = np.array([0, N - 1, N + ns - 1, N + 2 * ns - 1])
    bc_cols = np.array([0, N - 1, iN[-1], iP[-1]])
    b = np.zeros(nU, complex)
    b[0] = 1.0
    dQ = np.empty(len(freqs), complex)
    for k, f in enumerate(freqs):
        w = 2 * np.pi * f
        A = sp.vstack([Jpois.astype(complex), (Jn + 1j * w * Mnc).astype(complex),
                       (Jh + 1j * w * Mpc).astype(complex)]).tolil()
        for r, cc in zip(bc_rows, bc_cols):
            A.rows[r] = [int(cc)]
            A.data[r] = [1.0 + 0j]
        A = A.tocsr()
        s = np.asarray(abs(A).max(axis=1).todense()).ravel()
        s[s == 0] = 1.0
        A = sp.diags(1.0 / s) @ A
        x = spla.spsolve(A.tocsc(), b / s)
        dQ[k] = eps[0] * (x[0] - x[1]) / h[0]
    w = 2 * np.pi * freqs
    prov = dict(c.provenance())
    prov.update(model="MOS small-signal, quasi-Fermi increments, cumulative carrier rows (cv-report sec. 2.4)",
                mu_n=mu_n, mu_p=mu_p, tau_n=tau_n, tau_p=tau_p, nodes=N)
    return MOSACResult(float(VG), freqs, dQ.real.copy(), -w * dQ.imag, dQ, prov)
