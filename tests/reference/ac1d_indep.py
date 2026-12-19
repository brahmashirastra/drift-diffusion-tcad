"""Independent 1D small-signal AC reference for cross-checking the package's ac_solve (tests only, not the package).

Written by d4-parity separately from d8-cv's ac/small_signal.py: it linearises through the D3 assembly's own analytic
Jacobian (DDSystem1D with contacts kept), where the package builds its own linearisation, so agreement checks both.
From here on the text is the derivation (D8, v1.1; tcad-plan vol1 ch04 sec. dd-ac; research/1219/guides/D8.md).

Laux 1985 (IEEE TED 32, eq. 9-11, read in the D8 guide): linearise the steady drift-diffusion system about a DC
solution and solve, per frequency, the complex system

    (J_dc + j w M) z~ = -(dF/dV_d) V~_d

on the free (non-contact) unknowns z = (u, n, p) of dd.assemble1d.DDSystem1D (u = psi/U_T, rows divided by q).
With the time terms, the electron row is Fn_{i+1/2} - Fn_{i-1/2} - R_i V_i - V_i dn_i/dt and the hole row
Fp_{i+1/2} - Fp_{i-1/2} + R_i V_i + V_i dp_i/dt (q dn/dt = dJn/dx - qR, q dp/dt = -dJp/dx - qR), so M is
-V_i on (n row, n column) and +V_i on (p row, p column), 0 on Poisson rows. Contacts: n~ = p~ = 0, psi~ = V~ on the
driven contact and 0 on the others (Laux, same page). One sparse complex LU per frequency.

Terminal current (guide sec. 3, D3's minority form extended to AC). Summing the linearised electron and hole rows over
the free nodes gives, for the total (conduction + displacement) current in +x, exactly:

  p-type first contact:  I~/q = Fn~(first edge) + Fp~(last edge) + sum_i (R~_i + j w p~_i) V_i + j w D~_0
  n-type first contact:  I~/q = Fp~(first edge) + Fn~(last edge) - sum_i (R~_i + j w n~_i) V_i + j w D~_0
  D~_0 = (eps U_T / q h_0)(u~_0 - u~_1): displacement flux on the first edge, R~ = R_n n~ + R_p p~.

No term in these forms is a difference of majority-carrier fluxes, so the low-frequency conductance is not buried
under the contact-edge rounding floor that made DEVSIM's 20 um diode "non-passive" (C-16; guide P1). The total
current on every edge, J~_k = q(Fn~_k + Fp~_k) + j w q D~_k, is computed as well: in exact arithmetic it is the same
on every edge, and its spread is reported as the extraction error estimate.

Admittance: Y[c, d] = current from contact c INTO the device per volt on contact d (S/cm^2 in 1D); G = Re Y,
C = Im Y / w (F/cm^2). In 1D the column sums are zero by construction (the two contact currents are +-I~); the row
sums (both contacts driven together) are a real test: a uniform potential shift changes no residual.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from drift_diffusion_tcad.errors import RefusalError


@dataclass
class ACResult:
    """Admittance per frequency. f in Hz; Y, C, G keyed by (contact c, driven contact d) with arrays over f.
    extraction_error[(c, d)]: max over edges of |J~_k - I~| (A/cm^2 per V), the rounding estimate of I~."""
    f: np.ndarray
    Y: dict
    C: dict
    G: dict
    extraction_error: dict = field(default_factory=dict)
    provenance: dict = field(default_factory=dict)

    def row_sum(self, c):
        """sum_d Y[c, d] per frequency (zero for an exact solve)."""
        return sum(v for (ci, _), v in self.Y.items() if ci == c)

    def col_sum(self, d):
        return sum(v for (_, di), v in self.Y.items() if di == d)


def _full_jacobian(system, u, n, p):
    """Jacobian over all 3N node unknowns (contacts kept), from the D3 assembly itself."""
    full = copy.copy(system)
    N = system.N
    full.fixed = np.zeros(N, bool)
    full.free = np.arange(N)
    full.index = np.arange(N)
    full.M = 3 * N
    _, J = full.residual(u, n, p, jac=True)
    return J.tocsr()


def _flux_linearisation(system, u, n, p):
    """Per-edge coefficients of the linearised SG fluxes: dF = a (du_J - du_I) + bJ dc_J + bI dc_I."""
    ef = system.fluxes(u, n, p)
    dFn_du = ef.cn * (ef.dB * n[1:] - ef.dBm * n[:-1])
    dFp_du = ef.cp * (ef.dB * p[:-1] - ef.dBm * p[1:])
    if system.field_on:
        mun, dmun, mup, dmup = system.field_mobility(u)
        dFn_du = dFn_du + ef.Fn / mun * dmun * (-system.Vt / system.h)
        dFp_du = dFp_du + ef.Fp / mup * dmup * (-system.Vt / system.h)
    return {"n": (dFn_du, ef.cn * ef.Bp, -ef.cn * ef.Bm), "p": (dFp_du, -ef.cp * ef.Bm, ef.cp * ef.Bp)}


def _edge_flux(lin, carrier, ut, ct):
    a, bJ, bI = lin[carrier]
    return a * (ut[1:] - ut[:-1]) + bJ * ct[1:] + bI * ct[:-1]


def _solve_scaled(A, Mm, w, rhs, colscale):
    """Solve (A + j w M) z = rhs with D3's column scaling (1, n, p) and row equilibration, and split the solution
    into its quasi-static parts when w is small: an unscaled complex LU mixes the rounding error of the large real
    (conductive) part into the small imaginary (capacitive) part, which ruined C at forward bias (C 45x off at 0.4 V,
    1 Hz, on the DEVSIM ssac diode). Expansion z = z0 + j w z1 + O(w^2) with A z0 = rhs, A z1 = -M z0 is used while
    w ||A^-1 M|| < 1e-6 (both parts then exact to rounding of each solve); a scaled complex LU otherwise."""
    S = sp.diags(colscale)
    As = (A @ S).tocsr()
    r = np.asarray(abs(As).max(axis=1).toarray()).ravel()
    r[r == 0] = 1.0
    Dr = sp.diags(1.0 / r)
    As = (Dr @ As).tocsc()
    Ms = (Dr @ Mm @ S).tocsc()
    b = rhs / r
    lu = spla.splu(As)
    y0 = lu.solve(b)
    y1 = lu.solve(-(Ms @ y0))
    if w * np.max(np.abs(y1)) <= 1e-6 * max(np.max(np.abs(y0)), 1e-300):
        y2 = lu.solve(-(Ms @ y1))  # next term: real, O(w^2); kept for accuracy at the upper end of the window
        y = (y0 - w * w * y2) + 1j * w * y1
    else:
        y = spla.splu((As + 1j * w * Ms).tocsc()).solve(b.astype(complex))
    return colscale * y


def ac_solve(bias_result, device, consts, models=None, freqs=(1.0,)) -> ACResult:
    """Small-signal admittance of a two-contact 1D device about the DC solution ``bias_result``.

    bias_result: dd.solve_bias_1d result for ``device`` with the same ``consts`` and ``models``.
    freqs: frequencies in Hz (> 0). Returns ACResult with Y, C, G for every (contact, driven contact) pair.
    """
    from drift_diffusion_tcad.dd.solve import build_system

    freqs = np.atleast_1d(np.asarray(freqs, dtype=float))
    if freqs.size == 0 or not np.all(np.isfinite(freqs)) or np.any(freqs <= 0):
        raise RefusalError("AC frequencies must be finite and > 0 Hz")
    if bias_result.provenance.get("constants_mode", consts.mode) != consts.mode:
        raise RefusalError("DC result and AC run use different constants modes")
    system, prov = build_system(device, consts, models)
    first, last = system.contact_nodes()
    if first != 0 or last != system.N - 1 or len(device.contacts) != 2:
        raise RefusalError("1D AC needs exactly two contacts, on the first and last node")
    st = bias_result.state
    Vt, q = system.Vt, consts.q
    u, n, p = st.psi / Vt, np.asarray(st.n, float), np.asarray(st.p, float)
    if u.shape != (system.N,):
        raise RefusalError("DC state does not match the device mesh")

    Jf = _full_jacobian(system, u, n, p)
    N, fr = system.N, system.free
    rows = np.concatenate([3 * fr + k for k in range(3)])
    order = np.argsort(rows, kind="stable")
    rows = rows[order]                       # interleaved [u, n, p] per free node, the D3 ordering
    A = Jf[rows][:, rows].tocsc()
    vol = system.vol[fr]
    mdiag = np.zeros(rows.size)
    mdiag[1::3] = -vol
    mdiag[2::3] = vol
    Mm = sp.diags(mdiag).tocsc()
    colscale = np.ones(rows.size)               # D3's column scaling: (1, n, p) per free node
    colscale[1::3] = n[fr]
    colscale[2::3] = p[fr]
    _, Rn, Rp = system.rec.rate(n, p, system.ni)
    lin = _flux_linearisation(system, u, n, p)
    g0 = system.g[0]
    gk = system.g
    p_first = system.C[0] <= 0  # p-type (or intrinsic) first contact -> form A

    contacts = sorted(device.contacts, key=lambda c: c.node)
    Y, C, G, err = {}, {}, {}, {}
    for d in contacts:
        ub = np.zeros(N)
        ub[d.node] = 1.0 / Vt                  # 1 V on contact d
        rhs = -(Jf[rows][:, 3 * d.node].toarray().ravel()) / Vt
        I_f = np.empty(freqs.size, complex)
        e_f = np.empty(freqs.size)
        for k, f in enumerate(freqs):
            w = 2.0 * np.pi * f
            z = _solve_scaled(A, Mm, w, rhs, colscale)
            ut, nt, pt = ub.astype(complex), np.zeros(N, complex), np.zeros(N, complex)
            ut[fr], nt[fr], pt[fr] = z[0::3], z[1::3], z[2::3]
            Fn = _edge_flux(lin, "n", ut, nt)
            Fp = _edge_flux(lin, "p", ut, pt)
            Rt = Rn * nt + Rp * pt
            D0 = g0 * (ut[0] - ut[1])
            if p_first:
                Iq = Fn[0] + Fp[-1] + np.sum(((Rt + 1j * w * pt) * system.vol)[fr]) + 1j * w * D0
            else:
                Iq = Fp[0] + Fn[-1] - np.sum(((Rt + 1j * w * nt) * system.vol)[fr]) + 1j * w * D0
            Jk = q * (Fn + Fp + 1j * w * gk * (ut[:-1] - ut[1:]))
            I_f[k] = q * Iq
            e_f[k] = float(np.max(np.abs(Jk - q * Iq)))
        for c in contacts:
            sign = 1.0 if c.node == first else -1.0
            Yc = sign * I_f
            Y[(c.name, d.name)] = Yc
            G[(c.name, d.name)] = Yc.real
            C[(c.name, d.name)] = Yc.imag / (2.0 * np.pi * freqs)
            err[(c.name, d.name)] = e_f
    prov = {**dict(bias_result.provenance), **prov, "ac": "Laux 1985 eq. 11, complex LU per frequency",
            "ac_current": "minority form with displacement (ac/small_signal.py docstring)"}
    return ACResult(freqs, Y, C, G, err, prov)


def junction_capacitance(device, consts, V, models=None, contact=None, f=1.0) -> float:
    """Small-signal C (F/cm^2) of the first contact at DC bias V on ``contact`` (default: the first contact)."""
    from drift_diffusion_tcad.dd.solve import solve_bias_1d

    contacts = sorted(device.contacts, key=lambda c: c.node)
    name = contact or contacts[0].name
    r = solve_bias_1d(device, {name: float(V)}, consts, models=models)
    ac = ac_solve(r, device, consts, models=models, freqs=[f])
    return float(ac.C[(contacts[0].name, contacts[0].name)][0])
