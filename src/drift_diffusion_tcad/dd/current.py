"""Terminal current from minority currents plus the recombination sum (D3 guide sec. 2 and P2-P4;
research/1219/solver-report.md finding 1).

On a converged solution the node balances give, for the current J (A/cm^2, positive in +x) through a 1D device with
contacts at the first and last node:
  J/q = Fn(first edge) + Fp(last edge) + sum_free R_i V_i      (form A)
      = Fp(first edge) + Fn(last edge) - sum_free R_i V_i      (form B)
Both are exact identities of the discrete equations. Form A uses the electron flux at the first contact and the hole
flux at the last; it carries no large cancellation when the first contact is p-type (electrons minority) and the last
n-type. Form B is used for the mirrored diode (n-type first). The face total Fn + Fp is a difference of terms of size
J0 and is noise below about 0.4 V in double precision (P4); it is kept only as a diagnostic.
"""
from __future__ import annotations

import numpy as np

from ..errors import RefusalError


def terminal_current_x(system, u, n, p) -> float:
    """Current density J (A/cm^2) flowing in +x through a two-contact 1D device.

    Ohmic contacts: minority-flux form A or B (sum over interior nodes only, an identity of the interior rows).
    A Schottky contact: its thermionic-emission boundary flux (exact, no cancellation), J(+x) = q [v_n (n - n0) -
    v_p (p - p0)] at a left contact and the negative of that at a right one.
    """
    first, last = system.contact_nodes()
    q = system.consts.q
    if first == last:   # one contact, the other end insulating: J = q (Fn[0] + sum R V), zero at steady state
        ef = system.fluxes(u, n, p)
        R, _, _ = system.rec.rate(n, p, system.ni)
        if first == 0:
            return float(q * (ef.Fn[0] + np.sum((R * system.vol)[1:])))
        return float(q * (ef.Fn[-1] - np.sum((R * system.vol)[:-1])))    # J(+x) through the last edge
    if first != 0 or last != system.N - 1:
        raise RefusalError("terminal current form needs contacts on the first and last node")
    for node, prm in getattr(system, "robin", {}).items():
        if prm.kind == "schottky":
            b = prm.vn * (n[node] - prm.n0) - prm.vp * (p[node] - prm.p0)
            return float(q * (b if node == 0 else -b))
    ef = system.fluxes(u, n, p)
    R, _, _ = system.rec.rate(n, p, system.ni)
    rsum = float(np.sum((R * system.vol)[1:-1]))
    C0, C1 = system.C[0], system.C[-1]
    if C0 > 0 and C1 < 0:   # n-type first contact: holes minority there, electrons minority at the last
        Jq = ef.Fp[0] + ef.Fn[-1] - rsum
    else:
        Jq = ef.Fn[0] + ef.Fp[-1] + rsum
    return float(q * Jq)


def contact_currents(system, u, n, p) -> dict:
    """{contact name: current from the contact INTO the device} (A/cm^2); the two values sum to zero."""
    J = terminal_current_x(system, u, n, p)
    out = {}
    if len(system.device.contacts) == 1:
        c = system.device.contacts[0]
        return {c.name: J if c.node == 0 else -J}
    for c in system.device.contacts:
        out[c.name] = J if c.node == 0 else -J
    return out


def edge_currents(system, u, n, p):
    """(Jn, Jp) per edge in A/cm^2, positive in +x (diagnostic; the terminal value comes from contact_currents)."""
    ef = system.fluxes(u, n, p)
    q = system.consts.q
    return q * ef.Fn, q * ef.Fp
