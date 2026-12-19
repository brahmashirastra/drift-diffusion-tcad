"""Contact values and flux parameters for the drift-diffusion solver (D3; contacts-report.md sec. 2-3;
physics.contacts holds the pure building blocks, d5-mos).

Ideal ohmic contact (block A, Dirichlet on psi, n, p): psi = U_T asinh(C/(2 n_i)) + V, n, p charge-neutral (stable
form). Densities do not depend on V.

Flux contacts (block B, Robin) keep their node as unknowns; each carrier either leaves through the surface at the
rate v (c - c0) per unit area (added to the bulk continuity row) or is held at c0 by an identity row:
- ``kind="schottky"``: psi = V + U_T ln(n0/n_i), both carriers thermionic emission with v = v_R
  (physics.contacts.schottky_equilibrium: n0 = N_c e^{-phi_B/U_T}, v_R = A** T^2/(q N_c), A** 110 / 30 default;
  ``Contact.richardson`` overrides A** for electrons). Image-force lowering is off (DEVICE-START-HERE default).
- ``kind="ohmic"`` with ``surface_recomb = S`` (cm/s): psi and the majority carrier as an ideal ohmic contact, the
  minority carrier leaves at S (c - c0), c0 = the ohmic equilibrium density (contacts-report sec. 3.4, the
  srv_devsim.py set-up). S = 0 is an exact zero-flux (reflecting) contact for the minority carrier.
Sign bookkeeping (both sides alike, rows in J/q per area): electron row -= v_n (n - n0), hole row += v_p (p - p0).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..constants import contact_densities, contact_potential
from ..errors import RefusalError


@dataclass(frozen=True)
class FluxParams:
    """Per-node flux-contact data. vn / vp None means that carrier is held at n0 / p0 by an identity row."""
    kind: str
    psi_offset: float   # V; psi = V + psi_offset at the contact node
    n0: float
    p0: float
    vn: float | None
    vp: float | None


def flux_contact_params(contact, device, consts, Nc=None, Nv=None, dphi=0.0):
    """FluxParams for a flux-type contact, or None for an ideal (Dirichlet) ohmic contact.

    Nc, Nv override the Schottky effective densities of states (default physics.contacts NC_300, NV_300); dphi (V)
    is an image-force lowering of the electron barrier (Genius form: the hole barrier rises by the same amount)."""
    if contact.kind == "ohmic":
        S = contact.surface_recomb
        if S is None:
            return None
        if not (S >= 0) or not np.isfinite(S):
            raise RefusalError(f"contact {contact.name!r}: surface recombination velocity must be >= 0 cm/s")
        C = float(device.net[contact.node])
        n0, p0 = (float(v) for v in contact_densities(C, consts))
        psi = float(contact_potential(C, consts))
        if C >= 0:   # n-type contact: electrons majority (identity row), holes leave at S
            return FluxParams("ohmic_srv", psi, n0, p0, None, float(S))
        return FluxParams("ohmic_srv", psi, n0, p0, float(S), None)
    if contact.kind == "schottky":
        from ..physics.contacts import RICHARDSON_N, schottky_equilibrium
        A_n = RICHARDSON_N if contact.richardson is None else float(contact.richardson)
        kw = {k: v for k, v in (("Nc", Nc), ("Nv", Nv)) if v is not None}
        bc = schottky_equilibrium(contact.barrier, consts, A_n=A_n, dphi=dphi, **kw)
        return FluxParams("schottky", bc.psi_offset, bc.n0, bc.p0, bc.vR_n, bc.vR_p)
    raise RefusalError(f"contact {contact.name!r}: kind {contact.kind!r} not supported in drift-diffusion")


def image_force_dphi(contact, device, consts, V, Nc=None):
    """Image-force lowering (V) at bias V from the depletion-approximation surface field of an n-type Schottky
    contact (contacts run image_force.py 'genius' mode): E = sqrt(2 q N_D |psi_s|/eps_s), |psi_s| = phi_B -
    U_T ln(N_c/N_D) - V (0 past flat band), dphi = sqrt(q E/(4 pi eps_s)) (Sze-Ng eq. 33-36)."""
    import math

    from ..physics.contacts import NC_300, image_force_lowering
    ND = float(device.net[contact.node])
    if ND <= 0:
        raise RefusalError("image-force lowering is coded for n-type Schottky contacts only")
    es = consts.eps_si_abs
    psi_s = max(contact.barrier - consts.Vt * math.log((Nc or NC_300) / ND) - V, 0.0)
    E = math.sqrt(2.0 * consts.q * ND * psi_s / es)
    return float(image_force_lowering(E, es, consts.q))


def contact_values(device, consts, bias: dict, ni=None, system=None):
    """Full-length arrays (u, n, p) holding the boundary values on contact nodes (other entries: placeholders).

    bias maps contact name -> applied voltage (V); contacts not named are at 0 V. Unknown names are refused.
    For flux contacts the arrays hold the identity-row targets (psi, and c0 for carriers held at c0). With a
    ``system`` (DDSystem1D) its bias-dependent flux parameters are used and stored (image-force lowering).
    ni: per-node effective intrinsic density (band-gap narrowing on, d7-models); each contact then uses the n_ie of
    its own node, the same statistics and n_ie as the bulk equations (ch04 contacts paragraph).
    """
    names = {c.name for c in device.contacts}
    for k in bias:
        if k not in names:
            raise RefusalError(f"bias names unknown contact {k!r}; contacts are {sorted(names)}")
    N = device.mesh.n_nodes
    u = np.zeros(N)
    n = np.full(N, consts.ni)
    p = np.full(N, consts.ni)
    for c in device.contacts:
        V = float(bias.get(c.name, 0.0))
        if not np.isfinite(V):
            raise RefusalError(f"bias on {c.name!r} is not finite")
        cc = consts
        if ni is not None and np.ndim(ni) > 0:
            from dataclasses import replace
            cc = replace(consts, ni=float(np.asarray(ni)[c.node]))
        prm = flux_contact_params(c, device, cc) if system is None else system.flux_params_at(c, V)
        if prm is None:
            C = device.net[c.node]
            u[c.node] = contact_potential(C, cc) / consts.Vt + V / consts.Vt
            nc, pc = contact_densities(C, cc)
            n[c.node] = float(nc)
            p[c.node] = float(pc)
        else:
            u[c.node] = (prm.psi_offset + V) / consts.Vt
            n[c.node] = prm.n0
            p[c.node] = prm.p0
    return u, n, p
