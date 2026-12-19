"""Ohmic contact values for the drift-diffusion solver (D3; D0 guide sec. 2; DEVSIM simple_physics.py l.211-213, 337-343).

At an ohmic contact node with net doping C and applied bias V (volts, on that contact):
  psi = U_T asinh(C / (2 n_i)) + V,  n, p = charge-neutral densities (stable form, majority first).
Densities do not depend on V (ideal ohmic contact, infinite surface recombination).
"""
from __future__ import annotations

import numpy as np

from ..constants import contact_densities, contact_potential
from ..errors import RefusalError


def contact_values(device, consts, bias: dict, ni=None):
    """Full-length arrays (u, n, p) holding the fixed values on contact nodes (other entries: placeholders).

    bias maps contact name -> applied voltage (V); contacts not named are at 0 V. Unknown names are refused.
    ni: per-node effective intrinsic density (band-gap narrowing on); the contact uses n_ie of its own node, the same
    statistics and n_ie as the bulk equations (ch04 contacts paragraph).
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
        C = device.net[c.node]
        cc = consts
        if ni is not None and np.ndim(ni) > 0:
            from dataclasses import replace
            cc = replace(consts, ni=float(np.asarray(ni)[c.node]))
        u[c.node] = contact_potential(C, cc) / consts.Vt + V / consts.Vt
        nc, pc = contact_densities(C, cc)
        n[c.node] = float(nc)
        p[c.node] = float(pc)
    return u, n, p
