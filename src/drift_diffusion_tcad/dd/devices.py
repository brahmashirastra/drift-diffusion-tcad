"""Reference 1D devices used by the D3 tests and benchmarks (research/1219/guides/D3.md sec. 6, tests/SPEC.md D3).

plan_diode: N_A (x < 0) / N_D (x > 0) abrupt junction on [-L/2, L/2], sinh-graded mesh
x = (L/2) sinh(k s)/sinh(k), s uniform on [-1, 1], k = asinh((L/2) / (h0 * n_half)) with the prototype's choice
k = asinh(2e-4/(2e-8*400)) for the 4 um diode. ``junction``:
  "face" -> even node count, junction between nodes, node doping by sign of x (the DEVSIM-parity table mesh, 800 nodes)
  "node" -> odd node count, a node at x = 0 carrying the control-volume average (half donor, half acceptor).
Contacts: "anode" on the first (p) node, "cathode" on the last (n) node; forward bias = positive V on "anode".
"""
from __future__ import annotations

import numpy as np

from ..errors import RefusalError
from ..mesh.grid1d import Mesh1D
from ..structure import Contact, Device1D


def constant_models(tau=1e-8, mu_n=400.0, mu_p=200.0, auger=False):
    """ModelSet for the D3 reference diodes: constant mobility (DEVSIM's 400/200 by default) and SRH with
    tau_n = tau_p = tau (s); tau None switches SRH off."""
    from ..physics.models import ModelSet
    if tau is None:
        return ModelSet(mobility="constant", mu_n=mu_n, mu_p=mu_p, recombination=(), auger=auger)
    return ModelSet(mobility="constant", mu_n=mu_n, mu_p=mu_p, recombination=("srh",), tau_n=tau, tau_p=tau,
                    auger=auger)


def sinh_nodes(length, n_nodes, k):
    s = np.linspace(-1.0, 1.0, int(n_nodes))
    x = np.sinh(k * s) / np.sinh(k) * (length / 2.0)
    x[0], x[-1] = -length / 2.0, length / 2.0
    return x


def plan_diode(n_nodes=800, NA=1e16, ND=1e17, length=4e-4, k=None, junction="face"):
    """The plan's D3 diode (defaults: 1e16/1e17, 4 um, 800 nodes, junction at a face midpoint)."""
    if NA < 0 or ND < 0 or length <= 0:
        raise RefusalError("doping must be >= 0 and length > 0")
    if k is None:
        k = np.arcsinh(2e-4 / (2e-8 * 400))
    x = sinh_nodes(length, n_nodes, k)
    if junction == "face":
        if n_nodes % 2:
            raise RefusalError("junction='face' needs an even node count")
        Nd = np.where(x < 0, 0.0, ND)
        Na = np.where(x < 0, NA, 0.0)
    elif junction == "node":
        if n_nodes % 2 == 0:
            raise RefusalError("junction='node' needs an odd node count")
        Nd = np.where(x < 0, 0.0, ND)
        Na = np.where(x < 0, NA, 0.0)
        j = n_nodes // 2
        x[j] = 0.0
        hl, hr = x[j] - x[j - 1], x[j + 1] - x[j]
        Nd[j] = ND * hr / (hl + hr)
        Na[j] = NA * hl / (hl + hr)
    else:
        raise RefusalError("junction must be 'face' or 'node'")
    return Device1D(Mesh1D(x), Nd, Na, [Contact("anode", 0), Contact("cathode", int(n_nodes) - 1)])
