"""Devices for the D8 AC tests (helper, not a test module). Meshes are built here directly with numpy so the AC tests
do not depend on the D2 mesh constructors; each builder states its node rule."""
import json
from pathlib import Path

import numpy as np

from drift_diffusion_tcad.constants import contact_potential, get_constants
from drift_diffusion_tcad.mesh.grid1d import Mesh1D
from drift_diffusion_tcad.structure import Contact, Device1D

DATA = Path(__file__).resolve().parent / "data" / "devsim"


def graded(a, b, h_a, h_b, ratio=1.08):
    """Nodes from a to b with cell h_a at a, h_b at b, geometric growth <= ratio from both ends, uniform middle."""
    left, right = [a], [b]
    ha, hb = h_a, h_b
    while left[-1] + ha < right[-1] - hb:
        if ha <= hb:
            left.append(left[-1] + ha)
            ha *= ratio
        else:
            right.append(right[-1] - hb)
            hb *= ratio
    x = np.array(left + right[::-1])
    return x


def ssac_diode():
    """DEVSIM ssac_diode.py device on DEVSIM's own nodes (fixture), devsim_parity constants."""
    fx = json.load(open(DATA / "ac_ssac_diode.json"))
    x = np.array(fx["mesh"]["x_cm"])
    xj = fx["mesh"]["junction_cm"]
    N = x.size
    dev = Device1D(Mesh1D(x), np.where(x >= xj, 1e18, 0.0), np.where(x <= xj, 1e18, 0.0),
                   [Contact("top", 0, "ohmic"), Contact("bot", N - 1, "ohmic")])
    return dev, get_constants("devsim_parity"), fx


def long_diode(h_contact, consts=None, L=10e-4, h_j=1e-7, h_max=5e-6):
    """C-16 case (guides/D8.md T3): 10 um p 1e18 + 10 um n 1e18, abrupt; cell h_contact at both contacts, h_j at
    the junction (junction node shared, cell-averaged doping 0 there)."""
    c = consts or get_constants("devsim_parity")
    xl = graded(0.0, L, h_contact, h_j)
    xr = graded(L, 2 * L, h_j, h_contact)
    x = np.concatenate([xl, xr[1:]])
    N = x.size
    j = xl.size - 1
    Na = np.where(np.arange(N) < j, 1e18, 0.0)
    Nd = np.where(np.arange(N) > j, 1e18, 0.0)
    Na[j] = Nd[j] = 0.5e18
    return Device1D(Mesh1D(x), Nd, Na, [Contact("top", 0, "ohmic"), Contact("bot", N - 1, "ohmic")]), c


def mos(NA=1e17, ND=0.0, tox=10e-7, L_si=1e-4, h_if=5e-9, consts=None, n_ox=41, phi_ms=0.0, Qf=0.0):
    """MOS capacitor: gate at node 0, oxide n_ox nodes, silicon from the interface (first cell h_if <= 0.1 nm) to an
    ohmic body contact L_si away. Returns (device, consts, psi_bulk, C_ox)."""
    c = consts or get_constants("codata2022")
    xo = np.linspace(-tox, 0.0, n_ox)
    xs = np.concatenate([[0.0], np.geomspace(h_if, L_si, 400)])
    x = np.concatenate([xo[:-1], xs])
    mat = np.array(["SiO2"] * (n_ox - 1) + ["Si"] * (xs.size - 1), dtype=object)
    N = x.size
    si = x >= 0
    dev = Device1D(Mesh1D(x, mat), np.where(si, ND, 0.0), np.where(si, NA, 0.0),
                   [Contact("gate", 0, "gate", phi_ms=phi_ms), Contact("body", N - 1, "ohmic")], Qf=Qf)
    return dev, c, float(contact_potential(ND - NA, c)), c.eps_ox_abs / tox


def devsim_mos():
    """DEVSIM MOS AC device (fixture mesh, parity constants)."""
    fx = json.load(open(DATA / "ac_mos.json"))
    xo, xs = np.array(fx["mesh"]["x_ox_cm"]), np.array(fx["mesh"]["x_si_cm"])
    x = np.concatenate([xo[:-1], xs])
    mat = np.array(["SiO2"] * (xo.size - 1) + ["Si"] * (xs.size - 1), dtype=object)
    N = x.size
    c = get_constants("devsim_parity")
    dev = Device1D(Mesh1D(x, mat), 0.0, np.where(x >= 0, fx["NA"], 0.0),
                   [Contact("gate", 0, "gate", phi_ms=0.0), Contact("body", N - 1, "ohmic")])
    return dev, c, float(contact_potential(-fx["NA"], c)), fx
