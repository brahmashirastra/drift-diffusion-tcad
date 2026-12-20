"""Shared builder for the 2D integration chain (not a test module): writer -> structure files -> reader ->
device2d_from_structure (graded device mesh, dose-keeping remap) -> Device2D. Used by tests/test_integration_2d.py and by
validation/devsim/d6_integration_devsim.py (DEVSIM on the same mesh and node doping).

Producer field (imitates the implant repo's masked_implant_2d export, D6 guide sec. 5 integration case): arsenic
Q 1e15 cm^-2, R_p 0.05 um, dR_p 0.02 um, lateral sigma 0.03 um, mask on x < 0, on a 5 nm x 2 nm producer grid,
x in [-0.5, 0.5] um, y in [0, 0.6] um, p background 1e16. Contacts: 'src' on y = 0 for x in [0.1, 0.4] um (n+),
'sub' on y = 0.6 um. No oxide (gate=False).
"""
from __future__ import annotations

import numpy as np
from scipy.special import erfc

from drift_diffusion_tcad.io.schema import write_structure
from drift_diffusion_tcad.io.structure_reader import read_structure
from drift_diffusion_tcad.mesh.grid2d import Mesh2D, place_lines, rule_spacing
from drift_diffusion_tcad.structure2d import device2d_from_structure

UM = 1e-4
Q, RP, DRP, SX = 1e15, 0.05, 0.02, 0.03          # cm^-2, um
X_UM = np.linspace(-0.5, 0.5, 201)
Y_UM = np.linspace(0.0, 0.6, 301)


def arsenic_um(x_um, y_um):
    npk = Q / (np.sqrt(2 * np.pi) * DRP * UM)
    return npk * np.exp(-((y_um - RP) ** 2) / (2 * DRP ** 2)) * 0.5 * erfc(-x_um / (np.sqrt(2) * SX))


def write_case(stem):
    X, Y = np.meshgrid(X_UM, Y_UM, indexing="xy")             # [n_y, n_x], file layout
    write_structure(stem, X_UM, {"arsenic": arsenic_um(X, Y)}, y_um=Y_UM,
                    background={"type": "p", "concentration_cm3": 1e16})
    return read_structure(stem)


def device_mesh(beta=0.25, h_max=12.5e-7):
    """Graded lines from the total doping (mesh-report sec. 7 rule), mask edge and contact ends forced."""
    tot = lambda x, y: arsenic_um(x / UM, y / UM) + 1e16  # noqa: E731  (cm in, cm^-3 out)
    x0, x1, y1 = X_UM[0] * UM, X_UM[-1] * UM, Y_UM[-1] * UM
    xs = place_lines(x0, x1, rule_spacing((x0, x1), np.linspace(0, y1, 301), tot, "x", beta, h_max=h_max),
                     [x0, 0.0, 0.1 * UM, 0.4 * UM, x1])
    ys = place_lines(0.0, y1, rule_spacing((0.0, y1), np.linspace(x0, x1, 201), tot, "y", beta, h_max=h_max), [0.0, y1])
    return Mesh2D(xs, ys)


def build_device(stem):
    st = write_case(stem)
    contacts = {"src": dict(y=0.0, xlo=0.1 * UM, xhi=0.4 * UM), "sub": dict(y=Y_UM[-1] * UM)}
    return st, device2d_from_structure(st, mesh=device_mesh(), contacts=contacts, gate=False)
