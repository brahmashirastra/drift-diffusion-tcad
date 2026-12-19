"""Shared case for the 2D integration test and its DEVSIM fixture script (SPEC D6 test_integration_devsim_same_mesh).

An implant-style 2D export (arsenic through a mask edge at x = 0: Gaussian depth profile times the implant repo's
lateral eq. 1 factor 0.5 erfc(-x / (sqrt(2) sigma_x)); values as research/1219 guides/scripts/d6_integration.py) is
written with the package's test writer, read back with the reader, and remapped per species onto the device grid
with the dose-keeping tensor remap. Device grid as the prototype: x 81 uniform nodes over [-0.5, 0.5] um, y 160 nodes
(121 uniform to 0.3 um, then geometric to 1 um).
"""
import math

import numpy as np

UM = 1e-4
Q, RP, DRP, SIGMA_X = 1e15, 0.05, 0.02, 0.03       # cm^-2, um, um, um
NA_BG = 1e16
CONTACT_X = (0.2e-4, 0.5e-4)                         # cm, n contact on the surface


def producer():
    y_um = np.concatenate([np.linspace(0, 0.2, 201), np.linspace(0.2, 1.0, 81)[1:]])
    x_um = np.linspace(-0.5, 0.5, 201)
    c1d = Q / (math.sqrt(2 * math.pi) * DRP * UM) * np.exp(-0.5 * ((y_um - RP) / DRP) ** 2)
    lat = np.array([0.5 * math.erfc(-x / (math.sqrt(2) * SIGMA_X)) for x in x_um])
    return x_um, y_um, np.outer(c1d, lat)                   # [n_y, n_x]


def device_grid():
    xd = np.linspace(-0.5e-4, 0.5e-4, 81)
    yd = np.unique(np.concatenate([np.linspace(0, 0.3e-4, 121), np.geomspace(0.3e-4, 1e-4, 40)]))
    return xd, yd


def device_doping(tmpdir):
    """Write -> read -> remap. Returns xd, yd (cm), Nd, Na as node arrays [i, j] = [x, y] (cm^-3), info dict."""
    from drift_diffusion_tcad.io import read_structure, write_structure
    from drift_diffusion_tcad.mesh.remap import cv_edges, remap_tensor

    x_um, y_um, As = producer()
    h5, _ = write_structure(tmpdir / "masked_as_2d", x_um, {"arsenic": As}, y_um=y_um,
                            background={"type": "p", "concentration_cm3": NA_BG})
    st = read_structure(h5)
    xd, yd = device_grid()
    Nd_yx = remap_tensor(st.donors, st.y, st.x, yd, xd)
    Na_yx = remap_tensor(st.acceptors, st.y, st.x, yd, xd)
    w = lambda g: np.diff(cv_edges(g))  # noqa: E731
    dose_src = float(w(st.y) @ (st.donors) @ w(st.x))
    dose_dst = float(w(yd) @ Nd_yx @ w(xd))
    info = {"producer_nodes": [int(len(x_um)), int(len(y_um))], "device_nodes": [len(xd), len(yd)],
            "donor_dose_per_cm_src": dose_src, "donor_dose_per_cm_dst": dose_dst,
            "contact_n_x_cm": list(CONTACT_X), "Q": Q, "Rp_um": RP, "dRp_um": DRP, "sigma_x_um": SIGMA_X,
            "NA_background": NA_BG}
    return xd, yd, Nd_yx.T.copy(), Na_yx.T.copy(), info
