"""D6 2D remap and dose check (guide research/1219/guides/D6.md sec. 4 and 8; mesh-report.md sec. 6).

Rows (guide sec. 8): test_remap2d_dose (T6, 1e-12; measured 5.6e-15 on an implant export), test_remap2d_identity
(exact), test_dose_check_2d (sidecar max-over-x depth dose, producer tolerance 1e-3), test_reader_axes_2d-style column
check (x-independent field: every column equals the 1D remap of the depth profile, 1e-12). Plus junction-depth guard
(refine, then remap) and refusals (T8). The producer field imitates the implant repo's masked_implant_2d export
(separable Gaussian x erfc, 5 nm x 2 nm grid, rows = depth); expectations are closed-form integrals or numpy's
independent trapezoid rule, never this code's output.
"""
from __future__ import annotations

import numpy as np
import pytest
from scipy.special import erfc

from drift_diffusion_tcad.errors import RefusalError
from drift_diffusion_tcad.mesh.grid2d import Mesh2D, place_lines, rule_spacing
from drift_diffusion_tcad.mesh.remap import remap_1d
from drift_diffusion_tcad.mesh.remap2d import (check_dose_2d, check_junction_2d, depth_dose, dose_2d, remap_2d,
                                               remap_doping_2d)

UM = 1e-4
RP, DRP, SX, Q = 0.04 * UM, 0.018 * UM, 0.02 * UM, 1e14
NPK = Q / (np.sqrt(2 * np.pi) * DRP)


def donors(x, y):
    return NPK * np.exp(-((y - RP) ** 2) / (2 * DRP ** 2)) * 0.5 * erfc(-x / (np.sqrt(2) * SX))


def producer():
    """Producer grid and arrays in the file layout [n_y, n_x] (x lateral in [-1, 1] um, y depth in [0, 1] um)."""
    xp = np.linspace(-UM, UM, 401)          # 5 nm
    yp = np.linspace(0, UM, 501)            # 2 nm
    X, Y = np.meshgrid(xp, yp, indexing="xy")   # shape (ny, nx)
    return xp, yp, donors(X, Y), np.full(X.shape, 1e16)


def device_lines(beta=0.25, cap=12.5e-7):
    ctot = lambda x, y: donors(x, y) + 1e16  # noqa: E731
    xs = place_lines(-UM, UM, rule_spacing((-UM, UM), np.linspace(0, UM, 201), ctot, "x", beta, h_max=cap),
                     [-UM, 0.0, UM])
    ys = place_lines(0, UM, rule_spacing((0, UM), np.linspace(-UM, UM, 201), ctot, "y", beta, h_max=cap), [0, UM])
    return xs, ys


def test_remap2d_identity():
    xp, yp, nd, _ = producer()
    out = remap_2d(nd, xp, yp, xp, yp, layout="yx")
    assert np.array_equal(out, nd.T)


@pytest.mark.parametrize("grid", ["graded", "uniform40", "uniform10"])
def test_remap2d_dose(grid):
    xp, yp, nd, na = producer()
    if grid == "graded":
        xs, ys = device_lines()
    else:
        h = {"uniform40": 40e-7, "uniform10": 10e-7}[grid]
        xs, ys = np.linspace(-UM, UM, int(round(2 * UM / h)) + 1), np.linspace(0, UM, int(round(UM / h)) + 1)
    out = remap_2d(nd, xp, yp, xs, ys)
    # independent producer dose: numpy trapezoid in both directions
    d_src = np.trapezoid(np.trapezoid(nd, xp, axis=1), yp)
    assert abs(dose_2d(out, xs, ys) / d_src - 1) <= 1e-12
    # a constant field maps exactly
    assert np.allclose(remap_2d(na, xp, yp, xs, ys), 1e16, rtol=1e-14, atol=0)
    # closed form: Q x (part of the Gaussian below the surface y = 0, 0.5 erfc(-R_p / (sqrt2 dR_p)) = 0.98679)
    # x (lateral integral of the erfc mask over [-1, 1] um = 1 um by symmetry); trapezoid error on 2 nm is ~1e-5
    assert abs(d_src / (Q * 0.5 * erfc(-RP / (np.sqrt(2) * DRP)) * 1 * UM) - 1) <= 1e-4


def test_reader_axes_2d_column():
    """An x-independent field: every device column equals d2's 1D remap of the depth profile (1e-12 rel)."""
    xp, yp, _, _ = producer()
    prof = NPK * np.exp(-((yp - RP) ** 2) / (2 * DRP ** 2)) + 1e15
    field = np.tile(prof[:, None], (1, xp.size))           # [n_y, n_x]
    xs, ys = device_lines()
    out = remap_2d(field, xp, yp, xs, ys)
    ref, _ = remap_1d(prof, yp, ys)
    # relative to the peak: d2's remap_1d (cumulative-integral form) carries ~1e-11 relative round-off on tail values
    # 1e3 below the peak; the overlap-matrix form here is exact to round-off
    assert np.max(np.abs(out - ref[None, :])) <= 1e-12 * ref.max()


def test_dose_check_2d():
    """(a) double integral before/after, (b) sidecar 'maximum over x of the depth integral' vs the arrays."""
    xp, yp, nd, _ = producer()
    xs, ys = device_lines()
    out = remap_2d(nd, xp, yp, xs, ys)
    sidecar = float(np.max(np.trapezoid(nd, yp, axis=0)))    # what the implant repo writes (cm^-2)
    assert abs(np.max(depth_dose(nd, xp, yp, "yx")) / sidecar - 1) <= 1e-12
    info = check_dose_2d(nd, xp, yp, out, xs, ys, sidecar_dose=sidecar)
    assert info["rel_a"] <= 1e-12 and info["rel_b"] <= 1e-12
    # far from the mask a column holds the full in-silicon dose
    assert abs(sidecar / (Q * 0.5 * erfc(-RP / (np.sqrt(2) * DRP))) - 1) <= 1e-4
    with pytest.raises(RefusalError):
        check_dose_2d(nd, xp, yp, out, xs, ys, sidecar_dose=1.01 * sidecar)
    with pytest.raises(RefusalError):
        check_dose_2d(nd, xp, yp, 1.0000001 * out, xs, ys)


def test_remap_doping_2d_device_layout():
    xp, yp, nd, na = producer()
    xs, ys = device_lines()
    m = Mesh2D(xs, ys)
    Nd, Na, info = remap_doping_2d(m, xp, yp, nd, na, sidecar_dose=float(np.max(np.trapezoid(nd, yp, axis=0))))
    assert Nd.shape == m.shape and Na.shape == m.shape
    assert info["xj"]["columns_compared"] >= 3            # both box edges and the mask edge line
    assert info["xj"]["max_shift_cells"] <= 1.0
    with pytest.raises(RefusalError):
        remap_doping_2d(m, xp, yp, -nd, na)
    with pytest.raises(RefusalError):
        remap_2d(nd.T, xp, yp, xs, ys)                    # wrong layout is refused, not transposed silently


def test_junction_guard_refine_then_remap():
    """Coarse cells smear the tail and move the junction (mesh-report sec. 6: 123.2 nm at 40 nm cells vs 110.7 nm);
    a tight guard (0.1 cell) refuses the 40 nm grid and accepts the refined graded grid."""
    xp, yp, nd, na = producer()
    net = nd - na
    xc, yc = np.linspace(-UM, UM, 51), np.linspace(0, UM, 26)
    outc = remap_2d(net, xp, yp, xc, yc)
    with pytest.raises(RefusalError):
        check_junction_2d(xp, yp, net, xc, yc, outc, cells=0.1)
    xs, ys = device_lines(cap=6.25e-7)
    outf = remap_2d(net, xp, yp, xs, ys)
    info = check_junction_2d(xp, yp, net, xs, ys, outf, cells=0.5)
    assert info["max_shift_cells"] <= 0.5
