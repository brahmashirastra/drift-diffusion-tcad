"""2D dose-keeping remap onto a Mesh2D, and the two-part 2D dose check (D6; owner d6-2d).

Guide research/1219/guides/D6.md sec. 4 and mesh-report.md sec. 6. Built on d2's 1D overlap matrices
(``mesh.remap.overlap_matrix``): C_new = R_x C R_y^T in the device layout [x, y] (= the producer's R_y C R_x^T in its
[y, x] layout). Producer node values are control-volume averages, so the dual-cell sum the remap conserves equals the
producer's own trapezoid dose.

The two-part check (D6 guide sec. 4, verify list G):
  (a) double integral (cm^-1) of the source arrays vs the remapped field: relative 1e-12 when the grids span the same
      box (edge extension otherwise, recorded);
  (b) the producer sidecar's ``dose_kind: "maximum over x of the depth integral"`` (cm^-2) vs the same quantity
      recomputed here from the producer's arrays, at the producer's tolerance (1e-3 default).
Dose alone is not enough: on coarse cells the remap smears the tail and deepens the junction (mesh-report sec. 6), so
``remap_doping_2d`` also checks the junction depth of every column against the producer's, within one local cell.
"""
from __future__ import annotations

import numpy as np

from ..errors import RefusalError
from .grid2d import Mesh2D
from .remap import cv_edges, junction_depths, overlap_matrix


def _layout(c, x, y, layout):
    c = np.asarray(c, float)
    if layout == "yx":
        c = c.T
    elif layout != "xy":
        raise RefusalError("layout must be 'yx' (structure file, rows = depth) or 'xy' (device)")
    if c.shape != (len(x), len(y)):
        raise RefusalError(f"field shape {c.shape} does not match grids ({len(x)}, {len(y)}) in layout 'xy'")
    if not np.all(np.isfinite(c)):
        raise RefusalError("doping field has non-finite values")
    return c


def remap_2d(c_src, x_src, y_src, x_dst, y_dst, layout="yx", extend="edge") -> np.ndarray:
    """Conservative tensor remap. ``layout`` of the source: "yx" = [n_y, n_x] (schema-1.1 files), "xy" = [n_x, n_y].
    Returns the device layout [len(x_dst), len(y_dst)]."""
    c = _layout(c_src, x_src, y_src, layout)
    Rx = overlap_matrix(x_src, x_dst, extend)
    Ry = overlap_matrix(y_src, y_dst, extend)
    return np.asarray(Rx @ (Ry @ c.T).T)


def dose_2d(c, x, y, layout="xy") -> float:
    """Double integral (cm^-1 for cm^-3 fields) as the dual-cell sum = trapezoid rule in both directions."""
    c = _layout(c, x, y, layout)
    wx, wy = np.diff(cv_edges(x)), np.diff(cv_edges(y))
    return float(wx @ c @ wy)


def depth_dose(c, x, y, layout="xy") -> np.ndarray:
    """Trapezoid depth integral (cm^-2) of every lateral column, shape (len(x),)."""
    c = _layout(c, x, y, layout)
    return c @ np.diff(cv_edges(y))


def check_dose_2d(c_src, x_src, y_src, c_dst, x_dst, y_dst, sidecar_dose=None, sidecar_rtol=1e-3, layout="yx",
                  rtol=1e-12) -> dict:
    """Two-part dose check. Raises RefusalError on failure; returns the numbers (provenance)."""
    d_src = dose_2d(c_src, x_src, y_src, layout)
    d_dst = dose_2d(c_dst, x_dst, y_dst, "xy")
    same_box = (abs(x_src[0] - x_dst[0]) <= 1e-12 * np.ptp(x_src) and abs(x_src[-1] - x_dst[-1]) <= 1e-12 * np.ptp(x_src)
                and abs(y_src[0] - y_dst[0]) <= 1e-12 * np.ptp(y_src) and abs(y_src[-1] - y_dst[-1]) <= 1e-12 * np.ptp(y_src))
    rel_a = abs(d_dst - d_src) / max(abs(d_src), 1e-300)
    out = {"double_integral_src": d_src, "double_integral_dst": d_dst, "rel_a": rel_a, "same_box": same_box}
    if same_box and rel_a > rtol:
        raise RefusalError(f"2D remap changed the double-integral dose by {rel_a:.3e} (> {rtol:g})")
    if sidecar_dose is not None:
        mine = float(np.max(depth_dose(c_src, x_src, y_src, layout)))
        rel_b = abs(mine - sidecar_dose) / abs(sidecar_dose)
        out.update({"max_depth_dose_src": mine, "sidecar_dose": float(sidecar_dose), "rel_b": rel_b})
        if rel_b > sidecar_rtol:
            raise RefusalError(f"sidecar max-over-x depth dose {sidecar_dose:.6e} vs arrays {mine:.6e} "
                               f"(rel {rel_b:.2e} > {sidecar_rtol:g})")
    return out


def check_junction_2d(x_src, y_src, net_src, x_dst, y_dst, net_dst, cells=1.0, layout="yx") -> dict:
    """Junction depth along y of every device column vs the producer's column at the same x (columns present in both grids), within ``cells`` local device cells. Columns with a different number of junctions are refused."""
    ns = _layout(net_src, x_src, y_src, layout)
    nd = _layout(net_dst, x_dst, y_dst, "xy")
    worst = 0.0
    hy = np.diff(y_dst)
    xs = np.asarray(x_src, float)
    tol = 1e-12 * np.ptp(xs)
    compared = 0
    for i, xv in enumerate(x_dst):
        k = int(np.argmin(np.abs(xs - xv)))
        if abs(xs[k] - xv) > tol:
            continue  # only columns present in both grids are compared exactly
        compared += 1
        js, jd = junction_depths(y_src, ns[k]), junction_depths(y_dst, nd[i])
        if len(js) != len(jd):
            raise RefusalError(f"column x = {xv:.4e} cm: {len(js)} junctions in the producer, {len(jd)} after remap")
        for a, b in zip(js, jd):
            j = min(int(np.searchsorted(y_dst, b)), len(hy) - 1)
            h = hy[max(j - 1, 0):j + 1].max()
            worst = max(worst, abs(a - b) / h)
            if abs(a - b) > cells * h:
                raise RefusalError(f"junction moved {abs(a - b) * 1e7:.2f} nm (> {cells} local cell of "
                                   f"{h * 1e7:.2f} nm) at x = {xv * 1e4:.4f} um: refine the device grid first")
    return {"max_shift_cells": worst, "columns_compared": compared}


def remap_doping_2d(mesh: Mesh2D, x_src, y_src, donors, acceptors, layout="yx", extend="edge", sidecar_dose=None,
                    sidecar_rtol=1e-3, check_xj=True, semiconductor="Si") -> tuple:
    """Remap donors and acceptors separately onto ``mesh`` (device layout), zero outside the semiconductor.
    Returns (Nd, Na, info). Refuses negative input, a failed dose check, or a moved junction (``check_xj``)."""
    if np.any(np.asarray(donors) < 0) or np.any(np.asarray(acceptors) < 0):
        raise RefusalError("doping must be non-negative")
    Nd = remap_2d(donors, x_src, y_src, mesh.x, mesh.y, layout, extend)
    Na = remap_2d(acceptors, x_src, y_src, mesh.x, mesh.y, layout, extend)
    info = {"donors": check_dose_2d(donors, x_src, y_src, Nd, mesh.x, mesh.y, sidecar_dose, sidecar_rtol, layout),
            "acceptors": check_dose_2d(acceptors, x_src, y_src, Na, mesh.x, mesh.y, None, sidecar_rtol, layout),
            "extend": extend}
    if check_xj:
        info["xj"] = check_junction_2d(x_src, y_src, np.asarray(donors) - np.asarray(acceptors), mesh.x, mesh.y,
                                       Nd - Na, layout=layout)
    semi = mesh.node_in(semiconductor).reshape(mesh.shape)
    return np.where(semi, Nd, 0.0), np.where(semi, Na, 0.0), info
