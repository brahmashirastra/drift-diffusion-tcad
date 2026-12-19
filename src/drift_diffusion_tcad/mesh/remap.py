"""Dose-keeping (conservative) remap of doping from a producer grid onto the device grid (milestone D2).

The producer's node values are read as control-volume averages (dual cells), so the producer's dose is the dual-cell
sum, which equals its trapezoid dose exactly (guide D2 pitfall P5). Each device control volume gets the overlap
average of the producer's piecewise-constant field:

    C_new[i] = (1 / |V_i|) * sum_j |V_i intersect W_j| C_old[j]

Computed on the common refinement of the two dual-cell sets (each segment lies in one producer cell and one device
cell), so a constant maps exactly and sum_i C_new[i] |V_i| equals the producer dose to round-off when the two grids
span the same interval. Beyond the producer's span the edge value is extended (recorded in the provenance).

Donors and acceptors are remapped separately and both are kept (D3 mobility needs N_D + N_A, which net doping cannot
give back; guide D2 P6).

Dose alone is not enough (mesh-report sec. 6): on coarse cells the remap smears a steep tail and moves the junction.
:func:`check_junction_depth` refuses a remap whose junction moved by more than one local device cell; refine the
device grid to the profile first (``grid1d.lines_for_axis``), then remap.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import sparse

from ..errors import RefusalError


def cv_edges(x) -> np.ndarray:
    """Control-volume boundaries of a node mesh: x_0, face midpoints, x_{N-1}."""
    x = np.asarray(x, float)
    return np.r_[x[0], 0.5 * (x[1:] + x[:-1]), x[-1]]


def _extended_edges(x_old, c_old, lo, hi):
    """Producer dual-cell edges and values, extended with the edge values to cover [lo, hi]."""
    e = cv_edges(x_old)
    c = np.asarray(c_old, float)
    ext = dict(left=0.0, right=0.0)
    if lo < e[0]:
        ext["left"] = float(e[0] - lo)
        e = np.r_[lo, e]
        c = np.r_[c[0], c]
    if hi > e[-1]:
        ext["right"] = float(hi - e[-1])
        e = np.r_[e, hi]
        c = np.r_[c, c[-1]]
    return e, c, ext


def _segments(e_old, e_new):
    """Common refinement of two edge lists over e_new's span: (old cell index, new cell index, length) per segment."""
    pts = np.unique(np.r_[e_old[(e_old > e_new[0]) & (e_old < e_new[-1])], e_new])
    mid = 0.5 * (pts[1:] + pts[:-1])
    jo = np.clip(np.searchsorted(e_old, mid) - 1, 0, len(e_old) - 2)
    jn = np.clip(np.searchsorted(e_new, mid) - 1, 0, len(e_new) - 2)
    return jo, jn, np.diff(pts)


def remap_1d(c_old, x_old, x_new, extend: str = "edge"):
    """Overlap-average remap of node values c_old on x_old onto the dual cells of x_new.

    C_new[i] = sum_j |V_i ^ W_j| C_old[j] / sum_j |V_i ^ W_j| over the common refinement of both dual-cell sets
    (a constant maps exactly; the dose sum_i C_new[i] |V_i| equals the producer's dual-cell dose to round-off).
    extend: 'edge' (default) extends the producer's first/last value beyond its span; 'refuse' raises if the device
    grid reaches past the producer's span. Returns (c_new, info) with info = dict(dose_old, dose_new, extended_cm).
    """
    x_old = np.asarray(x_old, float)
    x_new = np.asarray(x_new, float)
    if np.any(np.diff(x_old) <= 0) or np.any(np.diff(x_new) <= 0):
        raise RefusalError("remap grids must be strictly increasing")
    c_old = np.asarray(c_old, float)
    if c_old.shape != x_old.shape:
        raise RefusalError("c_old must have one value per producer node")
    e_new = cv_edges(x_new)
    if extend == "refuse" and (e_new[0] < x_old[0] or e_new[-1] > x_old[-1]):
        raise RefusalError("device grid reaches past the producer's span and extend='refuse'")
    e_old, c, ext = _extended_edges(x_old, c_old, e_new[0], e_new[-1])
    jo, jn, ln = _segments(e_old, e_new)
    num = np.bincount(jn, weights=ln * c[jo], minlength=len(x_new))
    den = np.bincount(jn, weights=ln, minlength=len(x_new))
    c_new = num / den
    w = np.diff(e_new)
    dose_old = float(np.sum(c_old * np.diff(cv_edges(x_old))))
    info = dict(dose_old=dose_old, dose_new=float(np.sum(c_new * w)), extended_cm=ext)
    return c_new, info


def overlap_matrix(x_old, x_new, extend: str = "edge") -> sparse.csr_matrix:
    """Sparse M with C_new = M @ C_old, M[i, j] = |V_i ^ W_j| / |V_i| (dual cells of both grids); rows sum to 1.
    Beyond the producer's span the edge column takes the overlap (edge extension), unless extend='refuse'."""
    x_old = np.asarray(x_old, float)
    x_new = np.asarray(x_new, float)
    eo = cv_edges(x_old)
    en = cv_edges(x_new)
    if extend == "refuse" and (en[0] < eo[0] or en[-1] > eo[-1]):
        raise RefusalError("device grid reaches past the producer's span and extend='refuse'")
    eo = eo.copy()
    eo[0] = min(eo[0], en[0])
    eo[-1] = max(eo[-1], en[-1])
    jo, jn, ln = _segments(eo, en)
    den = np.bincount(jn, weights=ln, minlength=len(x_new))
    M = sparse.csr_matrix((ln / den[jn], (jn, jo)), shape=(len(x_new), len(x_old)))
    M.sum_duplicates()
    return M


def remap_tensor(c_old, y_old, x_old, y_new, x_new, extend: str = "edge") -> np.ndarray:
    """2D tensor-grid remap, C_new = My C_old Mx^T (mesh-report sec. 6). c_old has shape (len(y_old), len(x_old)):
    rows are depth y, columns lateral x (implant export AXES_2D)."""
    c_old = np.asarray(c_old, float)
    if c_old.shape != (len(y_old), len(x_old)):
        raise RefusalError(f"field shape {c_old.shape} does not match grids ({len(y_old)}, {len(x_old)})")
    my = overlap_matrix(y_old, y_new, extend)
    mx = overlap_matrix(x_old, x_new, extend)
    return np.asarray((my @ c_old) @ mx.T.toarray())


def junction_depths(x, net) -> np.ndarray:
    """Positions where the net doping changes sign, by linear interpolation between nodes (cm)."""
    x = np.asarray(x, float)
    net = np.asarray(net, float)
    s = np.sign(net)
    idx = np.where(s[:-1] * s[1:] < 0)[0]
    return x[idx] - net[idx] * (x[idx + 1] - x[idx]) / (net[idx + 1] - net[idx])


def check_junction_depth(x_old, net_old, x_new, net_new, cells: float = 1.0) -> dict:
    """Refuse when a junction on the device grid moved more than ``cells`` local device cells from the producer's
    (mesh-report sec. 7). Returns the depths and shifts."""
    xo = junction_depths(x_old, net_old)
    xn = junction_depths(x_new, net_new)
    if len(xo) != len(xn):
        raise RefusalError(f"remap changed the number of junctions ({len(xo)} -> {len(xn)}); refine the device grid "
                        "to the profile first, then remap")
    x_new = np.asarray(x_new, float)
    shifts, local = [], []
    for a, b in zip(xo, xn):
        i = int(np.clip(np.searchsorted(x_new, b) - 1, 0, len(x_new) - 2))
        hloc = float(x_new[i + 1] - x_new[i])
        shifts.append(float(b - a))
        local.append(hloc)
        if abs(b - a) > cells * hloc:
            raise RefusalError(f"junction moved {abs(b - a) * 1e7:.2f} nm (> {cells} local cell of {hloc * 1e7:.2f} nm) "
                            "in the remap; refine the device grid to the profile first, then remap")
    return dict(x_j_old=xo, x_j_new=xn, shift=np.array(shifts), local_cell=np.array(local))


@dataclass
class RemappedDoping:
    """Donor and acceptor densities on the device grid (cm^-3), with provenance of the remap."""

    x: np.ndarray
    donors: np.ndarray
    acceptors: np.ndarray
    provenance: dict = field(default_factory=dict)

    @property
    def net(self) -> np.ndarray:
        return self.donors - self.acceptors

    @property
    def total(self) -> np.ndarray:
        return self.donors + self.acceptors


def remap_doping(x_old, donors_old, acceptors_old, x_new, extend: str = "edge", check_xj: bool = True,
                 xj_cells: float = 1.0) -> RemappedDoping:
    """Remap donors and acceptors separately; check dose (1e-12 relative) and junction depth."""
    nd, ind = remap_1d(donors_old, x_old, x_new, extend)
    na, ina = remap_1d(acceptors_old, x_old, x_new, extend)
    prov = dict(method="dual-cell overlap (conservative)", donors=ind, acceptors=ina,
                producer_nodes=len(np.asarray(x_old)), device_nodes=len(np.asarray(x_new)))
    for name, inf in (("donors", ind), ("acceptors", ina)):
        ext = inf["extended_cm"]
        if ext["left"] == 0.0 and ext["right"] == 0.0 and inf["dose_old"] != 0.0:
            rel = abs(inf["dose_new"] - inf["dose_old"]) / abs(inf["dose_old"])
            if rel > 1e-12:
                raise RefusalError(f"{name} dose changed by {rel:.1e} in the remap")
    if check_xj:
        prov["junction"] = check_junction_depth(x_old, np.asarray(donors_old) - np.asarray(acceptors_old), x_new,
                                                nd - na, xj_cells)
    return RemappedDoping(np.asarray(x_new, float), nd, na, prov)


def remap_conservative(x_src, c_src, x_dst, extend: str = "edge") -> np.ndarray:
    """INTERFACE.md name: dose-keeping remap of node values c_src on x_src onto x_dst (dual-cell overlap)."""
    return remap_1d(c_src, x_src, x_dst, extend)[0]
