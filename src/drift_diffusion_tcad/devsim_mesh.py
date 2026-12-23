"""DEVSIM 1D node sets and devices, reproduced bit for bit (D4 parity; research/1219/guides/D4.md P4, P5).

Parity with DEVSIM needs DEVSIM's exact nodes, because DEVSIM's shipped grids are not mesh-converged (golden run:
the B1 diode's own grid is 3.8e-5 to 7.0e-5 from the converged current, 40-70 times the 1e-6 gate). This module
re-implements DEVSIM 2.13.0's 1D mesher (source commit 3542497a7a6045f5a12c26f29f577c3b5bf1708f, Apache-2.0):

- ``src/meshing/MeshUtil.cc`` l.18 ``tolerance = 1.0e-10``; l.20-35 ``equidistance``; l.37-67 ``variable``
  (geometric spacing, ratio r = (L - s_l)/(L - s_h), step i is ``s_l*pow(r, int(i))``, the last point snaps to the
  line when within 1e-10 of it and one point at ``x_h - s_h`` is inserted then); l.69-98 ``getPoints`` (equal
  spacings within relative 1e-10 use ``equidistance``; s_l + s_h longer than the interval gives one cell).
- ``src/meshing/Mesh1d.cc`` l.55-110 ``SetLocationsAndTags``: lines sorted by position; interval i uses the left
  line's positive spacing and the right line's negative spacing (``add_1d_mesh_line(ps=..., ns=...)``, ns = ps
  when not given).

Checked: identical to DEVSIM's own node list for the B1 diode (465 nodes, every value equal) and for 245 random line
sets (tests/test_devsim_mesh.py stores the diode list; ``scripts/check_devsim_mesh.py`` reruns the random check when
DEVSIM is installed). The tolerance 1e-10 is in the mesh's length unit (cm here), as in DEVSIM.

Doping: DEVSIM's ``step(0) = 1``, so with ``Acceptors = N_A step(x_j - x)`` and ``Donors = N_D step(x - x_j)`` the
node exactly at the junction carries both species (net 0, total N_A + N_D; guide P4). ``devsim_step_doping`` does
the same; it is not the control-volume average that ``mesh.grid1d.node_doping`` gives for physics runs.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .errors import RefusalError
from .mesh.grid1d import Mesh1D

TOLERANCE = 1.0e-10  # MeshUtil.cc l.18 (absolute, in the mesh's length unit)

# DEVSIM 2.13.0 examples/diode/diode_common.py l.48-55 (CreateMesh, used by diode_1d.py) and l.61-69 (CreateMesh2,
# used by ssac_diode.py); examples/capacitance/cap1d.py l.30-31. Units cm.
DIODE_LINES = ((0.0, 1e-7), (0.5e-5, 1e-9), (1e-5, 1e-7))
DIODE2_LINES = ((0.0, 1e-7), (0.5e-5, 1e-8), (1e-5, 1e-7))
CAP_LINES = ((0.0, 0.1), (1.0, 0.1))
DIODE_JUNCTION_CM = 0.5e-5
DIODE_DOPING_CM3 = 1.0e18


def equidistance(xl: float, xh: float, sl: float) -> list[float]:
    """MeshUtil.cc ``equidistance`` (l.20-35): steps of ``sl``; a point within 1e-10 of ``xh`` snaps to it."""
    ret = [xl]
    x = xl
    while x < xh:
        x += sl
        if x > (xh - TOLERANCE):
            x = xh
        ret.append(x)
    return ret


def variable(xl: float, xh: float, sl: float, sh: float) -> list[float]:
    """MeshUtil.cc ``variable`` (l.37-67): geometric spacing from ``sl`` towards ``sh``."""
    L = xh - xl
    r = (L - sl) / (L - sh)
    x = xl
    ret = [xl]
    i = 0
    while x < xh:
        x += sl * (r ** int(i))  # C++ pow(double, int) promotes to pow(double, double), as Python's float ** int
        if x > (xh - TOLERANCE):
            x = xh
            tpos = x - sh  # "need to have at least one pt with the minimum spacing"
            if ret[-1] < tpos:
                ret.append(tpos)
        ret.append(x)
        i += 1
    return ret


def get_points(xl: float, xh: float, sl: float, sh: float) -> list[float]:
    """MeshUtil.cc ``getPoints`` (l.69-98): the points of one interval, both ends included."""
    if not xl < xh:
        raise RefusalError("mesh line positions must be strictly increasing")
    if not (sl > 0.0 and sh > 0.0):
        raise RefusalError("mesh spacings must be positive")
    if abs(sh - sl) / sh < TOLERANCE:
        return equidistance(xl, xh, sl)
    if (xl + sl) > (xh - sh):
        return equidistance(xl, xh, (xh - xl))
    return variable(xl, xh, sl, sh)


def mesh_points(lines: Sequence[Sequence[float]]) -> np.ndarray:
    """Node positions for DEVSIM ``add_1d_mesh_line`` calls.

    ``lines``: (pos, ps) or (pos, ps, ns) per line, any order (DEVSIM sorts by position; Mesh1d.cc l.59).
    """
    if len(lines) < 2:
        raise RefusalError("need at least two mesh lines")
    pts = []
    for ln in lines:
        pos, ps = float(ln[0]), float(ln[1])
        ns = float(ln[2]) if len(ln) > 2 and ln[2] is not None else ps
        if not (np.isfinite(pos) and ps > 0.0 and ns > 0.0):
            raise RefusalError(f"bad mesh line {ln!r}")
        pts.append((pos, ps, ns))
    pts.sort(key=lambda t: t[0])
    locs = [pts[0][0]]
    sl = pts[0][1]
    for pos, ps, ns in pts[1:]:
        seg = get_points(locs[-1], pos, sl, ns)
        locs.extend(seg[1:])
        sl = ps
    return np.array(locs, dtype=float)


def devsim_diode_mesh(variant: str = "diode_1d") -> Mesh1D:
    """DEVSIM's 0.1 um diode node set: ``"diode_1d"`` (CreateMesh, 465 nodes; B1) or ``"ssac"`` (CreateMesh2; B5)."""
    lines = {"diode_1d": DIODE_LINES, "ssac": DIODE2_LINES}.get(variant)
    if lines is None:
        raise RefusalError(f"unknown DEVSIM diode mesh {variant!r}; use 'diode_1d' or 'ssac'")
    return Mesh1D(mesh_points(lines))


def devsim_cap_mesh() -> Mesh1D:
    """DEVSIM cap1d.py node set: 0 to 1 cm, 0.1 cm spacing (11 nodes). Material SiO2 (cap1d sets eps 3.9 eps0 on a
    region DEVSIM calls "Si"; there are no carriers, so the dielectric name is the accurate label)."""
    x = mesh_points(CAP_LINES)
    return Mesh1D(x, np.array(["SiO2"] * (x.size - 1), dtype=object))


def devsim_step_doping(x, NA: float = DIODE_DOPING_CM3, ND: float = DIODE_DOPING_CM3,
                       xj: float = DIODE_JUNCTION_CM) -> tuple[np.ndarray, np.ndarray]:
    """(Nd, Na) per node as DEVSIM's ``step()`` gives them: p side x <= xj, n side x >= xj, both at x == xj."""
    x = np.asarray(x, dtype=float)
    if NA < 0 or ND < 0:
        raise RefusalError("doping must be non-negative")
    Na = np.where(x <= xj, float(NA), 0.0)
    Nd = np.where(x >= xj, float(ND), 0.0)
    return Nd, Na


def devsim_diode_device(variant: str = "diode_1d"):
    """The DEVSIM B1 diode as a Device1D: p side (N_A 1e18) with contact "top" at x = 0, n side (N_D 1e18) with
    contact "bot" at x = 1e-5 cm, DEVSIM step() doping. Bias is applied to "top" in diode_1d.py."""
    from .structure import Contact, Device1D

    mesh = devsim_diode_mesh(variant)
    Nd, Na = devsim_step_doping(mesh.x)
    return Device1D(mesh=mesh, Nd=Nd, Na=Na,
                    contacts=[Contact("top", 0), Contact("bot", mesh.n_nodes - 1)])
