"""1D box-method mesh (core data structure; constructors and refinement owned by d2-poisson).

Nodes x[0..N-1] in cm, strictly increasing. Edge i joins nodes i and i+1, length h[i]. Each edge (cell) carries a
material name ("Si" or "SiO2"); a node's control volume is half of each adjacent edge (dual volume ``vol``).
Interface nodes between two materials belong to both; their dual volume is split per material by ``vol_by_material``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..errors import RefusalError


@dataclass
class Mesh1D:
    x: np.ndarray
    material: np.ndarray = field(default=None)  # per edge, dtype object/str, length N-1; default all "Si"

    def __post_init__(self):
        self.x = np.asarray(self.x, dtype=float)
        if self.x.ndim != 1 or self.x.size < 2:
            raise RefusalError("mesh needs at least 2 nodes")
        if not np.all(np.diff(self.x) > 0):
            raise RefusalError("mesh nodes must be strictly increasing")
        if self.material is None:
            self.material = np.array(["Si"] * (self.x.size - 1), dtype=object)
        else:
            self.material = np.asarray(self.material, dtype=object)
            if self.material.shape != (self.x.size - 1,):
                raise RefusalError("material must give one name per edge (N-1)")

    @property
    def n_nodes(self) -> int:
        return int(self.x.size)

    @property
    def h(self) -> np.ndarray:
        """Edge lengths (cm), length N-1."""
        return np.diff(self.x)

    @property
    def vol(self) -> np.ndarray:
        """Dual (control) volume per node (cm), length N."""
        h = self.h
        v = np.zeros(self.n_nodes)
        v[:-1] += 0.5 * h
        v[1:] += 0.5 * h
        return v

    def vol_by_material(self, name: str) -> np.ndarray:
        """Part of each node's dual volume that lies in material ``name`` (cm)."""
        h = np.where(self.material == name, self.h, 0.0)
        v = np.zeros(self.n_nodes)
        v[:-1] += 0.5 * h
        v[1:] += 0.5 * h
        return v

    def node_in(self, name: str) -> np.ndarray:
        """Boolean mask: node touches an edge of material ``name``."""
        return self.vol_by_material(name) > 0.0

    @classmethod
    def uniform(cls, a: float, b: float, n: int, material: str = "Si") -> Mesh1D:
        return cls(np.linspace(a, b, int(n)), np.array([material] * (int(n) - 1), dtype=object))


# ===============================================================================================================
# D2 (owner d2-poisson): constructors, doping-driven line placement, junction rule, node doping, checks.
# Spec: guide research/1219/guides/D2.md; mesh-report sec. 3 and 7 (rule and cap); tests/SPEC.md D2 rows.
# Terms: the control volume (dual cell) of node i is [x_i - h_{i-1}/2, x_i + h_i/2], a left half h_{i-1}/2 and a
# right half h_i/2.
# ===============================================================================================================

Q_DEFAULT = 1.602176634e-19   # only for the Debye-length cap when no constants object is passed (CODATA 2022)
K_DEFAULT = 1.380649e-23
EPS0_DEFAULT = 8.8541878188e-14


def cv_edges(mesh_or_x) -> np.ndarray:
    """Control-volume boundaries: x_0, face midpoints, x_{N-1} (len N+1)."""
    x = mesh_or_x.x if isinstance(mesh_or_x, Mesh1D) else np.asarray(mesh_or_x, float)
    return np.r_[x[0], 0.5 * (x[1:] + x[:-1]), x[-1]]


def half_volumes(mesh: Mesh1D):
    """(left, right) halves of each node's control volume: h_{i-1}/2 (0 at node 0) and h_i/2 (0 at the last)."""
    h = mesh.h
    return np.r_[0.0, 0.5 * h], np.r_[0.5 * h, 0.0]


# ---------------------------------------------------------------------------------------------------------------
# node families
# ---------------------------------------------------------------------------------------------------------------
def uniform_nodes(x0: float, x1: float, n_cells: int) -> np.ndarray:
    return np.linspace(x0, x1, n_cells + 1)


def sinh_k(half: float, m0: int, h_min: float) -> float:
    """Grading strength k so that m0 intervals on [-half, half] have central spacing h_min (fixed point; golden
    ``golden_common.sinh_k``)."""
    k = 1.0
    for _ in range(300):
        k = math.asinh(half * k * (2.0 / m0) / h_min)
    return k


def sinh_nodes(half: float, m: int, k: float, center: float = 0.0) -> np.ndarray:
    """m intervals on [center-half, center+half]: x = c + half sinh(k s)/sinh(k), s uniform in [-1, 1].

    With k fixed, m -> 3m is a nested refinement (spacing ratio 3); with m odd the centre is a face midpoint. This
    is the DEVSIM golden family (research/1219/golden ``g2_pn_equilibrium.py``, kind 'sinh3')."""
    s = np.linspace(-1.0, 1.0, m + 1)
    x = center + half * np.sinh(k * s) / math.sinh(k)
    x[0], x[-1] = center - half, center + half
    return x


def plan_sinh_nodes(length: float, n: int, h0: float, node_on_center: bool = True) -> np.ndarray:
    """tcad-plan ``figures/src/pn1d.py`` ``graded_mesh``: n nodes, x = sinh(k s)/sinh(k) L/2, k = asinh(L/2/(h0 n/2)).
    With n odd the centre node sits on x = 0 (set exactly, as the golden F11 mesh does)."""
    s = np.linspace(-1.0, 1.0, n)
    k = np.arcsinh(length / 2 / (h0 * (n / 2)))
    x = np.sinh(k * s) / np.sinh(k) * length / 2
    x[0], x[-1] = -length / 2, length / 2
    if n % 2 == 1 and node_on_center:
        x[(n - 1) // 2] = 0.0
    return x


# ---------------------------------------------------------------------------------------------------------------
# doping-driven line placement
# ---------------------------------------------------------------------------------------------------------------
def debye_length(n_cm3: float, eps_r: float = 11.7, vt: float | None = None, q: float = Q_DEFAULT,
                 eps0: float = EPS0_DEFAULT) -> float:
    """Extrinsic Debye length sqrt(eps Vt / (q N)) in cm (41 nm at 1e16 cm^-3, eps 11.7, 300 K)."""
    if vt is None:
        vt = K_DEFAULT * 300.0 / Q_DEFAULT
    return math.sqrt(eps_r * eps0 * vt / (q * n_cm3))


def smooth_spacing(s: np.ndarray, h: np.ndarray, r_max: float) -> np.ndarray:
    """Lipschitz envelope h_s(s) = min_s' [h(s') + (r_max - 1)|s - s'|] (two-pass distance transform), so neighbouring
    cells differ by at most about r_max."""
    k = r_max - 1.0
    hs = np.maximum(np.asarray(h, float).copy(), 1e-300)
    for i in range(1, len(s)):
        hs[i] = min(hs[i], hs[i - 1] + k * (s[i] - s[i - 1]))
    for i in range(len(s) - 2, -1, -1):
        hs[i] = min(hs[i], hs[i + 1] + k * (s[i + 1] - s[i]))
    return hs


def place_lines(s0: float, s1: float, h_of_s, forced=(), r_max: float = 1.25, nsamp: int = 20001) -> np.ndarray:
    """Lines with spacing about h(s): smooth h (r_max), then between consecutive forced lines place
    ceil(int ds/h_s) cells with equal density, so every forced line is a node and no sliver cell appears."""
    s = np.linspace(s0, s1, nsamp)
    f = np.unique(np.clip(np.r_[np.asarray(forced, float), s0, s1], s0, s1))
    s = np.unique(np.r_[s, f])
    hs = smooth_spacing(s, h_of_s(s), r_max)
    dens = np.r_[0.0, np.cumsum(0.5 * (1.0 / hs[1:] + 1.0 / hs[:-1]) * np.diff(s))]
    out = [f[0]]
    for a, b in zip(f[:-1], f[1:]):
        da, db = np.interp([a, b], s, dens)
        n = max(int(np.ceil(db - da - 1e-9)), 1)
        lv = np.linspace(da, db, n + 1)[1:-1]
        out.extend(np.interp(lv, dens, s))
        out.append(b)
    return np.asarray(out, float)


def place_lines_checked(s0: float, s1: float, h_of_s, forced=(), r_max: float = 1.25) -> np.ndarray:
    """:func:`place_lines`, tightening the smoothing envelope until the placed lines meet growth <= r_max (integer
    cell counts between forced lines can overshoot the smoothed growth slightly)."""
    for shrink in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3):
        x = place_lines(s0, s1, h_of_s, forced, 1.0 + (r_max - 1.0) * shrink)
        h_ = np.diff(x)
        if len(h_) < 2 or np.max(np.maximum(h_[1:] / h_[:-1], h_[:-1] / h_[1:])) <= r_max + 1e-9:
            return x
    raise RefusalError(f"could not place lines with growth <= {r_max}; loosen r_max or the forced lines")


def doping_spacing(total_doping, s0: float, s1: float, beta: float = 0.25, h_max: float | None = None,
                   eps_r: float = 11.7, vt: float | None = None, n_i: float = 1.0e10, nsamp: int = 20001):
    """h(s) = min(h_max, beta N/|dN/ds|), N = N_D + N_A (total doping, cm^-3); h_max = min(user, 0.25 L_D(N_min)).

    ``total_doping`` is a callable N(s) (cm^-3). Returns (h callable, h_max used). The local length scale N/|N'| is
    smooth through a metallurgical junction (total doping has no zero there); a step in N gives h -> 0 at the step,
    which the smoothing turns into a geometric grading away from it."""
    sf = np.linspace(s0, s1, nsamp)
    N = np.abs(np.asarray(total_doping(sf), float)) + 2.0 * n_i
    cap = 0.25 * debye_length(float(N.min()), eps_r, vt)
    hmax = cap if h_max is None else min(float(h_max), cap)
    g = np.abs(np.gradient(N, sf)) + 1e-300
    with np.errstate(over="ignore", divide="ignore"):
        hf = np.minimum(beta * N / g, hmax)

    def h(s):
        return np.interp(s, sf, hf)

    return h, hmax


def lines_for_axis(s0: float, s1: float, total_doping, forced=(), beta: float = 0.25, h_max: float | None = None,
                   r_max: float = 1.25, steps=(), h_step: float | None = None, eps_r: float = 11.7,
                   vt: float | None = None, n_i: float = 1.0e10) -> np.ndarray:
    """Mesh lines on [s0, s1] from the doping shape (mesh-report sec. 7 ``lines_for_axis``) plus the junction rule.

    forced : positions that must be nodes (material interfaces, contact ends, mask edge, producer's x = 0)
    steps  : positions of abrupt doping steps. Each is put at a face midpoint: nodes are forced at step -/+ h_step/2
             (h_step defaults to the smallest of h_max and the spacing the rule asks for next to the step).
    """
    h, hmax = doping_spacing(total_doping, s0, s1, beta, h_max, eps_r, vt, n_i)
    steps = np.atleast_1d(np.asarray(steps, float))
    extra = []
    ds = (s1 - s0) / 20000.0
    for st in steps:
        if h_step is not None:
            hs = float(h_step)
        else:
            # the rule sees an abrupt step as N/|N'| -> 0; size the bracketing cell from the doping on each side
            # instead: the rule's spacing just outside the step, capped at 0.25 L_D of the heavier side
            side = np.array([st - 4 * ds, st + 4 * ds])
            n_heavy = float(np.max(np.abs(total_doping(side)))) + 2.0 * n_i
            hs = float(min(hmax, h(side).min(), 0.25 * debye_length(n_heavy, eps_r, vt)))
        if not (s0 < st - hs / 2 and st + hs / 2 < s1):
            raise RefusalError(f"doping step at {st} too close to the domain end for a face-midpoint placement")
        extra += [st - hs / 2, st + hs / 2]
    if len(steps):
        # the rule's spacing at a step is ~0; let the forced pair set the size there, then grade away at r_max
        hs_vals = [b - a for a, b in zip(extra[::2], extra[1::2])]

        def h2(s, _h=h, _st=steps, _hs=np.array(hs_vals), _w=4 * ds):
            # the sampled rule sees the step as N/|N'| -> 0 over a few samples on each side; replace that artefact
            # by the bracketing cell size (the smoothing then grades away from it at r_max)
            out = np.array(_h(s), float)
            for st, hh in zip(_st, _hs):
                near = np.abs(s - st) <= max(hh, _w)
                out[near] = np.maximum(out[near], hh)
            return out

        hfun = h2
    else:
        hfun = h
    forced_all = np.r_[np.asarray(forced, float), np.asarray(extra, float)]
    for st in steps:
        if np.any(np.abs(forced_all - st) < 1e-15 * max(1.0, abs(st))):
            raise RefusalError(f"a forced line sits on the doping step at {st}; steps must fall between nodes")
    x = place_lines_checked(s0, s1, hfun, forced_all, r_max)
    # the forced pair around a step must stay neighbours (no node between them)
    for a, b in zip(extra[::2], extra[1::2]):
        ia, ib = np.searchsorted(x, [a, b])
        if ib - ia != 1:
            raise RefusalError("internal: a node fell between the two nodes that bracket a doping step")
    return x


# ---------------------------------------------------------------------------------------------------------------
# checks
# ---------------------------------------------------------------------------------------------------------------
def check_steps_off_nodes(x, steps, allow_node_on_step: bool = False, rtol: float = 1e-12) -> None:
    """Refuse a mesh with a node on an abrupt doping step (guide D2 P4), unless the caller opts in. A node on a step
    makes the largest face field first order (P1); the potential stays second order with half-cell doping."""
    x = np.asarray(x, float)
    span = float(x[-1] - x[0])
    for st in np.atleast_1d(np.asarray(steps, float)):
        if np.any(np.abs(x - st) <= rtol * span) and not allow_node_on_step:
            raise RefusalError(f"a node sits on the doping step at x = {st:g} cm; place steps at face midpoints "
                            "(lines_for_axis(steps=...)) or pass allow_node_on_step=True")


# ---------------------------------------------------------------------------------------------------------------
# INTERFACE.md constructors (return Mesh1D)
# ---------------------------------------------------------------------------------------------------------------
def sinh_mesh(a: float, b: float, n: int, x0: float | None = None, beta: float = 3.0,
              material: str = "Si") -> Mesh1D:
    """n nodes on [a, b], finest near x0: x = x0 + half sinh(beta s)/sinh(beta), half = (b - a)/2, s uniform on
    [s_a, s_b] with x(s_a) = a, x(s_b) = b. With x0 the midpoint, s runs over [-1, 1] (the golden family with
    k = beta); x0 is a node only if some s_i = 0 (n odd and x0 central); with n even the centre is a face midpoint."""
    n = int(n)
    if n < 3 or not b > a:
        raise RefusalError("sinh_mesh needs n >= 3 and b > a")
    if beta <= 0:
        raise RefusalError("sinh_mesh grading beta must be > 0")
    x0 = 0.5 * (a + b) if x0 is None else float(x0)
    if not a < x0 < b:
        raise RefusalError("sinh_mesh centre x0 must lie inside (a, b)")
    half = 0.5 * (b - a)
    sb = math.sinh(beta)
    sa_, sb_ = math.asinh((a - x0) * sb / half) / beta, math.asinh((b - x0) * sb / half) / beta
    s = np.linspace(sa_, sb_, n)
    x = x0 + half * np.sinh(beta * s) / sb
    x[0], x[-1] = a, b
    return Mesh1D(x, np.array([material] * (n - 1), dtype=object))


def graded_mesh(a: float, b: float, total_doping, forced=(), steps=(), beta: float = 0.25, h_max: float | None = None,
                r_max: float = 1.25, consts=None, material: str = "Si", h_step: float | None = None) -> Mesh1D:
    """Doping-driven mesh (mesh-report sec. 7): h(s) = min(h_max, beta N/|dN/ds|), N = N_D + N_A, cap
    h_max <= 0.25 L_D(N_min), growth <= r_max, forced lines kept, abrupt steps at face midpoints.
    ``total_doping`` is a callable N(x) in cm^-3; ``consts`` (optional) gives eps_si, Vt and n_i for the cap."""
    eps_r, vt, ni = 11.7, None, 1.0e10
    if consts is not None:
        eps_r, vt, ni = consts.eps_si, consts.Vt, consts.ni
    x = lines_for_axis(a, b, total_doping, forced, beta, h_max, r_max, steps, h_step, eps_r, vt, ni)
    return Mesh1D(x, np.array([material] * (len(x) - 1), dtype=object))


def junction_mesh(a: float, b: float, xj: float, h_min: float, ratio: float = 1.1, h_max: float | None = None,
                  material: str = "Si") -> Mesh1D:
    """Mesh for an abrupt junction at xj: one cell of width h_min centred on xj (xj at a face midpoint, guide D2 P4),
    cells growing by at most ``ratio`` away from it up to h_max (default (b - a)/50)."""
    if not (a < xj - h_min / 2 and xj + h_min / 2 < b):
        raise RefusalError("junction cell does not fit inside the domain")
    if not ratio >= 1.0:
        raise RefusalError("ratio must be >= 1")
    hmax = (b - a) / 50.0 if h_max is None else float(h_max)
    if hmax < h_min:
        raise RefusalError("h_max must be >= h_min")

    def h(s):
        return np.minimum(h_min + (ratio - 1.0) * np.maximum(np.abs(s - xj) - h_min / 2, 0.0), hmax)

    x = place_lines_checked(a, b, h, [xj - h_min / 2, xj + h_min / 2], r_max=max(ratio, 1.0 + 1e-9))
    return Mesh1D(x, np.array([material] * (len(x) - 1), dtype=object))


def refine(mesh: Mesh1D, k: int) -> Mesh1D:
    """Split every edge into k equal parts (nested refinement: every old node is kept; materials inherited)."""
    k = int(k)
    if k < 1:
        raise RefusalError("refine factor must be >= 1")
    x = mesh.x
    pts = [x[0]]
    mats = []
    for i in range(len(x) - 1):
        for j in range(1, k + 1):
            pts.append(x[i] + (x[i + 1] - x[i]) * j / k)
            mats.append(mesh.material[i])
    pts = np.asarray(pts)
    pts[k::k] = x[1:]  # keep old nodes bit-exact
    return Mesh1D(pts, np.array(mats, dtype=object))


def jitter(mesh: Mesh1D, frac: float, seed: int = 0) -> Mesh1D:
    """Move every interior node by U(-frac, frac) times the smaller adjacent edge (frac < 0.5 keeps order).
    Nodes at material interfaces are kept fixed."""
    if not 0.0 <= frac < 0.5:
        raise RefusalError("jitter fraction must be in [0, 0.5)")
    rng = np.random.default_rng(seed)
    x = mesh.x.copy()
    h = mesh.h
    hloc = np.minimum(h[:-1], h[1:])
    d = rng.uniform(-frac, frac, len(x) - 2) * hloc
    fixed = np.zeros(len(x), bool)
    fixed[[0, -1]] = True
    m = mesh.material
    for i in range(1, len(x) - 1):
        if m[i - 1] != m[i]:
            fixed[i] = True
    x[1:-1] += np.where(fixed[1:-1], 0.0, d)
    return Mesh1D(x, mesh.material.copy())


# ---------------------------------------------------------------------------------------------------------------
# node doping
# ---------------------------------------------------------------------------------------------------------------
def node_doping(mesh: Mesh1D, f, average: bool = True) -> np.ndarray:
    """Doping value at each node from a callable f(x) (cm^-3).

    average=True (default): the half-cell (control-volume) average used by the box method, carrying each side's
    value on its half of the control volume: (vl f(x_i^-) + vr f(x_i^+)) / (vl + vr), with one-sided values taken
    just inside each half. On a node that sits on an abrupt step this is "half and half"; on every other node it
    equals f(x_i), i.e. doping is lumped at the node like the carrier terms. This is deliberate: integrating only
    the doping exactly over the control volume (carriers lumped) made the error about 10x larger
    (research/1219/tests/scripts/mms_poisson1d_graded.out); use :func:`cv_integral_doping` only to show that.

    average=False: f(x_i) itself (DEVSIM's node convention; the golden F11 mesh puts N_D on the x = 0 node).
    """
    x = mesh.x
    if not average:
        return np.asarray(f(x), float) * np.ones_like(x)
    vl, vr = half_volumes(mesh)
    h = mesh.h
    hmin = np.minimum(np.r_[h[0], h], np.r_[h, h[-1]])
    d = 1e-9 * hmin
    fl = np.asarray(f(x - d), float) * np.ones_like(x)
    fr = np.asarray(f(x + d), float) * np.ones_like(x)
    fl[0] = fr[0]
    fr[-1] = fl[-1]
    fx = np.asarray(f(x), float) * np.ones_like(x)
    scale = float(np.max(np.abs(np.r_[fx, fl, fr]))) or 1.0
    # a step on the node: the one-sided values differ by more than a smooth function can change over 1e-9 h
    step = np.abs(fr - fl) > 1e-6 * scale
    return np.where(step, (vl * fl + vr * fr) / (vl + vr), fx)


def cv_integral_doping(mesh: Mesh1D, f, npts: int = 8) -> np.ndarray:
    """Exact (Gauss-Legendre per half cell) control-volume average of a smooth f. NOT the solver default: see
    :func:`node_doping` (kept for the T8 test that documents the consistent-quadrature rule)."""
    gx, gw = np.polynomial.legendre.leggauss(npts)
    x = mesh.x
    e = cv_edges(mesh)
    out = np.zeros_like(x)
    for lo, hi, sl in ((e[:-1], x, slice(1, None)), (x, e[1:], slice(None, -1))):
        a, b = lo[sl], hi[sl]
        m, r = 0.5 * (a + b), 0.5 * (b - a)
        out[sl] += r * np.sum(gw[None, :] * f(m[:, None] + r[:, None] * gx[None, :]), axis=1)
    return out / mesh.vol


def check_mesh_1d(mesh: Mesh1D, r_max: float | None = 1.25, forced=(), min_ratio: float = 1e-3) -> dict:
    """Refusal checks (mesh-report sec. 7, the 1D part); raises RefusalError, returns the measured values.
    Control volumes sum to the length to 1e-12; growth <= r_max + 1e-9 (None skips it, e.g. for jittered test
    meshes); smallest cell >= min_ratio of its neighbour; every forced position (interface, contact end) is a node."""
    h = mesh.h
    length = float(mesh.x[-1] - mesh.x[0])
    vsum_err = abs(mesh.vol.sum() - length) / length
    if vsum_err > 1e-12:
        raise RefusalError(f"control volumes sum to the length only to {vsum_err:.1e}")
    ratio = np.maximum(h[1:] / h[:-1], h[:-1] / h[1:]) if len(h) > 1 else np.array([1.0])
    if r_max is not None and ratio.max() > r_max + 1e-9:
        i = int(np.argmax(ratio))
        raise RefusalError(f"growth ratio {ratio.max():.4f} > {r_max} between cells {i} and {i + 1}")
    if (1.0 / ratio).min() < min_ratio:
        raise RefusalError("a cell is smaller than 1e-3 of its neighbour (sliver)")
    for f in np.atleast_1d(np.asarray(forced, float)):
        if np.min(np.abs(mesh.x - f)) > 1e-12 * length:
            raise RefusalError(f"forced line {f:g} is not a node")
    return dict(volume_sum_rel_err=float(vsum_err), max_growth=float(ratio.max()), n_nodes=mesh.n_nodes,
                h_min=float(h.min()), h_max=float(h.max()))


def profile_mesh(x_src, donors_src, acceptors_src, forced=(), beta: float = 0.25, h_max: float | None = None,
                 r_max: float = 1.25, consts=None, material: str = "Si") -> Mesh1D:
    """Device mesh for a tabulated producer profile (implant/oxidation export), the "refine first" half of
    "refine then remap" (mesh-report sec. 6): the doping rule runs on the producer's total doping N_D + N_A,
    interpolated log-linearly between the producer's nodes, over the producer's span. Remap onto it afterwards with
    ``mesh.remap.remap_doping`` (dose to 1e-12, junction-depth check)."""
    xs = np.asarray(x_src, float)
    tot = np.asarray(donors_src, float) + np.asarray(acceptors_src, float)
    if xs.ndim != 1 or xs.size < 2 or np.any(np.diff(xs) <= 0):
        raise RefusalError("producer nodes must be strictly increasing")
    if tot.shape != xs.shape or np.any(tot < 0) or not np.all(np.isfinite(tot)):
        raise RefusalError("producer doping must be finite, non-negative, one value per node")
    logn = np.log(np.maximum(tot, 1.0))

    def total(s):
        return np.exp(np.interp(s, xs, logn))

    return graded_mesh(float(xs[0]), float(xs[-1]), total, forced=forced, beta=beta, h_max=h_max, r_max=r_max,
                       consts=consts, material=material)
