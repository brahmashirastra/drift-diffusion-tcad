"""2D tensor-product box-method mesh (D6; owner d6-2d). Guide: research/1219/guides/D6.md sec. 2, mesh-report.md s7.

Lines x[0..nx-1] (lateral) and y[0..ny-1] (depth), cm, strictly increasing. Cell (i, j) = [x_i, x_{i+1}] x
[y_j, y_{j+1}] holds one material name ("Si", "SiO2", ...) or None (void: outside the device). Node (i, j) has
flat index k = i * ny + j; node arrays have shape (nx, ny).

Box method: node (i, j) owns a quarter of each of its (up to four) cells. Each edge carries a *per-material*
geometric coupling (dual face length / edge length, dimensionless): every cell adds its half of the dual face to the
edges along its sides, with its own material. The electrostatic coupling of an edge is sum_m eps_m * geom_m, i.e.
the half-face (area-weighted arithmetic) permittivity rule of ch04 referee fix 9; an edge along a Si/SiO2 interface
gets eps_Si on its silicon half-face and eps_ox on its oxide half-face. The harmonic mean is kept only as a test
option (``face_rule="harmonic"``): it is first order on this mesh (D6 guide sec. 2, test_harmonic_rule_rejected).

Also here: a general edge graph (``Graph2D``) so that a triangle mesh (circumcentric couplings, signed) can be built
for the obtuse-triangle guard and the tensor-vs-split identity, the mesh check, and the graded line rule
(``place_lines`` / ``rule_spacing``, mesh-report sec. 7, reference meshgen.py).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..errors import RefusalError

VOID = None


@dataclass
class Graph2D:
    """Box-method edge graph. coords (N, 2) cm; edges (E, 2) int64 node pairs; length (E,) cm;
    geom {material: (E,)} dimensionless couplings; vol {material: (N,)} cm^2 per node."""
    coords: np.ndarray
    edges: np.ndarray
    length: np.ndarray
    geom: dict
    vol: dict

    @property
    def n_nodes(self) -> int:
        return int(self.coords.shape[0])

    def couple(self, eps_by_material: dict | None = None, material: str | None = None) -> np.ndarray:
        """Edge coupling. With ``eps_by_material`` {name: eps (F/cm)}: sum_m eps_m geom_m (F/cm).
        With ``material``: geometric coupling of that material only (carrier fluxes in a semiconductor)."""
        if material is not None:
            return self.geom.get(material, np.zeros(len(self.length)))
        out = np.zeros(len(self.length))
        for m, g in self.geom.items():
            if m not in eps_by_material:
                raise RefusalError(f"no permittivity given for material {m!r}")
            out += eps_by_material[m] * g
        return out

    def total_vol(self) -> np.ndarray:
        v = np.zeros(self.n_nodes)
        for a in self.vol.values():
            v += a
        return v

    def active(self) -> np.ndarray:
        """Nodes that belong to at least one non-void cell."""
        return self.total_vol() > 0.0


@dataclass
class Mesh2D:
    """Rectilinear tensor mesh with a material per cell (shape (nx-1, ny-1); None = void)."""
    x: np.ndarray
    y: np.ndarray
    material: np.ndarray = field(default=None)

    def __post_init__(self):
        self.x = np.asarray(self.x, dtype=float)
        self.y = np.asarray(self.y, dtype=float)
        for name, a in (("x", self.x), ("y", self.y)):
            if a.ndim != 1 or a.size < 2:
                raise RefusalError(f"mesh needs at least 2 {name} lines")
            if not np.all(np.isfinite(a)) or not np.all(np.diff(a) > 0):
                raise RefusalError(f"{name} lines must be finite and strictly increasing")
        shape = (self.x.size - 1, self.y.size - 1)
        if self.material is None:
            self.material = np.full(shape, "Si", dtype=object)
        else:
            m = np.asarray(self.material, dtype=object)
            if m.shape != shape:
                raise RefusalError(f"material must have shape (nx-1, ny-1) = {shape}, got {m.shape}")
            self.material = m.copy()

    # ---- basic geometry -------------------------------------------------------------------------------------
    @property
    def nx(self) -> int:
        return int(self.x.size)

    @property
    def ny(self) -> int:
        return int(self.y.size)

    @property
    def n_nodes(self) -> int:
        return self.nx * self.ny

    @property
    def shape(self) -> tuple:
        return (self.nx, self.ny)

    @property
    def hx(self) -> np.ndarray:
        return np.diff(self.x)

    @property
    def hy(self) -> np.ndarray:
        return np.diff(self.y)

    def index(self, i, j):
        """Flat node index of node (i, j)."""
        return np.asarray(i) * self.ny + np.asarray(j)

    def coords(self) -> np.ndarray:
        X, Y = np.meshgrid(self.x, self.y, indexing="ij")
        return np.c_[X.ravel(), Y.ravel()]

    def materials(self) -> list:
        return sorted({m for m in self.material.ravel() if m is not None})

    def cell_mask(self, name) -> np.ndarray:
        return np.array([[m == name for m in row] for row in self.material], dtype=bool).reshape(self.material.shape)

    def set_material(self, name, xlo=-np.inf, xhi=np.inf, ylo=-np.inf, yhi=np.inf):
        """Assign ``name`` (or None) to every cell whose centre lies in the box."""
        xc = 0.5 * (self.x[1:] + self.x[:-1])
        yc = 0.5 * (self.y[1:] + self.y[:-1])
        m = ((xc >= xlo) & (xc <= xhi))[:, None] & ((yc >= ylo) & (yc <= yhi))[None, :]
        self.material[m] = name
        return self

    # ---- box method -----------------------------------------------------------------------------------------
    def vol_by_material(self, name) -> np.ndarray:
        """Area (cm^2) of each node's control volume lying in material ``name``, shape (N,)."""
        q = np.where(self.cell_mask(name), np.outer(self.hx, self.hy) / 4.0, 0.0)
        v = np.zeros(self.shape)
        v[:-1, :-1] += q
        v[1:, :-1] += q
        v[:-1, 1:] += q
        v[1:, 1:] += q
        return v.ravel()

    @property
    def vol(self) -> np.ndarray:
        """Total (all materials, voids excluded) control-volume area per node, cm^2."""
        return sum((self.vol_by_material(m) for m in self.materials()), np.zeros(self.n_nodes))

    def node_in(self, name) -> np.ndarray:
        return self.vol_by_material(name) > 0.0

    def edge_arrays(self):
        """(edges (E,2), length (E,), orient (E,) 0 = x-edge, 1 = y-edge). x-edges first, i-major."""
        nx, ny = self.nx, self.ny
        idx = np.arange(nx * ny, dtype=np.int64).reshape(nx, ny)
        ex = np.c_[idx[:-1, :].ravel(), idx[1:, :].ravel()]
        ey = np.c_[idx[:, :-1].ravel(), idx[:, 1:].ravel()]
        lx = np.repeat(self.hx, ny)
        ly = np.tile(self.hy, nx)
        orient = np.r_[np.zeros(len(ex), int), np.ones(len(ey), int)]
        return np.r_[ex, ey], np.r_[lx, ly], orient

    def half_face_geom(self, name) -> np.ndarray:
        """Geometric coupling (E,) from cells of material ``name``: each cell adds (half its side)/(edge length)
        to the four edges along its sides."""
        mask = self.cell_mask(name).astype(float)
        hx, hy = self.hx, self.hy
        nx, ny = self.nx, self.ny
        gx = np.zeros((nx - 1, ny))          # x-edge (i, j)-(i+1, j)
        w = mask * (hy[None, :] / 2.0) / hx[:, None]
        gx[:, :-1] += w                      # cell (i, j) lies above edge row j
        gx[:, 1:] += w                       # and below edge row j+1
        gy = np.zeros((nx, ny - 1))          # y-edge (i, j)-(i, j+1)
        w = mask * (hx[:, None] / 2.0) / hy[None, :]
        gy[:-1, :] += w
        gy[1:, :] += w
        return np.r_[gx.ravel(), gy.ravel()]

    def graph(self) -> Graph2D:
        edges, length, _ = self.edge_arrays()
        geom = {m: self.half_face_geom(m) for m in self.materials()}
        vol = {m: self.vol_by_material(m) for m in self.materials()}
        keep = sum(geom.values(), np.zeros(len(length))) > 0.0
        return Graph2D(self.coords(), edges[keep], length[keep], {m: g[keep] for m, g in geom.items()}, vol)

    def couple(self, eps_by_material: dict, face_rule: str = "arithmetic") -> np.ndarray:
        """Electrostatic edge coupling (F/cm) on all edges (E,), half-face rule. ``face_rule="harmonic"`` exists
        only to show in tests that it is wrong: an edge with two half-faces of different permittivity then gets
        eps_h = w / sum(w_m / eps_m) on the whole face w."""
        geoms = {m: self.half_face_geom(m) for m in self.materials()}
        if face_rule == "arithmetic":
            return sum((eps_by_material[m] * g for m, g in geoms.items()), np.zeros(self.edge_arrays()[1].size))
        if face_rule != "harmonic":
            raise RefusalError(f"unknown face_rule {face_rule!r}")
        w = sum(geoms.values())
        inv = sum((np.where(g > 0, g / eps_by_material[m], 0.0) for m, g in geoms.items()), np.zeros(w.size))
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(w > 0, w * w / inv, 0.0)

    def interface_length(self, m1, m2) -> np.ndarray:
        """Per node (N,), half the length of the m1|m2 interface segments touching the node (cm). Interfaces lie
        on mesh lines by construction; used to place a sheet charge (Q_f) at interface nodes."""
        A, B = self.cell_mask(m1), self.cell_mask(m2)
        L = np.zeros(self.shape)
        # horizontal interface segments (on y-line j, between cells (i, j-1) and (i, j)): length hx_i
        seg = (A[:, :-1] & B[:, 1:]) | (B[:, :-1] & A[:, 1:])          # (nx-1, ny-2), on line j = 1..ny-2
        s = np.where(seg, self.hx[:, None] / 2.0, 0.0)
        L[:-1, 1:-1] += s
        L[1:, 1:-1] += s
        seg = (A[:-1, :] & B[1:, :]) | (B[:-1, :] & A[1:, :])          # vertical, on x-line i = 1..nx-2
        s = np.where(seg, self.hy[None, :] / 2.0, 0.0)
        L[1:-1, :-1] += s
        L[1:-1, 1:] += s
        return L.ravel()

    # ---- node selection -------------------------------------------------------------------------------------
    def nodes_where(self, x=None, y=None, xlo=-np.inf, xhi=np.inf, ylo=-np.inf, yhi=np.inf, tol=1e-12):
        """Flat indices of nodes on the line x = const (or y = const), within [xlo, xhi] x [ylo, yhi].
        Refuses a line value that is not a mesh line (contacts and interfaces must lie on lines)."""
        P = self.coords()
        sel = np.ones(self.n_nodes, bool)
        scale = max(np.ptp(self.x), np.ptp(self.y))
        t = tol * scale
        if x is not None:
            if np.min(np.abs(self.x - x)) > t:
                raise RefusalError(f"x = {x} is not a mesh line")
            sel &= np.abs(P[:, 0] - x) <= t
        if y is not None:
            if np.min(np.abs(self.y - y)) > t:
                raise RefusalError(f"y = {y} is not a mesh line")
            sel &= np.abs(P[:, 1] - y) <= t
        sel &= (P[:, 0] >= xlo - t) & (P[:, 0] <= xhi + t) & (P[:, 1] >= ylo - t) & (P[:, 1] <= yhi + t)
        return np.nonzero(sel)[0]

    def node_field(self, f) -> np.ndarray:
        """Evaluate f(x, y) (vectorised, cm) at every node, shape (nx, ny)."""
        X, Y = np.meshgrid(self.x, self.y, indexing="ij")
        return np.asarray(f(X, Y), dtype=float) * np.ones(self.shape)

    def split_triangles(self, diag="/"):
        """Right-triangle split of every non-void cell (what DEVSIM create_2d_mesh does). Returns (coords, tris)."""
        idx = np.arange(self.n_nodes, dtype=np.int64).reshape(self.shape)
        keep = (self.material != None).ravel()  # noqa: E711
        a, b = idx[:-1, :-1].ravel()[keep], idx[1:, :-1].ravel()[keep]
        c, d = idx[1:, 1:].ravel()[keep], idx[:-1, 1:].ravel()[keep]
        if diag == "/":
            tris = np.r_[np.c_[a, b, c], np.c_[a, c, d]]
        else:
            tris = np.r_[np.c_[a, b, d], np.c_[b, c, d]]
        return self.coords(), tris


# ---- triangle graph (circumcentric box method) ----------------------------------------------------------------
def graph_from_triangles(coords, tris, material="Si", absolute=False) -> Graph2D:
    """Box-method graph of a triangle mesh. Each triangle adds 0.5 cot(opposite angle) to each edge's coupling and
    coupling * L^2 / 4 to each end node's area (circumcentric dual; signed, so non-Delaunay meshes show negative
    couplings). ``absolute=True`` mimics DEVSIM's default 'unsigned' mode (abs per triangle), for diagnostics only."""
    P = np.asarray(coords, float)
    T = np.asarray(tris, dtype=np.int64)
    N = len(P)
    edges, couples = [], []
    vol = np.zeros(N)
    for k in range(3):
        i, j, o = T[:, (k + 1) % 3], T[:, (k + 2) % 3], T[:, k]
        a = P[i] - P[o]
        b = P[j] - P[o]
        cross = np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
        if np.any(cross <= 0):
            raise RefusalError("degenerate triangle (zero area)")
        w = 0.5 * (a * b).sum(1) / cross
        if absolute:
            w = np.abs(w)
        L2 = ((P[i] - P[j]) ** 2).sum(1)
        np.add.at(vol, i, w * L2 / 4.0)
        np.add.at(vol, j, w * L2 / 4.0)
        edges.append(np.c_[np.minimum(i, j), np.maximum(i, j)])
        couples.append(w)
    E = np.vstack(edges)
    C = np.concatenate(couples)
    key = E[:, 0] * N + E[:, 1]                       # int64: no overflow (mesh pitfall 8)
    u, inv = np.unique(key, return_inverse=True)
    Cs = np.bincount(inv, weights=C)
    Eu = np.c_[u // N, u % N].astype(np.int64)
    length = np.hypot(*(P[Eu[:, 0]] - P[Eu[:, 1]]).T)
    return Graph2D(P, Eu, length, {material: Cs}, {material: vol})


def triangle_area(coords, tris) -> float:
    P = np.asarray(coords, float)
    T = np.asarray(tris, dtype=np.int64)
    a, b, c = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
    return float(0.5 * np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])).sum())


# ---- mesh check (refuse on failure; mesh-report sec. 7 check.py) ------------------------------------------------
def check_graph(graph: Graph2D, device_area: float, zero_tol=1e-12) -> dict:
    """Refuse a mesh whose node areas do not sum to the device area (1e-12 relative) or that has a non-positive
    coupling (couplings within ``zero_tol`` of the largest are treated as exact zeros, e.g. the diagonals of a
    right-triangle split, and are allowed). Returns diagnostics."""
    vol = graph.total_vol()
    rel = abs(vol.sum() - device_area) / device_area
    if not rel <= 1e-12:
        raise RefusalError(f"node areas sum to {vol.sum():.15e} cm^2, device area {device_area:.15e} (rel {rel:.2e})")
    if np.any(vol < 0):
        raise RefusalError(f"{int((vol < 0).sum())} nodes with negative control area (non-Delaunay mesh)")
    tot = sum(graph.geom.values(), np.zeros(len(graph.length)))
    big = np.max(np.abs(tot))
    neg = tot < -zero_tol * big
    if np.any(neg):
        raise RefusalError(f"{int(neg.sum())} negative edge couplings (obtuse/non-Delaunay triangles); "
                           "absolute-value couplings would add fake charge (mesh-report sec. 4)")
    return {"area_rel_err": rel, "n_zero_couplings": int((np.abs(tot) <= zero_tol * big).sum()),
            "min_coupling": float(tot[np.abs(tot) > zero_tol * big].min())}


def check_mesh(mesh: Mesh2D, r_max=None, forced_x=(), forced_y=(), min_neighbour_ratio=1e-3) -> dict:
    """Tensor-mesh check: areas sum to the non-void area, every used coupling positive, optional growth-ratio cap,
    no sliver cells (each cell >= ``min_neighbour_ratio`` of its neighbour), forced lines (interfaces, contact
    ends, mask edge) on mesh lines. Material interfaces lie on lines by construction of a per-cell material map."""
    area = float(np.sum(np.where(mesh.material != None, np.outer(mesh.hx, mesh.hy), 0.0)))  # noqa: E711
    diag = check_graph(mesh.graph(), area)
    for name, h in (("x", mesh.hx), ("y", mesh.hy)):
        if h.size > 1:
            r = np.maximum(h[1:] / h[:-1], h[:-1] / h[1:])
            if np.any(1.0 / r < min_neighbour_ratio):
                raise RefusalError(f"sliver cell along {name}: neighbour ratio {r.max():.3g}")
            if r_max is not None and np.any(r > r_max + 1e-9):
                raise RefusalError(f"growth ratio along {name} {r.max():.4g} > r_max {r_max}")
    for name, lines, forced in (("x", mesh.x, forced_x), ("y", mesh.y, forced_y)):
        for f in forced:
            if np.min(np.abs(lines - f)) > 1e-12 * max(np.ptp(lines), 1e-30):
                raise RefusalError(f"forced {name} line {f} is not a mesh line")
    return diag


# ---- graded line rule (mesh-report sec. 7; reference research/1219/mesh/scripts/meshgen.py) -----------------------
def place_lines(s0, s1, h_of_s, forced=(), r_max=1.25, nsamp=20001) -> np.ndarray:
    """Mesh lines on [s0, s1] with spacing about h(s). (1) Lipschitz-smooth h so neighbouring cells differ by at
    most about r_max: h_s(s) = min_s' [h(s') + (r_max - 1)|s - s'|]. (2) Between consecutive forced lines place
    ceil(int ds/h_s) cells by equidistribution, so no sliver cells appear next to a forced line (pitfall 1)."""
    if not s1 > s0:
        raise RefusalError("place_lines needs s1 > s0")
    s = np.linspace(s0, s1, nsamp)
    h = np.maximum(np.asarray(h_of_s(s), float) * np.ones_like(s), 1e-12)
    k = r_max - 1.0
    hs = h.copy()
    for i in range(1, nsamp):
        hs[i] = min(hs[i], hs[i - 1] + k * (s[i] - s[i - 1]))
    for i in range(nsamp - 2, -1, -1):
        hs[i] = min(hs[i], hs[i + 1] + k * (s[i + 1] - s[i]))
    dens = np.r_[0, np.cumsum(0.5 * (1 / hs[1:] + 1 / hs[:-1]) * np.diff(s))]
    f = np.unique(np.clip(np.r_[list(forced), s0, s1], s0, s1))
    out = [f[0]]
    for a, b in zip(f[:-1], f[1:]):
        da, db = np.interp([a, b], s, dens)
        n = max(int(np.ceil(db - da - 1e-9)), 1)
        lv = np.linspace(da, db, n + 1)[1:]
        out.extend(np.interp(lv, dens, s)[:-1])
        out.append(b)
    return np.array(out)


def rule_spacing(axis_s, other_s, total_doping, along, beta=0.25, alpha=1e9, h_max=np.inf, eps=None, Vt=None,
                 q=None, ni=1e10, nsamp=8001):
    """Spacing function h(s) along one axis: min over the other axis of min(beta N/|dN/ds|, alpha L_D(N), h_max),
    N = |total doping| + 2 n_i (TOTAL doping N_D + N_A: the net-doping potential explodes at the junction, pitfall 2).
    ``total_doping(x, y)`` vectorised in cm; ``along`` is "x" or "y". eps (F/cm), Vt (V), q (C) are needed only for
    the Debye term (alpha < 1e9)."""
    lo, hi = min(axis_s), max(axis_s)
    sf = np.linspace(lo, hi, nsamp)
    S, O = np.meshgrid(sf, np.asarray(other_s, float), indexing="ij")
    C = total_doping(S, O) if along == "x" else total_doping(O, S)
    N = np.abs(C) + 2 * ni
    g = np.abs(np.gradient(N, sf, axis=0)) + 1e-300
    with np.errstate(over="ignore", divide="ignore"):
        hf = beta * N / g
        if alpha < 1e9:
            hf = np.minimum(hf, alpha * np.sqrt(eps * Vt / (q * N)))
        hf = np.minimum(hf.min(axis=1), h_max)
    return lambda s: np.interp(s, sf, hf)


def graded_lines(s0, s1, other_s, total_doping, along, forced=(), beta=0.25, h_max=None, r_max=1.25, eps=None,
                 Vt=None, q=None, ni=1e10):
    """Lines for one axis by the code-ready rule: h = min(h_max, beta N/|dN/ds|), h_max = min(user value,
    0.25 L_D(N_min)) when eps, Vt, q are given; smoothed to r_max; forced lines kept."""
    cap = np.inf if h_max is None else float(h_max)
    if eps is not None:
        S, O = np.meshgrid(np.linspace(s0, s1, 401), np.asarray(other_s, float), indexing="ij")
        C = total_doping(S, O) if along == "x" else total_doping(O, S)
        Nmin = float(np.min(np.abs(C))) + 2 * ni
        cap = min(cap, 0.25 * np.sqrt(eps * Vt / (q * Nmin)))
    h = rule_spacing((s0, s1), other_s, total_doping, along, beta=beta, h_max=cap, ni=ni)
    return place_lines(s0, s1, h, forced, r_max=r_max)
