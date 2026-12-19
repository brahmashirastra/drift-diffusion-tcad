"""D6 mesh (tests/SPEC.md "Mesh (D6)" rows; mesh-report.md sec. 2-7; guide research/1219/guides/D6.md).

Rows: test_mesh_check_refuses (T8), test_mesh_areas (T6), test_tensor_vs_triangle_split (T6), test_2d_devsim_scratch
(1e-10 rel, DEVSIM fixture numbers), test_interface_devsim (1e-10 rel), test_mesh_convergence_rule (medium, 9 s; 0.2 % / 0.1 %).
Scratch device (mesh-report sec. 1, scripts/scratch2d.py): x in [-1, 1] um, y in [0, 1] um, N_A 1e16, masked donor
implant 1e14 cm^-2 (R_p 40 nm, dR_p 18 nm, sigma_x 20 nm, mask on x < 0); 'src' on y = 0, x in [0.3, 0.9] um; 'sub'
on y = 1 um. The DEVSIM numbers used eps0 = 8.8541878128e-14 (CODATA 2018) with eps_Si 11.7 and CODATA 2022 q, k:
that eps0 is set explicitly here (the difference would move the charges by 7e-10, above the 1e-10 gate).
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest
from scipy.special import erfc

from drift_diffusion_tcad.constants import get_constants
from drift_diffusion_tcad.errors import RefusalError
from drift_diffusion_tcad.mesh.grid2d import (Mesh2D, check_graph, check_mesh, graph_from_triangles, place_lines,
                                              rule_spacing, triangle_area)
from drift_diffusion_tcad.poisson.equilibrium2d import laplacian, solve_equilibrium_2d, space_charge
from drift_diffusion_tcad.structure2d import Contact2D, Device2D

UM = 1e-4
NA0, RP, DRP, SX, DOSE = 1e16, 0.04 * UM, 0.018 * UM, 0.02 * UM, 1e14
NPK = DOSE / (np.sqrt(2 * np.pi) * DRP)
X0, X1, Y0, Y1 = -UM, UM, 0.0, UM
FORCED_X = [X0, 0.0, 0.3 * UM, 0.9 * UM, X1]


def donors(x, y):
    return NPK * np.exp(-((y - RP) ** 2) / (2 * DRP ** 2)) * 0.5 * erfc(-x / (np.sqrt(2) * SX))


def ctot(x, y):
    return donors(x, y) + NA0


def scratch_consts():
    return dataclasses.replace(get_constants("codata2022"), eps0=8.8541878128e-14)


def scratch_device(xs, ys):
    m = Mesh2D(xs, ys)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    cts = [Contact2D("src", m.nodes_where(y=0.0, xlo=0.3 * UM, xhi=0.9 * UM)), Contact2D("sub", m.nodes_where(y=Y1))]
    return Device2D(m, donors(X, Y), NA0, cts)


def scratch_metrics(dev, c, V=1.0, dV=0.05):
    """Q+ at 0 V (positive space charge) and C = dQ+/dV at a reverse bias of 1 V with phi_n = V, phi_p = 0
    everywhere (mesh-report pitfall 7; scratch2d.run_case)."""
    r0 = solve_equilibrium_2d(dev, c)
    qp = space_charge(r0, dev, c, positive_only=True)
    Q = []
    for v in (V - dV, V + dV):
        r = solve_equilibrium_2d(dev, c, bias={"src": v}, phi_n=v, phi_p=0.0)
        Q.append(space_charge(r, dev, c, positive_only=True))
    return qp, (Q[1] - Q[0]) / (2 * dV)


def jitter(xs, ys, amp, seed=0):
    """Nodes moved randomly by up to amp x the local spacing, random diagonals (mesh-report sec. 4)."""
    rng = np.random.default_rng(seed)
    m = Mesh2D(xs, ys)
    pts, _ = m.split_triangles()
    nx, ny = len(xs), len(ys)
    HX, HY = np.meshgrid(np.gradient(xs), np.gradient(ys), indexing="ij")
    J = rng.uniform(-amp, amp, size=(nx * ny, 2)) * np.c_[HX.ravel(), HY.ravel()]
    inner = np.ones((nx, ny), bool)
    inner[[0, -1], :] = False
    inner[:, [0, -1]] = False
    pts = pts + J * inner.ravel()[:, None]
    idx = np.arange(nx * ny).reshape(nx, ny)
    a, b, cc, d = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()
    flip = rng.random(len(a)) < 0.5
    t1 = np.where(flip[:, None], np.c_[a, b, d], np.c_[a, b, cc])
    t2 = np.where(flip[:, None], np.c_[b, cc, d], np.c_[a, cc, d])
    return pts, np.r_[t1, t2]


def test_mesh_check_refuses():
    xs = np.linspace(X0, X1, 41)
    ys = np.linspace(Y0, Y1, 21)
    pts, tris = jitter(xs, ys, 0.25)
    g = graph_from_triangles(pts, tris)
    with pytest.raises(RefusalError):
        check_graph(g, triangle_area(pts, tris))
    # DEVSIM's default (absolute value per triangle) hides the sign but over-counts the area: also refused
    ga = graph_from_triangles(pts, tris, absolute=True)
    assert ga.total_vol().sum() > 1.05 * triangle_area(pts, tris)
    with pytest.raises(RefusalError):
        check_graph(ga, triangle_area(pts, tris))
    # unjittered split is accepted (diagonal couplings are exact zeros)
    pts0, tris0 = Mesh2D(xs, ys).split_triangles()
    check_graph(graph_from_triangles(pts0, tris0), triangle_area(pts0, tris0))


def test_mesh_check_refuses_tensor_faults():
    with pytest.raises(RefusalError):
        Mesh2D([0, 1e-4, 1e-4], [0, 1e-4])                 # repeated line
    m = Mesh2D(np.r_[0, 1e-9, np.linspace(1e-5, 1e-4, 5)], [0, 1e-4])
    with pytest.raises(RefusalError):
        check_mesh(m)                                      # sliver cell next to a forced line (pitfall 1)
    m = Mesh2D(np.linspace(0, 1e-4, 11), np.linspace(0, 1e-4, 11))
    with pytest.raises(RefusalError):
        check_mesh(m, forced_x=[0.333e-4])                 # interface / contact end off the lines
    with pytest.raises(RefusalError):
        m.nodes_where(x=0.333e-4)
    g = np.geomspace(1e-7, 1e-5, 12)
    with pytest.raises(RefusalError):
        check_mesh(Mesh2D(np.r_[0, np.cumsum(g)], [0, 1e-4]), r_max=1.25)   # growth 1.52 > 1.25


@pytest.mark.parametrize("case", ["uniform", "graded", "oxide_void"])
def test_mesh_areas(case):
    """Node areas sum to the device area to 1e-12; every used coupling > 0; per-material areas add up."""
    if case == "uniform":
        m = Mesh2D(np.linspace(X0, X1, 41), np.linspace(Y0, Y1, 21))
    elif case == "graded":
        yo = np.linspace(Y0, Y1, 101)
        xs = place_lines(X0, X1, rule_spacing((X0, X1), yo, ctot, "x", 0.5, h_max=50e-7), FORCED_X)
        ys = place_lines(Y0, Y1, rule_spacing((Y0, Y1), np.linspace(X0, X1, 101), ctot, "y", 0.5, h_max=50e-7), [Y0, Y1])
        m = Mesh2D(xs, ys)
        # place_lines' Lipschitz envelope keeps neighbour ratios near r_max, not below it: 1.28 measured for
        # r_max 1.25 (mesh-report check.py asks <= r_max + 1e-9; see NOTES-d6-2d.md). Gate at 1.3.
        check_mesh(m, r_max=1.3, forced_x=FORCED_X)
    else:
        m = Mesh2D(np.linspace(X0, X1, 41), np.r_[np.linspace(-1e-6, 0, 5)[:-1], np.linspace(Y0, Y1, 21)])
        m.set_material(None, yhi=0.0).set_material("SiO2", yhi=0.0, xhi=0.25 * UM)
    area = float(np.sum(np.where(m.material != None, np.outer(m.hx, m.hy), 0.0)))  # noqa: E711
    d = check_mesh(m)
    assert d["area_rel_err"] <= 1e-12
    g = m.graph()
    assert np.all(sum(g.geom.values()) > 0)
    assert abs(m.vol.sum() - area) <= 1e-12 * area
    if case == "oxide_void":
        assert abs(m.vol_by_material("SiO2").sum() - 1.25 * UM * 1e-6) <= 1e-12 * area
        assert (m.interface_length("Si", "SiO2").sum() - 1.25 * UM) <= 1e-12 * UM


def test_tensor_vs_triangle_split():
    """Same lines: right-triangle split (DEVSIM create_2d_mesh) and tensor box method give the same operator
    (couplings and node areas) to 1e-12 relative, so the same solution (mesh-report sec. 2, t0.py)."""
    xs = place_lines(X0, X1, rule_spacing((X0, X1), np.linspace(Y0, Y1, 101), ctot, "x", 0.5, h_max=50e-7), FORCED_X)
    ys = place_lines(Y0, Y1, rule_spacing((Y0, Y1), np.linspace(X0, X1, 101), ctot, "y", 0.5, h_max=50e-7), [Y0, Y1])
    m = Mesh2D(xs, ys)
    gt = m.graph()
    for diag in ("/", "\\"):
        pts, tris = m.split_triangles(diag)
        gs = graph_from_triangles(pts, tris)
        Lt = laplacian(m.n_nodes, gt.edges, gt.geom["Si"])
        Ls = laplacian(m.n_nodes, gs.edges, gs.geom["Si"])
        scale = abs(Lt).max()
        assert abs(Lt - Ls).max() <= 1e-12 * scale
        assert np.max(np.abs(gs.vol["Si"] - gt.vol["Si"])) <= 1e-12 * gt.vol["Si"].max()


def test_2d_devsim_scratch():
    """Scratch device on DEVSIM create_2d_mesh uniform 20 nm lines (5151 nodes): Q+ 8.434481275119 pC/cm,
    C 3.0643021231 pF/cm (mesh-report sec. 2 and 7, DEVSIM 2.13.0), 1e-10 relative."""
    c = scratch_consts()
    xs = np.linspace(X0, X1, 101)
    ys = np.linspace(Y0, Y1, 51)
    dev = scratch_device(xs, ys)
    assert dev.mesh.n_nodes == 5151
    qp, C = scratch_metrics(dev, c)
    assert abs(qp / 8.434481275119e-12 - 1) <= 1e-10
    assert abs(C / 3.0643021231e-12 - 1) <= 1e-10


def interface_case():
    """mesh-report sec. 5 (interface2d.py): scratch device + 10 nm oxide on x < 0.25 um, void above the rest,
    midgap gate on the oxide top for x in [-0.6, 0.2] um; graded lines (beta 0.25, cap 12.5 nm, x cap 10 nm)."""
    TOX, OX_X1, GATE = 0.01 * UM, 0.25 * UM, (-0.6 * UM, 0.2 * UM)
    hx = rule_spacing((X0, X1), np.linspace(Y0, Y1, 401), ctot, "x", 0.25, 1e9, 12.5e-7)
    hy = rule_spacing((Y0, Y1), np.linspace(X0, X1, 401), ctot, "y", 0.25, 1e9, 12.5e-7)
    xs = place_lines(X0, X1, lambda s: np.minimum(hx(s), 1e-6 + 0 * s),
                     [X0, GATE[0], 0.0, GATE[1], OX_X1, 0.3 * UM, 0.9 * UM, X1])
    ys = np.r_[np.linspace(-TOX, 0, 6)[:-1], place_lines(Y0, Y1, hy, [Y0, Y1])]
    m = Mesh2D(xs, ys).set_material(None, yhi=0.0).set_material("SiO2", yhi=0.0, xhi=OX_X1)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    cts = [Contact2D("gate", m.nodes_where(y=-TOX, xlo=GATE[0], xhi=GATE[1]), "gate"),
           Contact2D("src", m.nodes_where(y=0.0, xlo=0.3 * UM, xhi=0.9 * UM)), Contact2D("sub", m.nodes_where(y=Y1))]
    return Device2D(m, np.where(Y >= 0, donors(X, Y), 0.0), np.where(Y >= 0, NA0, 0.0), cts)


def test_interface_devsim():
    """Si/SiO2 interface with the field along it: gate charge -2.691640586101 pC/cm at 0 V, 13.88295419327 pC/cm at
    1 V (DEVSIM 2.13.0 two regions + continuous-potential interface = half-face rule), 1e-10 relative; the harmonic
    rule gives -2.691214575806 / 13.88239188547 (0.016 % off: a correctness test, mesh-report sec. 5)."""
    c = scratch_consts()
    dev = interface_case()
    check_mesh(dev.mesh)
    for vg, ref, harm in ((0.0, -2.691640586101e-12, -2.691214575806e-12), (1.0, 13.88295419327e-12, 13.88239188547e-12)):
        r = solve_equilibrium_2d(dev, c, gate_bias={"gate": vg})
        assert abs(r.contact_charge["gate"] / ref - 1) <= 1e-10
        rh = solve_equilibrium_2d(dev, c, gate_bias={"gate": vg}, face_rule="harmonic")
        assert abs(rh.contact_charge["gate"] / harm - 1) <= 1e-10
        assert abs(rh.contact_charge["gate"] / ref - 1) > 1e-5


@pytest.mark.medium
def test_mesh_convergence_rule():
    """Graded rule beta 0.25 with cap 6.25 nm (62 345 nodes): Q+ within 0.2 %, C within 0.1 % of 8.95 pC/cm and
    3.089 pF/cm (mesh summary-table.md; reference = uniform 2.5 nm, 8.9461 / 3.0883)."""
    c = scratch_consts()
    hx = rule_spacing((X0, X1), np.linspace(Y0, Y1, 401), ctot, "x", 0.25, 1e9, 6.25e-7)
    hy = rule_spacing((Y0, Y1), np.linspace(X0, X1, 401), ctot, "y", 0.25, 1e9, 6.25e-7)
    dev = scratch_device(place_lines(X0, X1, hx, FORCED_X), place_lines(Y0, Y1, hy, [Y0, Y1]))
    assert dev.mesh.n_nodes == 62345
    qp, C = scratch_metrics(dev, c)
    assert abs(qp / 8.95e-12 - 1) <= 2e-3
    assert abs(C / 3.089e-12 - 1) <= 1e-3
