"""D6 2D equilibrium Poisson (tests/SPEC.md sec. D6, test_poisson2d.py rows; guide research/1219/guides/D6.md).

Rows: test_2d_equals_1d (T6, 1e-12 V), test_mms_poisson2d_interface (T7, LS order >= 1.9), test_harmonic_rule_rejected
(T8), test_parallel_dielectric (T6, 1e-12), test_gauss_law_2d (T6, 1e-12), test_2d_devsim_parity (1e-10 V, fixture).
Extra (golden G6, research/1219/golden/out/g6_*): DEVSIM y-uniform profile on G2's sinh nodes, lateral two-gate strip
(m = 1 exact parity; order 2 under gate 2 and >= 0.9 at the gap centre, verify list A).
Expectations come from DEVSIM 2.13.0 runs, closed forms, or an independent 1D solver written in this file; never from
this code's own output.
"""
from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from tolerance import assert_T2, ls_order

from drift_diffusion_tcad.constants import get_constants
from drift_diffusion_tcad.mesh.grid2d import Mesh2D
from drift_diffusion_tcad.poisson.equilibrium2d import laplacian, solve_equilibrium_2d
from drift_diffusion_tcad.structure2d import Contact2D, Device2D

DATA = Path(__file__).parent / "data" / "devsim"
UM = 1e-4


def parity_117():
    """DEVSIM simple_physics q, k, eps0 with eps_Si overridden to 11.7 (the D6 guide's DEVSIM runs)."""
    return dataclasses.replace(get_constants("devsim_parity"), eps_si=11.7)


def load_fixture(name):
    d = json.loads((DATA / name).read_text())
    return d, np.array(d["x"]), np.array(d["y"]), np.array(d["net_doping"]), np.array(d["psi"])


def fixture_device(name):
    d, xs, ys, N, psi = load_fixture(name)
    m = Mesh2D(xs, ys)
    cts = []
    for cname, spec in d["contacts"].items():
        x = xs[0] if spec.get("x") == "xmin" else xs[-1] if spec.get("x") == "xmax" else spec["x"]
        cts.append(Contact2D(cname, m.nodes_where(x=x, ylo=spec.get("ylo", -np.inf), yhi=spec.get("yhi", np.inf))))
    return d, Device2D(m, np.maximum(N, 0.0), np.maximum(-N, 0.0), cts), psi


def solve_1d_reference(x, C, consts, tol=1e-14):
    """Independent 1D box-method equilibrium Poisson (tridiagonal Newton; ohmic ends), for test_2d_equals_1d."""
    Vt, ni, q, eps = consts.Vt, consts.ni, consts.q, consts.eps_si_abs
    h = np.diff(x)
    vol = np.r_[h[0] / 2, (h[:-1] + h[1:]) / 2, h[-1] / 2]
    psi = Vt * np.arcsinh(C / (2 * ni))
    for _ in range(100):
        n, p = ni * np.exp(psi / Vt), ni * np.exp(-psi / Vt)
        F = np.zeros_like(psi)
        flux = eps * np.diff(psi) / h
        F[:-1] += flux
        F[1:] -= flux
        F += q * (p - n + C) * vol
        g = eps / h
        main = np.zeros_like(psi)
        main[:-1] -= g
        main[1:] -= g
        main -= q * (n + p) * vol / Vt
        J = sp.diags([g, main, g], [-1, 0, 1]).tolil()
        F[0] = F[-1] = 0.0
        J[0, :] = 0
        J[-1, :] = 0
        J[0, 0] = J[-1, -1] = 1.0
        d = spla.spsolve(J.tocsc(), -F)
        psi += d
        if np.max(np.abs(d)) < tol:
            return psi
    raise AssertionError("1D reference did not converge")


# ---------------------------------------------------------------------------------------------- 1D = 2D
def test_2d_equals_1d():
    """y-uniform 1e16/1e17 junction, DEVSIM's 269 x nodes x 11 y lines: psi2D(x, y) = psi1D(x) to 1e-12 V."""
    c = parity_117()
    d, dev, _ = fixture_device("d6_uniform_2959.json")
    r = solve_equilibrium_2d(dev, c)
    psi1 = solve_1d_reference(dev.mesh.x, dev.net[:, 0], c)
    assert dev.mesh.shape == (269, 11)
    assert np.max(np.abs(r.psi - psi1[:, None])) <= 1e-12
    assert np.max(np.ptp(r.psi, axis=1)) <= 1e-12          # no variation along y
    # V_bi = U_T ln(N_A N_D / n_i^2) (neutral ends)
    vbi = r.psi[-1, 0] - r.psi[0, 0]
    assert abs(vbi - c.Vt * math.log(1e16 * 1e17 / c.ni ** 2)) <= 1e-9


def test_2d_equals_1d_devsim_golden():
    """G6 uniform (codata): DEVSIM 2D row y = 0 on G2's 405 sinh nodes x 11 lines; 1e-12 V (printed 13 digits)."""
    c = get_constants("codata2022")
    fx = json.loads((DATA / "g6_uniform_profile_y0.json").read_text())
    half, M, hmin = 2 * UM, 405, 2e-7
    k = 1.0
    for _ in range(300):
        k = math.asinh(half * k * (2.0 / 135) / hmin)
    xs = half * np.sinh(k * np.linspace(-1, 1, M + 1)) / math.sinh(k)
    xs[0], xs[-1] = -half, half
    assert np.max(np.abs(xs - fx["x_printed"])) <= 1e-12 * half
    m = Mesh2D(xs, np.linspace(0, 1 * UM, 11))
    C = np.where(xs < 0, -1e16, 1e17)[:, None] * np.ones(m.shape)
    dev = Device2D(m, np.maximum(C, 0), np.maximum(-C, 0),
                   [Contact2D("left", m.nodes_where(x=xs[0])), Contact2D("right", m.nodes_where(x=xs[-1]))])
    r = solve_equilibrium_2d(dev, c)
    assert np.max(np.abs(r.psi[:, 0] - fx["psi_y0"])) <= 1e-12
    assert np.max(np.ptp(r.psi, axis=1)) <= 1e-13


# ---------------------------------------------------------------------------------------------- MMS
def _mms_errors(n, face_rule):
    """Linear Poisson div(eps grad psi) + s = 0 on [0, L]^2, eps 3.9 (y < L/2) / 11.7 (y > L/2), interface on a
    mesh line. Exact psi = sin(pi x/L) f_k(y), f_k = 1 + g/e_k + g^2, g = (y - L/2)/L: psi and eps dpsi/dy are
    continuous, eps dpsi/dx jumps (lateral flux along the interface). Dirichlet on the boundary."""
    L, e0 = 1e-4, 8.8541878188e-14
    er = {"SiO2": 3.9, "Si": 11.7}
    xs = np.linspace(0, L, n + 1)
    m = Mesh2D(xs, xs).set_material("SiO2", yhi=L / 2)

    def exact(X, Y, mat):
        g = (Y - L / 2) / L
        return np.sin(np.pi * X / L) * (1 + g / er[mat] + g * g)

    def source(X, Y, mat):
        g = (Y - L / 2) / L
        f = 1 + g / er[mat] + g * g
        return er[mat] * e0 * np.sin(np.pi * X / L) * ((np.pi / L) ** 2 * f - 2 / L ** 2)

    X, Y = np.meshgrid(xs, xs, indexing="ij")
    X, Y = X.ravel(), Y.ravel()
    ue = np.where(Y <= L / 2, exact(X, Y, "SiO2"), exact(X, Y, "Si"))
    b = sum(source(X, Y, k) * m.vol_by_material(k) for k in er)
    edges, _, _ = m.edge_arrays()
    A = laplacian(m.n_nodes, edges, m.couple({k: v * e0 for k, v in er.items()}, face_rule=face_rule))
    bnd = (X == 0) | (X == L) | (Y == 0) | (Y == L)
    fr = ~bnd
    u = ue.copy()
    u[fr] = spla.spsolve(A[fr][:, fr].tocsc(), -(b[fr] + A[fr][:, bnd] @ ue[bnd]))
    return L / n, float(np.max(np.abs(u - ue)))


def test_mms_poisson2d_interface():
    h, e = zip(*(_mms_errors(n, "arithmetic") for n in (16, 32, 64)))
    assert ls_order(h, e) >= 1.9


def test_harmonic_rule_rejected():
    """The harmonic face mean is first order on this mesh (order about 1.06): it fails the 1.9 gate, the half-face
    rule (the code's default) passes it."""
    h, e = zip(*(_mms_errors(n, "harmonic") for n in (16, 32, 64)))
    order = ls_order(h, e)
    assert order < 1.9
    assert 0.8 <= order <= 1.3


# ---------------------------------------------------------------------------------------------- parallel dielectric
@pytest.mark.parametrize("rows", [2, 4, 8, 16, 32])
def test_parallel_dielectric(rows):
    """SiO2 (3.9) under Si-as-dielectric (11.7), 1 V across x, field along the interface (two capacitors side by
    side): C = (eps_ox H + eps_si H)/L exactly, 1.380600e-12 F/cm with DEVSIM's eps0 8.85e-14 and H = L = 1 um."""
    c = parity_117()
    L = H = 1 * UM
    ys = np.r_[np.linspace(-H, 0, rows + 1), np.linspace(0, H, rows + 1)[1:]]
    m = Mesh2D(np.linspace(0, L, 7), ys).set_material("SiO2", yhi=0.0).set_material("Diel", ylo=0.0)
    dev = Device2D(m, 0.0, 0.0, [Contact2D("a", m.nodes_where(x=0.0), "gate"), Contact2D("b", m.nodes_where(x=L), "gate")],
                   semiconductor="none", eps_r={"Diel": c.eps_si})
    r = solve_equilibrium_2d(dev, c, gate_bias={"a": 1.0, "b": 0.0})
    exact = (c.eps_ox_abs * H + c.eps_si_abs * H) / L
    assert abs(r.contact_charge["a"] / exact - 1) <= 1e-12
    assert abs(r.contact_charge["b"] / exact + 1) <= 1e-12
    assert_T2(exact, "1.380600e-12")
    # the harmonic rule fails by -1/(4 rows) here (-6.25 % at 2 rows): the D6 guide's table
    rh = solve_equilibrium_2d(dev, c, gate_bias={"a": 1.0, "b": 0.0}, face_rule="harmonic")
    assert rh.contact_charge["a"] / exact - 1 < -0.1 / rows


# ---------------------------------------------------------------------------------------------- Gauss law
@pytest.mark.parametrize("name", ["d6_uniform_2959.json", "d6_masked_4355.json"])
def test_gauss_law_2d(name):
    """Sum of contact charges + space charge over all silicon nodes = 0 to 1e-12 of sum |rho A|."""
    c = parity_117()
    _, dev, _ = fixture_device(name)
    r = solve_equilibrium_2d(dev, c)
    vol = dev.mesh.vol_by_material("Si")
    rhoA = c.q * (r.p - r.n + dev.net).ravel() * vol
    total = sum(r.contact_charge.values()) + rhoA.sum()
    assert abs(total) <= 1e-12 * np.abs(rhoA).sum()


# ---------------------------------------------------------------------------------------------- DEVSIM parity
@pytest.mark.parametrize("name", ["d6_uniform_2959.json", "d6_masked_4355.json"])
def test_2d_devsim_parity(name):
    """DEVSIM 2.13.0 node potentials (2959- and 4355-node meshes) within 1e-10 V; contact charge of the masked
    case's source within 1e-9 relative (DEVSIM's own stopping point is about 3e-11 V, D6 guide sec. 5)."""
    c = parity_117()
    d, dev, psi_ref = fixture_device(name)
    assert d["n_nodes"] == dev.mesh.n_nodes
    assert abs(d["eps_abs_F_cm"] - c.eps_si_abs) <= 1e-15 * d["eps_abs_F_cm"]
    r = solve_equilibrium_2d(dev, c)
    assert np.max(np.abs(r.psi - psi_ref)) <= 1e-10
    if "src" in d["contact_charge"]:
        assert abs(r.contact_charge["src"] / d["contact_charge"]["src"] - 1) <= 1e-9


# ---------------------------------------------------------------------------------------------- G6 lateral strip
TOX = 10e-7


def _piecewise(segs):
    out = [segs[0][0] * UM]
    for a, b, h in segs:
        n = int(round((b - a) / h))
        out += [(a + (b - a) * i / n) * UM for i in range(1, n + 1)]
    return out


def _subdivide(xs, m):
    out = []
    for a, b in zip(xs[:-1], xs[1:]):
        out += [a + (b - a) * k / m for k in range(m)]
    return out + [xs[-1]]


def lateral_strip(m):
    """G6 lateral case (golden/g6_2d.py): SiO2 10 nm on p-Si 1e17 (1 um), gate 1 on [0, 0.95] um at flat band,
    gate 2 on [1.05, 2] um at flat band + 1 V, Neumann gap and sides, ohmic body; DEVSIM gate psi = bias."""
    c = get_constants("codata2022")
    xs = _subdivide(_piecewise([(0, 0.85, 0.05), (0.85, 0.9, 0.01), (0.9, 1.1, 0.005), (1.1, 1.15, 0.01),
                                (1.15, 2.0, 0.05)]), m)
    yox = _subdivide([-TOX + TOX / 4 * i for i in range(5)], m)
    yox[-1] = 0.0
    ysi = _subdivide(_piecewise([(0, 0.05, 0.005), (0.05, 0.2, 0.01), (0.2, 1.0, 0.05)]), m)
    mesh = Mesh2D(xs, yox + ysi[1:]).set_material("SiO2", yhi=0.0)
    psib = -c.Vt * math.asinh(1e17 / (2 * c.ni))
    cts = [Contact2D("g1", mesh.nodes_where(y=-TOX, xlo=0, xhi=0.95 * UM), "gate", phi_mi=-psib),
           Contact2D("g2", mesh.nodes_where(y=-TOX, xlo=1.05 * UM, xhi=2 * UM), "gate", phi_mi=-psib),
           Contact2D("body", mesh.nodes_where(y=1 * UM))]
    dev = Device2D(mesh, 0.0, 1e17, cts)
    r = solve_equilibrium_2d(dev, c, gate_bias={"g1": 0.0, "g2": 1.0})
    ix = {round(v / UM, 9): i for i, v in enumerate(mesh.x)}
    j0 = int(np.searchsorted(mesh.y, 0.0))
    h = 0.005 * UM / m
    out = {"Q_g1": r.contact_charge["g1"], "Q_g2": r.contact_charge["g2"],
           "psi_centre": r.psi[ix[1.0], j0] - psib,
           "Ex_centre": -(r.psi[ix[round(1 + h / UM, 9)], j0] - r.psi[ix[round(1 - h / UM, 9)], j0]) / (2 * h),
           "psi_g2": r.psi[ix[1.6], j0] - psib, "gauss_rel": r.gauss_residual / r.gauss_scale}
    return out


def test_2d_devsim_lateral_parity():
    """G6 lateral m = 1 (3570 Si nodes): DEVSIM gate-2 charge 1.3439711516338957e-11 C/cm, gate-1 charge
    -4.606785690028028e-16, psi_s at the gap centre 0.02479824027585731 V, under gate 2 0.5999729572545465 V
    (golden/out/g6_meta.json run m = 1)."""
    o = lateral_strip(1)
    assert abs(o["Q_g2"] / 1.3439711516338957e-11 - 1) <= 1e-10
    assert abs(o["Q_g1"] / -4.606785690028028e-16 - 1) <= 1e-6   # small difference of large fluxes
    assert abs(o["psi_centre"] - 0.02479824027585731) <= 1e-10
    assert abs(o["psi_g2"] - 0.5999729572545465) <= 1e-10
    assert abs(o["Ex_centre"] - -17176.955025983538) <= 1e-6 * 17177
    assert o["gauss_rel"] <= 1e-12


@pytest.mark.medium
def test_lateral_convergence_order():
    """Two-gate strip, meshes m = 1, 2, 4 (spacing ratio 2): order about 2 under gate 2 (away from the gate edges),
    at least 0.9 at the gap centre (gate-edge singularity, about 1.06 in DEVSIM; verify list A)."""
    res = [lateral_strip(m) for m in (1, 2, 4)]

    def order(key):
        f1, f2, f3 = (r[key] for r in res)
        return math.log((f2 - f1) / (f3 - f2)) / math.log(2)

    assert abs(order("psi_g2") - 2.0) <= 0.2
    assert order("psi_centre") >= 0.9
    # DEVSIM m = 2 and m = 4 values (g6_lateral_conv.csv) reproduced on the same meshes
    assert abs(res[1]["psi_centre"] - 2.353296822111e-02) <= 1e-12
    assert abs(res[2]["psi_g2"] - 6.001408921078e-01) <= 1e-12
    assert abs(res[2]["Q_g2"] / 1.341811484640e-11 - 1) <= 1e-10
