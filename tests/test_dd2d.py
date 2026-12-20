"""D6 2D drift-diffusion (dd/assemble2d.py, dd/solve2d.py): the 1D kernels on the 2D box-method graph.

Not SPEC rows yet (SPEC D6 covers equilibrium only); proposed additions, each with an outside expectation:
- test_dd2d_equals_1d: y-uniform extrusion of the D3 plan diode (800 sinh nodes x 3 lines, tau 1e-8, mu 400/200,
  codata): current per width = DEVSIM 2.13.0 extended-precision table of the D3 guide sec. 6 (T9a 1e-9), and = the
  1D solver to 1e-12.
- test_dd2d_devsim_parity: a true 2D diode (scratch device, masked n+ implant, 5151 nodes) against DEVSIM 2.13.0
  extended precision (validation/devsim/d6_dd2d_devsim.py): currents at 0.2-0.6 V within 1e-9 (T9a), node psi within
  1e-12 V and electrons within 1e-12 relative at 0.6 V.
- test_dd2d_kirchhoff: contact currents sum to zero; residual and minority forms agree where both are accurate.
- test_dd2d_gated_equilibrium: with oxide and a gate, zero bias reproduces the 2D equilibrium Poisson (1e-12 V) and
  zero current; test_dd2d_jacobian: Taylor ratios 4 (D1 checker) on a device with oxide, gate and interface nodes.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from scipy.special import erfc
from tolerance import assert_T9a_current

from drift_diffusion_tcad.constants import get_constants
from drift_diffusion_tcad.dd import constant_models, plan_diode
from drift_diffusion_tcad.dd.solve import solve_bias_1d
from drift_diffusion_tcad.dd.solve2d import build_system_2d, solve_bias_2d, sweep_2d
from drift_diffusion_tcad.kernels.jacobian_check import taylor_ratios
from drift_diffusion_tcad.mesh.grid2d import Mesh2D
from drift_diffusion_tcad.poisson.equilibrium2d import solve_equilibrium_2d
from drift_diffusion_tcad.structure2d import Contact2D, Device2D

DATA = Path(__file__).parent / "data" / "devsim"
UM = 1e-4
CODATA = get_constants("codata2022")
# D3 guide sec. 6 (DEVSIM 2.13.0 extended precision; tests/test_diode_ideality.py REF_D3)
REF_D3 = {0.1: 1.3879754395e-06, 0.2: 1.1887093596e-05, 0.3: 1.0470389102e-04, 0.4: 1.3303209014e-03,
          0.5: 3.3303092569e-02}


def extrude(dev1, W=0.5 * UM, ny=3):
    m = Mesh2D(dev1.mesh.x, np.linspace(0, W, ny))
    return Device2D(m, dev1.Nd[:, None], dev1.Na[:, None],
                    [Contact2D("anode", m.nodes_where(x=m.x[0])), Contact2D("cathode", m.nodes_where(x=m.x[-1]))])


@pytest.mark.medium
def test_dd2d_equals_1d():
    models = constant_models(1e-8)
    d1 = plan_diode(800, junction="face")
    W = 0.5 * UM
    d2 = extrude(d1, W)
    V = sorted(REF_D3)
    rs = sweep_2d(d2, "anode", V, CODATA, models=models, step=0.025)
    for r, v in zip(rs, V):
        assert_T9a_current(r.current["anode"] / W, REF_D3[v])
        assert r.current["cathode"] == -r.current["anode"]
        assert np.max(np.ptp(r.psi, axis=1)) <= 1e-12
    r1 = solve_bias_1d(d1, {"anode": 0.5}, CODATA, models)
    assert abs(rs[-1].current["anode"] / W / r1.current["anode"] - 1) <= 1e-12
    assert np.max(np.abs(rs[-1].psi - r1.state.psi[:, None])) <= 1e-12


def scratch_dd_device(xs, ys):
    RP, DRP, SX, DOSE = 0.04 * UM, 0.018 * UM, 0.02 * UM, 1e14
    NPK = DOSE / (np.sqrt(2 * np.pi) * DRP)
    m = Mesh2D(xs, ys)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    ND = NPK * np.exp(-((Y - RP) ** 2) / (2 * DRP ** 2)) * 0.5 * erfc(-X / (np.sqrt(2) * SX))
    return Device2D(m, ND, 1e16, [Contact2D("src", m.nodes_where(y=0.0, xlo=0.3 * UM, xhi=0.9 * UM)),
                                  Contact2D("sub", m.nodes_where(y=ys[-1]))])


@pytest.mark.medium
def test_dd2d_devsim_parity():
    d = json.loads((DATA / "d6_dd2d_scratch.json").read_text())
    c = get_constants("devsim_parity")
    assert d["constants_mode"] == c.mode and d["extended"]
    xs, ys = np.array(d["x_lines_cm"]), np.array(d["y_lines_cm"])
    dev = scratch_dd_device(xs, ys)
    assert dev.mesh.n_nodes == 5151
    g = None
    for row in d["rows"]:
        g = solve_bias_2d(dev, {"sub": row["V"]}, c, guess=g)
        assert_T9a_current(g.current["sub"], row["sub"])
        assert_T9a_current(g.current["src"], row["src"])
        if "nodes" in row:
            nd = np.array(row["nodes"])
            i = np.array([np.argmin(np.abs(xs - v)) for v in nd[:, 0]])
            j = np.array([np.argmin(np.abs(ys - v)) for v in nd[:, 1]])
            assert np.max(np.abs(g.psi[i, j] - nd[:, 2])) <= 1e-12
            assert np.max(np.abs(g.n[i, j] / nd[:, 3] - 1)) <= 1e-12


def test_dd2d_kirchhoff():
    c = get_constants("devsim_parity")
    dev = scratch_dd_device(np.linspace(-UM, UM, 51), np.linspace(0, UM, 26))
    r = solve_bias_2d(dev, {"sub": 0.6}, c)
    rr = solve_bias_2d(dev, {"sub": 0.6}, c, current_method="residual")
    assert abs(rr.current["src"] + rr.current["sub"]) <= 1e-9 * abs(rr.current["sub"])
    assert abs(rr.current["sub"] / r.current["sub"] - 1) <= 1e-8
    assert r.current["sub"] > 0    # forward bias on the p substrate: conventional current into the device there


def gated_device():
    """n+ source/drain strips, gate on 5 nm oxide (x in [0.15, 0.85] um, none over the contacts) on p 1e17 (MOSFET-like)."""
    xs = np.linspace(0, 1 * UM, 41)
    ys = np.r_[np.linspace(-5e-7, 0, 4)[:-1], np.linspace(0, 0.5 * UM, 26)]
    m = Mesh2D(xs, ys).set_material(None, yhi=0.0).set_material("SiO2", yhi=0.0, xlo=0.15 * UM, xhi=0.85 * UM)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    ND = np.where((Y >= 0) & ((X <= 0.25 * UM) | (X >= 0.75 * UM)), 1e19 * np.exp(-(Y / 0.05e-4) ** 2), 0.0)
    NA = np.where(Y >= 0, 1e17, 0.0)
    cts = [Contact2D("gate", m.nodes_where(y=ys[0], xlo=0.25 * UM, xhi=0.75 * UM), "gate", phi_mi=0.0),
           Contact2D("source", m.nodes_where(y=0.0, xhi=0.1 * UM)),
           Contact2D("drain", m.nodes_where(y=0.0, xlo=0.9 * UM)),
           Contact2D("body", m.nodes_where(y=ys[-1]))]
    return Device2D(m, ND, NA, cts, Qf=1e10)


def test_dd2d_gated_equilibrium():
    dev = gated_device()
    eq = solve_equilibrium_2d(dev, CODATA, gate_bias={"gate": 0.5})
    r = solve_bias_2d(dev, {"gate": 0.5}, CODATA)
    assert np.max(np.abs(r.psi - eq.psi)) <= 1e-12
    # zero current up to the round-off of the majority fluxes that cancel at the n+ contacts (D3 P4): q J0 eps
    system, _ = build_system_2d(dev, CODATA)
    J0 = CODATA.q * system.largest_term(r.psi.ravel() / CODATA.Vt, np.where(system.semi, r.n.ravel(), CODATA.ni),
                                        np.where(system.semi, r.p.ravel(), CODATA.ni))
    assert all(abs(v) <= 1e-13 * J0 for k, v in r.current.items() if k != "gate")
    assert abs(r.contact_charge["gate"] / eq.contact_charge["gate"] - 1) <= 1e-9
    # a drain bias with the gate on turns the channel on: current flows from drain to source
    r2 = solve_bias_2d(dev, {"gate": 1.5, "drain": 0.1}, CODATA, guess=r)
    assert r2.current["drain"] > 0 and r2.current["source"] < 0
    assert abs(sum(r2.current[k] for k in ("source", "drain", "body"))) <= 1e-9 * r2.current["drain"]


def test_dd2d_jacobian():
    dev = gated_device()
    system, _ = build_system_2d(dev, CODATA)
    r = solve_bias_2d(dev, {"gate": 1.0, "drain": 0.2}, CODATA)
    ufix, nfix, pfix = system.contact_values({"gate": 1.0, "drain": 0.2})
    z = system.pack(r.psi.ravel() / CODATA.Vt, np.where(system.semi, r.n.ravel(), CODATA.ni),
                    np.where(system.semi, r.p.ravel(), CODATA.ni))
    S = np.empty(z.size)
    S[0::3], S[1::3], S[2::3] = 1.0, z[1::3], z[2::3]       # relative perturbation of the densities

    def F(y):
        return system.residual(*system.unpack(S * y, ufix, nfix, pfix), jac=False)

    def J(y):
        return system.residual(*system.unpack(S * y, ufix, nfix, pfix))[1].tocsr().multiply(S[None, :]).tocsr()

    y0 = z / S
    _, _, ratios = taylor_ratios(F, J, y0, h0=1e-2, n_halvings=8)
    assert np.sum((ratios > 3.5) & (ratios < 4.5)) >= 3


def test_dd2d_default_models_equal_1d():
    """codata default ModelSet (Masetti with named dopants, SRH): 2D extrusion = 1D solver to 1e-12 at 0.4 V; the 2D
    model adapter uses the same edge-averaged total doping as 1D (referee fix 6)."""
    d1 = plan_diode(200, junction="face")
    W = 0.5 * UM
    r1 = solve_bias_1d(d1, {"anode": 0.4}, CODATA)
    r2 = solve_bias_2d(extrude(d1, W), {"anode": 0.4}, CODATA)
    assert r2.provenance["mobility_model"] == r1.provenance["mobility_model"] == "masetti"
    assert abs(r2.current["anode"] / W / r1.current["anode"] - 1) <= 1e-12


def test_dd2d_refusals():
    from drift_diffusion_tcad.errors import RefusalError
    from drift_diffusion_tcad.physics.models import ModelSet
    dev = extrude(plan_diode(40, junction="face"))
    with pytest.raises(RefusalError):
        solve_bias_2d(dev, {"anode": 0.1}, CODATA, models=ModelSet(field_mobility="canali"))
    with pytest.raises(RefusalError):
        solve_bias_2d(dev, {"nope": 0.1}, CODATA)
    with pytest.raises(RefusalError):
        solve_bias_2d(dev, {"anode": float("nan")}, CODATA)


@pytest.mark.medium
def test_dd2d_mos_devsim_parity():
    """Gated device with oxide (Q_f 0) against DEVSIM 2.13.0 extended precision (validation/devsim/d6_mos2d_devsim.py):
    gate charge 1e-12 relative at every bias; drain and source currents at V_G 1.5 V, V_D 0.1 and 0.5 V within 1e-9
    (T9a; measured 1e-13); node psi 1e-12 V at V_D 0.5 V."""
    d = json.loads((DATA / "d6_mos2d.json").read_text())
    c = get_constants("devsim_parity")
    g0 = gated_device()
    dev = Device2D(g0.mesh, g0.Nd, g0.Na, g0.contacts, Qf=0.0)
    assert np.max(np.abs(dev.mesh.x - d["x_lines_cm"])) <= 1e-18 and np.max(np.abs(dev.mesh.y - d["y_lines_cm"])) <= 1e-18
    g = None
    for row in d["rows"]:
        g = solve_bias_2d(dev, {"gate": row["Vg"], "drain": row["Vd"]}, c, guess=g)
        assert abs(g.contact_charge["gate"] / row["Q_gate"] - 1) <= 1e-12
        if row["Vd"] > 0:
            assert_T9a_current(g.current["drain"], row["drain"])
            assert_T9a_current(g.current["source"], row["source"])
        if row["psi_si"]:
            P = np.array(row["psi_si"])
            i = np.array([np.argmin(np.abs(dev.mesh.x - v)) for v in P[:, 0]])
            j = np.array([np.argmin(np.abs(dev.mesh.y - v)) for v in P[:, 1]])
            assert np.max(np.abs(g.psi[i, j] - P[:, 2])) <= 1e-12
