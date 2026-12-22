"""D6 2D integration chain: structure files -> reader -> device2d_from_structure -> 2D Poisson / drift-diffusion.

SPEC D6 rows covered for 2D files (the 1D rows are d9-handoff's tests/test_integration_handoff.py):
- test_integration_devsim_same_mesh_2d (SPEC test_integration_devsim_same_mesh, 1e-12 V; D6 guide measured 2.1e-14):
  writer-made masked arsenic file (tests/integration2d_case_d6.py), graded device mesh (10137 nodes), own Poisson vs
  DEVSIM 2.13.0 extended precision on the same mesh and node doping (validation/devsim/d6_integration_devsim.py).
- test_reader_dose_round_trip_2d (SPEC test_reader_dose_round_trip, 1e-12): the implant repo's real 2D v0.0.1 file
  mask2d_B: double-integral dose kept, sidecar 'max over x of the depth integral' recomputed (producer 1e-3).
- test_integration_vbi_from_file_2d (SPEC test_integration_vbi_from_file, T2 0.77384 V): an x-independent
  1e16/1e17 junction written as a 2D file: V_bi from the file's own doping; 2D = the 1D chain (to_device1d +
  solve_equilibrium_1d) to 1e-12 V; provenance survives.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from integration2d_case_d6 import build_device
from tolerance import assert_T2

from drift_diffusion_tcad.constants import get_constants
from drift_diffusion_tcad.errors import RefusalError
from drift_diffusion_tcad.io.schema import write_structure
from drift_diffusion_tcad.io.structure_reader import read_structure
from drift_diffusion_tcad.mesh.grid2d import Mesh2D
from drift_diffusion_tcad.mesh.remap2d import dose_2d
from drift_diffusion_tcad.poisson.equilibrium1d import solve_equilibrium_1d
from drift_diffusion_tcad.poisson.equilibrium2d import solve_equilibrium_2d
from drift_diffusion_tcad.structure2d import Contact2D, Device2D, device2d_from_structure

DATA = Path(__file__).parent / "data"
UM = 1e-4


@pytest.mark.medium
def test_integration_devsim_same_mesh_2d(tmp_path):
    d = json.loads((DATA / "devsim" / "d6_integration.json").read_text())
    c = get_constants("devsim_parity")
    st, dev = build_device(tmp_path / "case")
    m = dev.mesh
    assert m.n_nodes == d["n_nodes"]
    # Same mesh lines as the DEVSIM run. The graded lines come from exp/log, whose last bits depend on the SIMD path
    # NumPy picks for the CPU (AVX2 vs AVX-512: up to 5.3e-16 relative); bound 100 eps of the extent, DD-27.
    for got, ref in ((m.x, d["x_lines_cm"]), (m.y, d["y_lines_cm"])):
        ref = np.asarray(ref)
        assert got.shape == ref.shape
        assert np.max(np.abs(got - ref)) <= 100 * np.finfo(float).eps * np.ptp(ref)
    ij = np.array(d["nodes_ij"])
    # Doping N = N_pk exp(-a): an argument rounded at the 1-ulp level (and the mesh shift above) gives a relative
    # error of order eps * a, with a = ln(N_pk / N). Bound per node 100 eps * max(1, a), absolute below 1 cm^-3; DD-27.
    # Measured: 0 on AVX-512 machines; worst 8 eps * a (5.0e-14 at N = 7.9e7) with NumPy's AVX2 path.
    nd_ref = np.asarray(d["Nd"])
    a_exp = np.log(nd_ref.max() / np.maximum(nd_ref, 1.0))
    err = np.abs(dev.Nd[ij[:, 0], ij[:, 1]] - nd_ref) / np.maximum(nd_ref, 1.0)
    assert np.all(err <= 100 * np.finfo(float).eps * np.maximum(1.0, a_exp))
    r = solve_equilibrium_2d(dev, c)
    assert np.max(np.abs(r.psi[ij[:, 0], ij[:, 1]] - d["psi"])) <= 1e-12
    assert abs(r.contact_charge["src"] / d["Qc"]["src"] - 1) <= 1e-9
    # the chain kept the dose and the junction (refine, then remap)
    rem = dev.provenance["remap"]
    assert rem["donors"]["rel_a"] <= 1e-12 and rem["sidecar_arsenic"]["rel_b"] <= 1e-3
    assert rem["xj"]["max_shift_cells"] <= 1.0


def test_reader_dose_round_trip_2d():
    st = read_structure(DATA / "handoff" / "mask2d_B")
    assert st.dimension == 2
    dev = device2d_from_structure(st, contacts={"gate": dict(y=-st.t_ox, kind="gate"), "body": dict(y=st.y[-1])})
    rem = dev.provenance["remap"]
    assert rem["acceptors"]["rel_a"] <= 1e-12
    assert rem["sidecar_boron"]["rel_b"] <= 1e-3
    jsi = dev.mesh.y >= 0
    assert abs(dose_2d(dev.Na[:, jsi], dev.mesh.x, dev.mesh.y[jsi]) / dose_2d(st.acceptors, st.x, st.y, "yx") - 1) <= 1e-12
    # with a refined device mesh (half the spacing in both directions) the dose is still kept
    xs = np.sort(np.r_[st.x, 0.5 * (st.x[1:] + st.x[:-1])])
    ys = np.sort(np.r_[st.y, 0.5 * (st.y[1:] + st.y[:-1])])
    mesh = Mesh2D(xs, np.r_[np.linspace(-st.t_ox, 0, 6)[:-1], ys]).set_material("SiO2", yhi=0.0)
    dev2 = device2d_from_structure(st, mesh=mesh)
    assert dev2.provenance["remap"]["acceptors"]["rel_a"] <= 1e-12
    cts = [Contact2D("gate", mesh.nodes_where(y=-st.t_ox), "gate"), Contact2D("body", mesh.nodes_where(y=ys[-1]))]
    r = solve_equilibrium_2d(Device2D(dev2.mesh, dev2.Nd, dev2.Na, cts, Qf=dev2.Qf), get_constants("codata2022"))
    assert r.gauss_residual <= 1e-12 * r.gauss_scale


def test_integration_vbi_from_file_2d(tmp_path):
    c = get_constants("codata2022")
    x = np.linspace(-0.5, 0.5, 11)
    y = np.linspace(0.0, 2.0, 401)
    phos = np.where(y < 1.0, 1.1e17, 0.0)[:, None] * np.ones((1, x.size))
    write_structure(tmp_path / "j2", x, {"phosphorus": phos}, y_um=y, background={"type": "p", "concentration_cm3": 1e16})
    st = read_structure(tmp_path / "j2")
    dev = device2d_from_structure(st, contacts={"top": dict(y=0.0), "bottom": dict(y=2.0 * UM)}, gate=False)
    r = solve_equilibrium_2d(dev, c)
    vbi = r.psi[:, 0].mean() - r.psi[:, -1].mean()
    assert_T2(vbi, "0.77384")
    assert np.max(np.ptp(r.psi, axis=0)) <= 1e-12                      # no lateral variation
    # the same file written in 1D through the 1D chain: identical potential profile
    write_structure(tmp_path / "j1", y, {"phosphorus": phos[:, 0]}, background={"type": "p", "concentration_cm3": 1e16})
    d1 = read_structure(tmp_path / "j1").to_device1d(gate=False)
    r1 = solve_equilibrium_1d(d1, c)
    assert np.max(np.abs(r.psi - r1.state.psi[None, :])) <= 1e-12
    assert dev.provenance["producer"] == st.provenance["producer"]
    assert dev.dopant_n == "phosphorus"


def test_device2d_from_structure_refusals(tmp_path):
    x = np.linspace(0, 1, 101)
    write_structure(tmp_path / "one", x, {"boron": 1e17 * np.exp(-((x - 0.1) / 0.05) ** 2)})
    with pytest.raises(RefusalError):
        device2d_from_structure(read_structure(tmp_path / "one"))
    st = read_structure(DATA / "handoff" / "mask2d_B")
    with pytest.raises(RefusalError):
        device2d_from_structure(st, mesh=Mesh2D(st.x, st.y + 1e-6))        # no line at y = 0
