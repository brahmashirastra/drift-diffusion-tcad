"""D6 integration vs DEVSIM on the same 2D mesh (SPEC row `test_integration_devsim_same_mesh`, D6-05, class T6,
marker medium; research/1219/guides/scripts/d6_integration.py is the prototype: 2.1e-14 V).

Chain: implant-style 2D export (arsenic through a mask edge, p 1e16) -> io.write_structure / io.read_structure ->
mesh.remap.remap_tensor per species onto an 81 x 160 device grid (12960 nodes) -> poisson.equilibrium2d. DEVSIM
2.13.0 solved the same nodes and the same remapped doping (codata constants, extended precision, 1e-14); fixture
tests/data/devsim/integration2d_same_mesh.json from scripts/make_integration2d_fixture.py. The case itself is in
tests/integration2d_case.py, shared with the fixture script, so both use one chain.
Gates: donor dose before = after remap to 1e-12 (measured 4.4e-16; prototype 5.6e-15); node potentials vs DEVSIM
<= 1e-12 V (measured 1.9e-14 V; prototype 2.1e-14).
"""
import json
from pathlib import Path

import integration2d_case as case
import numpy as np
import pytest

from drift_diffusion_tcad.constants import check_mode, get_constants
from drift_diffusion_tcad.mesh.grid2d import Mesh2D
from drift_diffusion_tcad.poisson.equilibrium2d import solve_equilibrium_2d
from drift_diffusion_tcad.structure2d import Contact2D, Device2D

FIX = Path(__file__).parent / "data" / "devsim" / "integration2d_same_mesh.json"
C = get_constants("codata2022")


@pytest.mark.medium
def test_integration_devsim_same_mesh(tmp_path):
    fx = json.loads(FIX.read_text())
    check_mode(fx["constants_mode"], C)
    xd, yd, Nd, Na, info = case.device_doping(tmp_path)
    assert abs(info["donor_dose_per_cm_dst"] / info["donor_dose_per_cm_src"] - 1) <= 1e-12
    assert (len(xd), len(yd)) == (fx["nx"], fx["ny"]) and len(xd) * len(yd) == 12960
    assert abs(np.sum(Nd) / fx["Nd_checksum"] - 1) <= 1e-13 and abs(np.sum(Na) / fx["Na_checksum"] - 1) <= 1e-13
    m = Mesh2D(xd, yd)
    top = [m.index(i, 0) for i in range(len(xd)) if case.CONTACT_X[0] - 1e-12 <= xd[i] <= case.CONTACT_X[1] + 1e-12]
    sub = [m.index(i, len(yd) - 1) for i in range(len(xd))]
    dev = Device2D(m, Nd, Na, [Contact2D("n", top), Contact2D("sub", sub)])
    r = solve_equilibrium_2d(dev, C)
    ref = np.array(fx["psi_ij_flat"]).reshape(len(xd), len(yd))
    assert np.max(np.abs(r.psi - ref)) <= 1e-12
