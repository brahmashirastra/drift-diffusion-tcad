"""Build tests/data/devsim/integration2d_same_mesh.json: DEVSIM 2.13.0 2D equilibrium Poisson on the device grid and
doping that the package's own chain produces from an implant-style 2D export (SPEC D6 test_integration_devsim_same_mesh;
research/1219/guides/scripts/d6_integration.py is the prototype; harvest D6-05).

Chain (shared with the test through tests/integration2d_case.py):
  producer field  As(x, y) = Q/(sqrt(2 pi) dRp) exp(-(y - Rp)^2 / (2 dRp^2)) * 0.5 erfc(-x / (sqrt(2) sigma_x)),
                  Q 1e15 cm^-2, Rp 0.05 um, dRp 0.02 um, sigma_x 0.03 um (the implant repo's Gaussian profile and
                  lateral eq. 1 edge factor), p background 1e16, producer grid 201 x 281 (x lateral, y depth, um)
  -> io.write_structure (2D, schema 1.1) -> io.read_structure
  -> mesh.remap.remap_tensor per species onto the device grid 81 x 160 (= 12960 nodes)
  -> DEVSIM here: same nodes, same Donors/Acceptors, CreateSiliconPotentialOnly, codata constants (eps_Si 11.7),
     contacts n (y = 0, x in [0.2, 0.5] um) and sub (y = 1 um), extended precision, tolerances 1e-14 / 1e-14.
Run (needs devsim, h5py):  DEVSIM_MATH_LIBS=liblapack.so.3:libblas.so.3 python3 scripts/make_integration2d_fixture.py
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]
import integration2d_case as case  # noqa: E402

CODATA = dict(q=1.602176634e-19, k=1.380649e-23, eps_0=8.8541878188e-14, eps_si=11.7, eps_ox=3.9, n_i=1.0e10)

with tempfile.TemporaryDirectory() as tmp:
    xd, yd, Nd, Na, info = case.device_doping(Path(tmp))   # node arrays [i, j] = [x, y], cm and cm^-3

import devsim as ds  # noqa: E402
import devsim.python_packages.simple_physics as sp  # noqa: E402
from devsim.python_packages.model_create import CreateNodeModel  # noqa: E402

for key, val in CODATA.items():
    setattr(sp, key, val)
ds.create_2d_mesh(mesh="m")
for xv in xd:
    ds.add_2d_mesh_line(mesh="m", dir="x", pos=float(xv), ps=1.0)
for yv in yd:
    ds.add_2d_mesh_line(mesh="m", dir="y", pos=float(yv), ps=1.0)
ds.add_2d_mesh_line(mesh="m", dir="y", pos=-1e-8, ps=1.0)
ds.add_2d_mesh_line(mesh="m", dir="y", pos=float(yd[-1] + 1e-8), ps=1.0)
ds.add_2d_region(mesh="m", material="Air", region="air")
ds.add_2d_region(mesh="m", material="Si", region="si", yl=0.0, yh=float(yd[-1]))
ds.add_2d_contact(mesh="m", name="n", material="metal", region="si", yl=0, yh=0, xl=case.CONTACT_X[0],
                  xh=case.CONTACT_X[1], bloat=1e-10)
ds.add_2d_contact(mesh="m", name="sub", material="metal", region="si", yl=float(yd[-1]), yh=float(yd[-1]), bloat=1e-10)
ds.finalize_mesh(mesh="m")
ds.create_device(mesh="m", device="d")
sp.SetSiliconParameters("d", "si", 300.0)
dx = np.array(ds.get_node_model_values(device="d", region="si", name="x"))
dy = np.array(ds.get_node_model_values(device="d", region="si", name="y"))
ii = np.searchsorted(xd, dx - 1e-15)
jj = np.searchsorted(yd, dy - 1e-15)
assert np.allclose(xd[ii], dx, rtol=0, atol=1e-15) and np.allclose(yd[jj], dy, rtol=0, atol=1e-15)
assert len(dx) == len(xd) * len(yd)
for nm, arr in (("Donors", Nd), ("Acceptors", Na)):
    ds.node_solution(device="d", region="si", name=nm)
    ds.set_node_values(device="d", region="si", name=nm, values=[float(v) for v in arr[ii, jj]])
CreateNodeModel("d", "si", "NetDoping", "Donors-Acceptors")
sp.CreateSiliconPotentialOnly("d", "si")
CreateNodeModel("d", "si", "psi0", "V_t*asinh(NetDoping/(2*n_i))")
ds.set_node_values(device="d", region="si", name="Potential", init_from="psi0")
for c in ("n", "sub"):
    ds.set_parameter(device="d", name=sp.GetContactBiasName(c), value=0.0)
    sp.CreateSiliconPotentialOnlyContact("d", "si", c)
for nm in ("extended_solver", "extended_model", "extended_equation"):   # extended precision, as the golden runs
    ds.set_parameter(name=nm, value=True)
ds.solve(type="dc", absolute_error=1e-14, relative_error=1e-14, maximum_iterations=80)
pd = np.array(ds.get_node_model_values(device="d", region="si", name="Potential"))
psi = np.full((len(xd), len(yd)), np.nan)
psi[ii, jj] = pd
assert np.all(np.isfinite(psi))
out = ROOT / "tests" / "data" / "devsim" / "integration2d_same_mesh.json"
fix = {
    "constants_mode": "codata2022",
    "source": f"DEVSIM {ds.get_parameter(name='info')['version']} CreateSiliconPotentialOnly on the package's remapped "
              "doping (scripts/make_integration2d_fixture.py); extended precision, tolerances 1e-14",
    "case": info,
    "nx": len(xd), "ny": len(yd),
    "psi_ij_flat": [float(v) for v in psi.ravel()],       # [i, j] = [x, y], flattened in C order
    "Nd_checksum": float(np.sum(Nd)), "Na_checksum": float(np.sum(Na)),
}
out.write_text(json.dumps(fix))
print(out, out.stat().st_size, "bytes; psi", psi.min(), psi.max())
