"""DEVSIM 2.13.0 on the same mesh and node doping as the package's 2D integration chain (D6; SPEC
test_integration_devsim_same_mesh; makes tests/data/devsim/d6_integration.json).

The chain (tests/integration2d_case.py): writer -> structure files -> reader -> device2d_from_structure (graded mesh,
dose-keeping remap). DEVSIM gets those mesh lines (ps = 1 um: no added lines) and the node donor/acceptor values, parity
constants (simple_physics defaults), extended precision, equilibrium Poisson, ohmic 'src' and 'sub'.
Run from the repo root: DEVSIM_MATH_LIBS=liblapack.so.3:libblas.so.3 PYTHONPATH=src:tests python3 benchmarks/devsim/d6_integration_devsim.py OUT
"""
import json
import sys
import tempfile
from pathlib import Path

import devsim as ds
import devsim.python_packages.simple_physics as sp
from devsim.python_packages.model_create import CreateNodeModel, CreateSolution
from integration2d_case import UM, Y_UM, build_device

with tempfile.TemporaryDirectory() as td:
    _, dev = build_device(Path(td) / "case")
m = dev.mesh
XS, YS = [float(v) for v in m.x], [float(v) for v in m.y]
for nm in ("extended_solver", "extended_model", "extended_equation"):
    ds.set_parameter(name=nm, value=True)
ds.create_2d_mesh(mesh="m")
for v in [XS[0] - 1e-8] + XS + [XS[-1] + 1e-8]:
    ds.add_2d_mesh_line(mesh="m", dir="x", pos=v, ps=1e-4)
for v in [YS[0] - 1e-8] + YS + [YS[-1] + 1e-8]:
    ds.add_2d_mesh_line(mesh="m", dir="y", pos=v, ps=1e-4)
ds.add_2d_region(mesh="m", material="Air", region="air")
ds.add_2d_region(mesh="m", material="Si", region="si", xl=XS[0], xh=XS[-1], yl=YS[0], yh=YS[-1])
ds.add_2d_contact(mesh="m", name="src", material="metal", region="si", yl=0.0, yh=0.0, xl=0.1 * UM, xh=0.4 * UM, bloat=1e-10)
ds.add_2d_contact(mesh="m", name="sub", material="metal", region="si", yl=YS[-1], yh=YS[-1], bloat=1e-10)
ds.finalize_mesh(mesh="m")
ds.create_device(mesh="m", device="d")
D, R = "d", "si"
sp.SetSiliconParameters(D, R, 300)
x = ds.get_node_model_values(device=D, region=R, name="x")
y = ds.get_node_model_values(device=D, region=R, name="y")
assert len(x) == m.n_nodes, "DEVSIM added or dropped nodes"
ix = {v: i for i, v in enumerate(XS)}
iy = {v: j for j, v in enumerate(YS)}
nodes = [(ix[a], iy[b]) for a, b in zip(x, y)]
for name, arr in (("Donors", dev.Nd), ("Acceptors", dev.Na)):
    ds.node_solution(device=D, region=R, name=name)
    ds.set_node_values(device=D, region=R, name=name, values=[float(arr[i, j]) for i, j in nodes])
CreateNodeModel(D, R, "NetDoping", "Donors-Acceptors")
CreateSolution(D, R, "Potential")
sp.CreateSiliconPotentialOnly(D, R)
CreateNodeModel(D, R, "psi0", "V_t*asinh(NetDoping/(2*n_i))")
ds.set_node_values(device=D, region=R, name="Potential", init_from="psi0")
for c in ("src", "sub"):
    ds.set_parameter(device=D, name=sp.GetContactBiasName(c), value=0.0)
    sp.CreateSiliconPotentialOnlyContact(D, R, c)
ds.solve(type="dc", absolute_error=1e30, relative_error=1e-14, maximum_iterations=100)
psi = ds.get_node_model_values(device=D, region=R, name="Potential")
out = {"devsim": ds.get_parameter(name="info")["version"], "constants_mode": "devsim_parity", "extended": True,
       "source": "benchmarks/devsim/d6_integration_devsim.py on tests/integration2d_case.py", "n_nodes": m.n_nodes,
       "x_lines_cm": XS, "y_lines_cm": YS, "nodes_ij": nodes, "psi": list(psi),
       "Nd": [float(dev.Nd[i, j]) for i, j in nodes], "Na": [float(dev.Na[i, j]) for i, j in nodes],
       "Qc": {c: ds.get_contact_charge(device=D, contact=c, equation="PotentialEquation") for c in ("src", "sub")}}
json.dump(out, open(sys.argv[1], "w"), separators=(",", ":"))
print(m.shape, m.n_nodes, out["Qc"])
