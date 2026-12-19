"""DEVSIM 2.13.0 reference for 2D drift-diffusion with oxide and a gate (D6; makes tests/data/devsim/d6_mos2d.json).

Device (tests/test_dd2d.py gated_device without Q_f): x in [0, 1] um (41 lines), oxide 5 nm (y in [-5, 0] nm, 3
cells, x in [0.15, 0.85] um, nothing above the contacts) over p-Si N_A 1e17, y in [0, 0.5] um (26 lines); donors 1e19 exp(-(y/50 nm)^2) for x <= 0.25 um and
x >= 0.75 um (node values computed in Python from DEVSIM's own node coordinates, so both codes see the same doubles);
midgap gate (DEVSIM oxide contact, psi = bias) on the oxide top for x in [0.25, 0.75] um; ohmic source (y = 0,
x <= 0.1 um), drain (y = 0, x >= 0.9 um), body (y = 0.5 um). DEVSIM simple_physics parity constants, constant
mobility 400/200, SRH 1e-5 s, continuous-potential Si/SiO2 interface, extended precision.
Oxide is kept off the contacts on purpose: DEVSIM 2.13.0 does not tie the oxide node of a contact node that lies on
a continuous-potential interface to the contact potential (the oxide side floated 1.9 mV off at V_D 0.5 V in a first
run with oxide over the whole top), which moved the drain current by 3e-8. See NOTES-d6-2d.md.
Run: DEVSIM_MATH_LIBS=liblapack.so.3:libblas.so.3 python3 -I benchmarks/devsim/d6_mos2d_devsim.py OUT.json
"""
import json
import math
import sys

import devsim as ds
import devsim.python_packages.simple_physics as sp
from devsim.python_packages.model_create import CreateNodeModel, CreateSolution

UM = 1e-4
XS = [1 * UM * i / 40 for i in range(41)]
YOX = [-5e-7 + 5e-7 * i / 3 for i in range(3)] + [0.0]
YSI = [0.5 * UM * i / 25 for i in range(26)]
STEPS = [("gate", 0.25 * k) for k in range(1, 7)] + [("drain", 0.05 * k) for k in range(1, 11)]
REPORT = {(0.5, 0.0), (1.0, 0.0), (1.5, 0.0), (1.5, 0.1), (1.5, 0.5)}

for nm in ("extended_solver", "extended_model", "extended_equation"):
    ds.set_parameter(name=nm, value=True)
ds.create_2d_mesh(mesh="m")
for v in [XS[0] - 1e-8] + XS + [XS[-1] + 1e-8]:
    ds.add_2d_mesh_line(mesh="m", dir="x", pos=v, ps=1e-4)
for v in [YOX[0] - 1e-8] + YOX + YSI[1:] + [YSI[-1] + 1e-8]:
    ds.add_2d_mesh_line(mesh="m", dir="y", pos=v, ps=1e-4)
ds.add_2d_region(mesh="m", material="Air", region="air")
ds.add_2d_region(mesh="m", material="Ox", region="ox", xl=0.15 * UM, xh=0.85 * UM, yl=YOX[0], yh=0.0)
ds.add_2d_region(mesh="m", material="Si", region="si", xl=XS[0], xh=XS[-1], yl=0.0, yh=YSI[-1])
ds.add_2d_interface(mesh="m", name="ifc", region0="ox", region1="si", yl=0.0, yh=0.0, xl=0.15 * UM, xh=0.85 * UM, bloat=1e-10)
ds.add_2d_contact(mesh="m", name="gate", material="metal", region="ox", yl=YOX[0], yh=YOX[0], xl=0.25 * UM, xh=0.75 * UM, bloat=1e-10)
ds.add_2d_contact(mesh="m", name="source", material="metal", region="si", yl=0.0, yh=0.0, xl=0.0, xh=0.1 * UM, bloat=1e-10)
ds.add_2d_contact(mesh="m", name="drain", material="metal", region="si", yl=0.0, yh=0.0, xl=0.9 * UM, xh=1 * UM, bloat=1e-10)
ds.add_2d_contact(mesh="m", name="body", material="metal", region="si", yl=YSI[-1], yh=YSI[-1], bloat=1e-10)
ds.finalize_mesh(mesh="m")
ds.create_device(mesh="m", device="d")
D, R, O = "d", "si", "ox"
sp.SetSiliconParameters(D, R, 300)
sp.SetOxideParameters(D, O, 300)
x = ds.get_node_model_values(device=D, region=R, name="x")
y = ds.get_node_model_values(device=D, region=R, name="y")
nd = [1e19 * math.exp(-(yy / 0.05e-4) ** 2) if (xx <= 0.25 * UM or xx >= 0.75 * UM) else 0.0 for xx, yy in zip(x, y)]
ds.node_solution(device=D, region=R, name="Donors")
ds.set_node_values(device=D, region=R, name="Donors", values=nd)
CreateNodeModel(D, R, "Acceptors", "1e17")
CreateNodeModel(D, R, "NetDoping", "Donors-Acceptors")
CreateSolution(D, R, "Potential")
sp.CreateSiliconPotentialOnly(D, R)
CreateNodeModel(D, R, "psi0", "V_t*asinh(NetDoping/(2*n_i))")
ds.set_node_values(device=D, region=R, name="Potential", init_from="psi0")
sp.CreateOxidePotentialOnly(D, O, "log_damp")
for c in ("source", "drain", "body"):
    ds.set_parameter(device=D, name=sp.GetContactBiasName(c), value=0.0)
    sp.CreateSiliconPotentialOnlyContact(D, R, c)
ds.set_parameter(device=D, name=sp.GetContactBiasName("gate"), value=0.0)
sp.CreateOxideContact(D, O, "gate")
sp.CreateSiliconOxideInterface(D, "ifc")
tol = dict(absolute_error=1e30, relative_error=1e-13, maximum_iterations=100)
ds.solve(type="dc", **tol)
CreateSolution(D, R, "Electrons")
CreateSolution(D, R, "Holes")
ds.set_node_values(device=D, region=R, name="Electrons", init_from="IntrinsicElectrons")
ds.set_node_values(device=D, region=R, name="Holes", init_from="IntrinsicHoles")
sp.CreateSiliconDriftDiffusion(D, R)
for c in ("source", "drain", "body"):
    sp.CreateSiliconDriftDiffusionAtContact(D, R, c)
ds.solve(type="dc", **tol)
out = {"devsim": ds.get_parameter(name="info")["version"], "constants_mode": "devsim_parity", "extended": True,
       "x_lines_cm": XS, "y_lines_cm": YOX + YSI[1:], "rows": []}
bias = {"gate": 0.0, "drain": 0.0}
for name, V in STEPS:
    bias[name] = V
    ds.set_parameter(device=D, name=sp.GetContactBiasName(name), value=V)
    ds.solve(type="dc", **tol)
    key = (round(bias["gate"], 6), round(bias["drain"], 6))
    if key in REPORT:
        row = {"Vg": key[0], "Vd": key[1]}
        for c in ("source", "drain", "body"):
            row[c] = (ds.get_contact_current(device=D, contact=c, equation="ElectronContinuityEquation")
                      + ds.get_contact_current(device=D, contact=c, equation="HoleContinuityEquation"))
        row["Q_gate"] = ds.get_contact_charge(device=D, contact="gate", equation="PotentialEquation")
        psi = ds.get_node_model_values(device=D, region=R, name="Potential")
        row["psi_si"] = [[a, b, c_] for a, b, c_ in zip(x, y, psi)] if key == (1.5, 0.5) else None
        out["rows"].append(row)
json.dump(out, open(sys.argv[1], "w"), separators=(",", ":"))
print([(r["Vg"], r["Vd"], r["drain"], r["Q_gate"]) for r in out["rows"]])
