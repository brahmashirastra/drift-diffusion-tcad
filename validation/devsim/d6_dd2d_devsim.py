"""DEVSIM 2.13.0 reference for 2D drift-diffusion (D6; makes tests/data/devsim/d6_dd2d_scratch.json).

Device: the mesh run's scratch device (research/1219/mesh/scripts/scratch2d.py): x in [-1, 1] um, y in [0, 1] um,
N_A 1e16, donors N_pk exp(-(y - R_p)^2 / 2 dR_p^2) 0.5 erfc(-x / (sqrt2 sigma_x)), dose 1e14, R_p 40 nm, dR_p 18 nm,
sigma_x 20 nm (mask on x < 0); ohmic 'src' on y = 0, x in [0.3, 0.9] um (n+), ohmic 'sub' on y = 1 um (p).
Uniform 20 nm lines (create_2d_mesh, 5151 Si nodes, every line added with ps = 1 um so DEVSIM adds none).
Physics: DEVSIM simple_physics defaults (parity constants: q 1.6e-19, k 1.3806503e-23, eps0 8.85e-14, eps_Si 11.1,
n_i 1e10, mu 400/200, SRH tau 1e-5 with n1 = p1 = n_i), extended precision on. Forward bias on 'sub' 0 -> 0.6 V.
Run: DEVSIM_MATH_LIBS=liblapack.so.3:libblas.so.3 python3 -I validation/devsim/d6_dd2d_devsim.py OUT.json
"""
import json
import math
import sys

import devsim as ds
import devsim.python_packages.simple_physics as sp
from devsim.python_packages.model_create import CreateNodeModel, CreateSolution

UM = 1e-4
RP, DRP, SX, DOSE = 0.04 * UM, 0.018 * UM, 0.02 * UM, 1e14
NPK = DOSE / (math.sqrt(2 * math.pi) * DRP)
XS = [(-1 + 0.02 * i) * UM for i in range(101)]
YS = [0.02 * i * UM for i in range(51)]
BIAS = [0.05 * k for k in range(1, 13)]
REPORT = [0.2, 0.3, 0.4, 0.5, 0.6]

for nm in ("extended_solver", "extended_model", "extended_equation"):
    ds.set_parameter(name=nm, value=True)
ds.create_2d_mesh(mesh="m")
for v in [XS[0] - 1e-8] + XS + [XS[-1] + 1e-8]:
    ds.add_2d_mesh_line(mesh="m", dir="x", pos=v, ps=1e-4)
for v in [YS[0] - 1e-8] + YS + [YS[-1] + 1e-8]:
    ds.add_2d_mesh_line(mesh="m", dir="y", pos=v, ps=1e-4)
ds.add_2d_region(mesh="m", material="Air", region="air")
ds.add_2d_region(mesh="m", material="Si", region="si", xl=XS[0], xh=XS[-1], yl=YS[0], yh=YS[-1])
ds.add_2d_contact(mesh="m", name="src", material="metal", region="si", yl=0.0, yh=0.0, xl=0.3 * UM, xh=0.9 * UM, bloat=1e-10)
ds.add_2d_contact(mesh="m", name="sub", material="metal", region="si", yl=YS[-1], yh=YS[-1], bloat=1e-10)
ds.finalize_mesh(mesh="m")
ds.create_device(mesh="m", device="d")
D, R = "d", "si"
sp.SetSiliconParameters(D, R, 300)
CreateNodeModel(D, R, "Donors", f"{NPK!r}*exp(-((y-{RP!r})*(y-{RP!r}))/(2*{DRP * DRP!r}))*0.5*erfc(-x/({math.sqrt(2) * SX!r}))")
CreateNodeModel(D, R, "Acceptors", "1e16")
CreateNodeModel(D, R, "NetDoping", "Donors-Acceptors")
CreateSolution(D, R, "Potential")
sp.CreateSiliconPotentialOnly(D, R)
CreateNodeModel(D, R, "psi0", "V_t*asinh(NetDoping/(2*n_i))")
ds.set_node_values(device=D, region=R, name="Potential", init_from="psi0")
for c in ("src", "sub"):
    ds.set_parameter(device=D, name=sp.GetContactBiasName(c), value=0.0)
    sp.CreateSiliconPotentialOnlyContact(D, R, c)
tol = dict(absolute_error=1e30, relative_error=1e-13, maximum_iterations=100)
ds.solve(type="dc", **tol)
CreateSolution(D, R, "Electrons")
CreateSolution(D, R, "Holes")
ds.set_node_values(device=D, region=R, name="Electrons", init_from="IntrinsicElectrons")
ds.set_node_values(device=D, region=R, name="Holes", init_from="IntrinsicHoles")
sp.CreateSiliconDriftDiffusion(D, R)
for c in ("src", "sub"):
    sp.CreateSiliconDriftDiffusionAtContact(D, R, c)
ds.solve(type="dc", **tol)
out = {"devsim": ds.get_parameter(name="info")["version"], "constants_mode": "devsim_parity", "extended": True,
       "x_lines_cm": XS, "y_lines_cm": YS, "contacts": {"src": "y=0, x in [0.3, 0.9] um", "sub": "y = 1 um"},
       "doping": {"NA": 1e16, "dose": DOSE, "Rp": RP, "dRp": DRP, "sigma_x": SX, "mask": "x < 0"},
       "models": {"mu_n": 400, "mu_p": 200, "tau_n": 1e-5, "tau_p": 1e-5, "n1=p1": "n_i"}, "bias_contact": "sub",
       "rows": []}
for V in BIAS:
    ds.set_parameter(device=D, name=sp.GetContactBiasName("sub"), value=V)
    ds.solve(type="dc", **tol)
    if any(abs(V - r) < 1e-9 for r in REPORT):
        row = {"V": round(V, 10)}
        for c in ("src", "sub"):
            row[c] = (ds.get_contact_current(device=D, contact=c, equation="ElectronContinuityEquation")
                      + ds.get_contact_current(device=D, contact=c, equation="HoleContinuityEquation"))
        if abs(V - 0.6) < 1e-9:
            x = ds.get_node_model_values(device=D, region=R, name="x")
            y = ds.get_node_model_values(device=D, region=R, name="y")
            psi = ds.get_node_model_values(device=D, region=R, name="Potential")
            n = ds.get_node_model_values(device=D, region=R, name="Electrons")
            row["nodes"] = [[a, b, c_, d] for a, b, c_, d in zip(x, y, psi, n)]
        out["rows"].append(row)
json.dump(out, open(sys.argv[1], "w"), separators=(",", ":"))
print({r["V"]: (r["src"], r["sub"]) for r in out["rows"]})
