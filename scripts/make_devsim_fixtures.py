"""Write the DEVSIM parity fixtures read by tests/test_dd_devsim_parity.py (tests/data/devsim/*.json).

Rebuild of research/1219/tests/devsim/make_fixtures.py (same cases, same settings) that also stores the node values
(psi, n, p) at every bias, so the parity tests can check the minority-flux current, the decomposition (B2) and the
potential node by node without DEVSIM installed. Cases (DEVSIM 2.13.0 examples, run independently of their
diode_common.py; constants = simple_physics.py parity values):

- ``b1_diode_f128``: diode_1d.py device (0.1 um, N_A = N_D = 1e18 with DEVSIM step() doping, tau_n = tau_p = 1e-8 s,
  mesh lines 0 ps 1e-7, 0.5e-5 ps 1e-9, 1e-5 ps 1e-7 cm), extended precision (extended_solver/model/equation),
  DD tolerances abs 1e-6, rel 1e-25. Bias on "top" (p side) 0 to 0.5 V in 0.1 V steps.
- ``b1_diode_f64``: same device, float64 with the shipped tolerances (abs 1e10, rel 1e-10).
- ``b1_diode_1um_f128``: the same diode at 1 um (lines 0, 0.5e-4 ps 1e-9, 1e-4 cm; 4651 nodes), extended precision,
  currents only (guide D4 sec. 9 Q5: informative second length; harvest D4-05).
- ``b3_cap1d``: cap1d.py (1 cm, eps 3.9*8.85e-14 F/cm, contact1 1 V, contact2 0 V), contact charges.

DEVSIM solves every device it holds together, so each case runs in its own process.
Run (about 40 s): DEVSIM_MATH_LIBS=liblapack.so.3:libblas.so.3 python3 scripts/make_devsim_fixtures.py [outdir]
The default outdir is tests/data/devsim. Values are stored with repr() (17 significant digits).

JSON keys (INTERFACE.md, d4-parity): constants_mode, source, devsim_info, settings, mesh {x_cm, n_nodes, lines},
bias [V...], current [{"top", "bot", "top_n", "top_p", "bot_n", "bot_p"}...] (A/cm^2, DEVSIM's contact current:
positive = conventional current from the contact into the device), q_int_usrh [A/cm^2], psi [[V]...], n, p
[[cm^-3]...] per bias, psi_eq (Poisson-only start, V).
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCE_DIODE = ("DEVSIM 2.13.0 examples/diode/diode_1d.py device (diode_common.py CreateMesh, SetNetDoping; "
                "simple_physics.py parity constants; taun = taup = 1e-8 per diode_1d.py l.24-25), rebuilt by "
                "scripts/make_devsim_fixtures.py")
SOURCE_CAP = "DEVSIM 2.13.0 examples/capacitance/cap1d.py, rebuilt by scripts/make_devsim_fixtures.py"
EQS = ("ElectronContinuityEquation", "HoleContinuityEquation")


def run_diode(extended, abs_dd, rel_dd, L=1e-5, nodes=True):
    """L: device length (cm), junction at L/2, lines 0 ps 1e-7, L/2 ps 1e-9, L ps 1e-7. nodes=False stores no
    per-bias node arrays (keeps the 1 um fixture small)."""
    import devsim as ds
    import devsim.python_packages.simple_physics as sp

    dev, reg, mesh = "d", "r", "m"
    for name in ("extended_solver", "extended_model", "extended_equation"):
        ds.set_parameter(name=name, value=bool(extended))
    ds.create_1d_mesh(mesh=mesh)
    lines = ((0.0, 1e-7, "top"), (L / 2, 1e-9, ""), (L, 1e-7, "bot"))
    for pos, ps, tag in lines:
        ds.add_1d_mesh_line(mesh=mesh, pos=pos, ps=ps, tag=tag)
    ds.add_1d_contact(mesh=mesh, name="top", tag="top", material="metal")
    ds.add_1d_contact(mesh=mesh, name="bot", tag="bot", material="metal")
    ds.add_1d_region(mesh=mesh, material="Si", region=reg, tag1="top", tag2="bot")
    ds.finalize_mesh(mesh=mesh)
    ds.create_device(mesh=mesh, device=dev)
    sp.SetSiliconParameters(dev, reg, 300)
    ds.set_parameter(device=dev, region=reg, name="taun", value=1e-8)
    ds.set_parameter(device=dev, region=reg, name="taup", value=1e-8)
    ds.node_model(device=dev, region=reg, name="Acceptors", equation=f"1.0e18*step({L / 2!r}-x)")
    ds.node_model(device=dev, region=reg, name="Donors", equation=f"1.0e18*step(x-{L / 2!r})")
    ds.node_model(device=dev, region=reg, name="NetDoping", equation="Donors-Acceptors")
    sp.CreateSolution(dev, reg, "Potential")
    sp.CreateSiliconPotentialOnly(dev, reg)
    for c in ("top", "bot"):
        sp.CreateSiliconPotentialOnlyContact(dev, reg, c)
        ds.set_parameter(device=dev, name=sp.GetContactBiasName(c), value=0.0)
    ds.solve(type="dc", absolute_error=1.0, relative_error=1e-12, maximum_iterations=40)
    psi_eq = list(ds.get_node_model_values(device=dev, region=reg, name="Potential"))
    sp.CreateSolution(dev, reg, "Electrons")
    sp.CreateSolution(dev, reg, "Holes")
    ds.set_node_values(device=dev, region=reg, name="Electrons", init_from="IntrinsicElectrons")
    ds.set_node_values(device=dev, region=reg, name="Holes", init_from="IntrinsicHoles")
    sp.CreateSiliconDriftDiffusion(dev, reg)
    for c in ("top", "bot"):
        sp.CreateSiliconDriftDiffusionAtContact(dev, reg, c)
    ds.solve(type="dc", absolute_error=abs_dd, relative_error=rel_dd, maximum_iterations=50)

    def nv(name):
        return list(ds.get_node_model_values(device=dev, region=reg, name=name))

    x = nv("x")
    out = {"bias": [], "current": [], "q_int_usrh": [], "psi": [], "n": [], "p": []}
    for k in range(6):
        v = round(0.1 * k, 10)
        ds.set_parameter(device=dev, name=sp.GetContactBiasName("top"), value=v)
        ds.solve(type="dc", absolute_error=abs_dd, relative_error=rel_dd, maximum_iterations=50)
        cur = {}
        for c in ("top", "bot"):
            jn = ds.get_contact_current(device=dev, contact=c, equation=EQS[0])
            jp = ds.get_contact_current(device=dev, contact=c, equation=EQS[1])
            cur[c], cur[c + "_n"], cur[c + "_p"] = jn + jp, jn, jp
        usrh, vol = nv("USRH"), nv("NodeVolume")
        q = ds.get_parameter(device=dev, region=reg, name="ElectronCharge")
        out["bias"].append(v)
        out["current"].append(cur)
        out["q_int_usrh"].append(q * sum(u * w for u, w in zip(usrh, vol)))
        if nodes:
            out["psi"].append(nv("Potential"))
            out["n"].append(nv("Electrons"))
            out["p"].append(nv("Holes"))
    if not nodes:
        for k in ("psi", "n", "p"):
            del out[k]
    params = {name: ds.get_parameter(device=dev, region=reg, name=name)
              for name in ("ElectronCharge", "Permittivity", "n_i", "T", "kT", "V_t", "mu_n", "mu_p", "taun", "taup",
                           "n1", "p1")}
    return {"constants_mode": "devsim_parity", "source": SOURCE_DIODE, "devsim_info": ds.get_parameter(name="info"),
            "settings": {"extended": bool(extended), "dd_abs": abs_dd, "dd_rel": rel_dd, "poisson_abs": 1.0,
                         "poisson_rel": 1e-12, "bias_contact": "top"},
            "parameters": params,
            "mesh": {"x_cm": x if nodes else None, "n_nodes": len(x), "lines": [list(ln[:2]) for ln in lines]},
            "psi_eq": psi_eq if nodes else None, **out}


def run_cap():
    import devsim as ds

    dev, mesh, reg = "cap", "capm", "r"
    ds.create_1d_mesh(mesh=mesh)
    ds.add_1d_mesh_line(mesh=mesh, pos=0, ps=0.1, tag="contact1")
    ds.add_1d_mesh_line(mesh=mesh, pos=1, ps=0.1, tag="contact2")
    ds.add_1d_contact(mesh=mesh, name="contact1", tag="contact1", material="metal")
    ds.add_1d_contact(mesh=mesh, name="contact2", tag="contact2", material="metal")
    ds.add_1d_region(mesh=mesh, material="Si", region=reg, tag1="contact1", tag2="contact2")
    ds.finalize_mesh(mesh=mesh)
    ds.create_device(mesh=mesh, device=dev)
    ds.node_solution(device=dev, region=reg, name="Potential")
    ds.edge_from_node_model(device=dev, region=reg, node_model="Potential")
    ds.set_parameter(device=dev, region=reg, name="Permittivity", value=3.9 * 8.85e-14)
    ds.edge_model(device=dev, region=reg, name="ElectricField",
                  equation="(Potential@n0 - Potential@n1)*EdgeInverseLength")
    ds.edge_model(device=dev, region=reg, name="ElectricField:Potential@n0", equation="EdgeInverseLength")
    ds.edge_model(device=dev, region=reg, name="ElectricField:Potential@n1", equation="-EdgeInverseLength")
    ds.edge_model(device=dev, region=reg, name="PotentialEdgeFlux", equation="Permittivity*ElectricField")
    ds.edge_model(device=dev, region=reg, name="PotentialEdgeFlux:Potential@n0",
                  equation="diff(Permittivity*ElectricField, Potential@n0)")
    ds.edge_model(device=dev, region=reg, name="PotentialEdgeFlux:Potential@n1",
                  equation="-PotentialEdgeFlux:Potential@n0")
    ds.equation(device=dev, region=reg, name="PotentialEquation", variable_name="Potential",
                edge_model="PotentialEdgeFlux", variable_update="default")
    bias = {"contact1": 1.0, "contact2": 0.0}
    for c, b in bias.items():
        ds.contact_node_model(device=dev, contact=c, name=f"{c}_bc", equation=f"Potential - {c}_bias")
        ds.contact_node_model(device=dev, contact=c, name=f"{c}_bc:Potential", equation="1")
        ds.contact_equation(device=dev, contact=c, name="PotentialEquation", node_model=f"{c}_bc",
                            edge_charge_model="PotentialEdgeFlux")
        ds.set_parameter(device=dev, name=f"{c}_bias", value=b)
    ds.solve(type="dc", absolute_error=1.0, relative_error=1e-10, maximum_iterations=30)
    x = list(ds.get_node_model_values(device=dev, region=reg, name="x"))
    return {"constants_mode": "devsim_parity", "source": SOURCE_CAP, "devsim_info": ds.get_parameter(name="info"),
            "settings": {"abs": 1.0, "rel": 1e-10, "permittivity_F_per_cm": 3.9 * 8.85e-14, "length_cm": 1.0},
            "mesh": {"x_cm": x, "n_nodes": len(x), "lines": [[0.0, 0.1], [1.0, 0.1]]},
            "bias": bias,
            "charge": {c: ds.get_contact_charge(device=dev, contact=c, equation="PotentialEquation") for c in bias},
            "psi": list(ds.get_node_model_values(device=dev, region=reg, name="Potential")),
            "analytic_eps_V_over_L": 3.9 * 8.85e-14 * 1.0 / 1.0}


def one(case, outdir):
    data = {"b1_diode_f128": lambda: run_diode(True, 1e-6, 1e-25),
            "b1_diode_f64": lambda: run_diode(False, 1e10, 1e-10),
            "b1_diode_1um_f128": lambda: run_diode(True, 1e-6, 1e-25, L=1e-4, nodes=False),
            "b3_cap1d": run_cap}[case]()
    path = Path(outdir) / f"{case}.json"
    path.write_text(json.dumps(data, separators=(",", ":"), default=str))
    if "current" in data:
        for v, c in zip(data["bias"], data["current"]):
            print(f"{case} V={v:.1f} top={c['top']:.10e} bot={c['bot']:.10e}")
    else:
        print(case, data["charge"])


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--case":
        one(sys.argv[2], sys.argv[3])
    else:
        outdir = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "tests" / "data" / "devsim"
        outdir.mkdir(parents=True, exist_ok=True)
        for case in ("b1_diode_f128", "b1_diode_f64", "b1_diode_1um_f128", "b3_cap1d"):
            subprocess.run([sys.executable, __file__, "--case", case, str(outdir)], check=True)
