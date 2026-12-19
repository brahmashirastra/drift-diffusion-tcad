"""Reviewer blind cases: DEVSIM 2.13.0 (extended precision) on devices no agent tuned against.

Usage: python3 -I blind_devsim.py <case> > out.json
case A: p+ 1e18 (x < 0) / n 1e15 (x >= 0), [-1, 3] um, 801 uniform nodes (junction on a node, DEVSIM's
        ifelse convention: x = 0 carries donors), parity constants, Masetti (P donors / B holes, total doping on
        the edge), SRH tau 1e-7, forward sweep 0 .. 0.6 V on the p contact.
case B: same doping as A but constant mobility 400/200 and tau 3e-6, 0 .. 0.7 V, and n+ 1e19 back side region
        (x > 2.5 um) to test a three-level profile.
Built from research/1219/golden/g3_dd1d.py (same equation set), only the device differs.
"""
import json
import math
import os
import sys

sys.path.insert(0, "/mnt/project-files/research/1219/golden")
os.environ.setdefault("DEVSIM_MATH_LIBS", "liblapack.so.3:libblas.so.3")
import golden_common as g  # noqa: E402
import g3_dd1d as g3  # noqa: E402

CASES = {
    "A": dict(xs=[-1e-4 + 4e-4 * i / 800 for i in range(801)], acc="ifelse(x < 0, 1e18, 0)",
              don="ifelse(x < 0, 0, 1e15)", mob="masetti", tau=1e-7, bias=[0.1 * i for i in range(7)]),
    "B": dict(xs=[-1e-4 + 4e-4 * i / 800 for i in range(801)], acc="ifelse(x < 0, 1e18, 0)",
              don="ifelse(x < 0, 0, ifelse(x > 2.5e-4, 1e19, 1e15))", mob="const", tau=3e-6,
              bias=[0.1 * i for i in range(8)]),
}


def run(case):
    import devsim as ds
    import devsim.python_packages.simple_physics as sp
    from devsim.python_packages.model_create import (CreateEdgeModel, CreateEdgeModelDerivatives, CreateNodeModel,
                                                     CreateNodeModelDerivative, CreateSolution,
                                                     EnsureEdgeFromNodeModelExists)
    from devsim.python_packages.simple_dd import CreateBernoulli
    cfg = CASES[case]
    g.set_mode("parity")
    g.extended(True)
    xs = [round(v, 15) for v in cfg["xs"]]
    xs[200] = 0.0
    dev, reg = "D", "R"
    g.build_mesh_1d("m", xs, {"top": xs[0], "bot": xs[-1]}, [(reg, "Si", "top", "bot")],
                    [("top", "top", "metal"), ("bot", "bot", "metal")])
    ds.create_device(mesh="m", device=dev)
    sp.SetSiliconParameters(dev, reg, 300.0)
    for t in ("taun", "taup"):
        ds.set_parameter(device=dev, region=reg, name=t, value=float(cfg["tau"]))
    CreateNodeModel(dev, reg, "Acceptors", cfg["acc"])
    CreateNodeModel(dev, reg, "Donors", cfg["don"])
    CreateNodeModel(dev, reg, "NetDoping", "Donors-Acceptors")
    CreateSolution(dev, reg, "Potential")
    sp.CreateSiliconPotentialOnly(dev, reg)
    for ct in ("top", "bot"):
        ds.set_parameter(device=dev, name=sp.GetContactBiasName(ct), value=0.0)
        sp.CreateSiliconPotentialOnlyContact(dev, reg, ct)
    ds.solve(type="dc", absolute_error=1e-14, relative_error=1e-14, maximum_iterations=60)
    CreateSolution(dev, reg, "Electrons")
    CreateSolution(dev, reg, "Holes")
    ds.set_node_values(device=dev, region=reg, name="Electrons", init_from="IntrinsicElectrons")
    ds.set_node_values(device=dev, region=reg, name="Holes", init_from="IntrinsicHoles")
    sp.CreatePE(dev, reg)
    CreateBernoulli(dev, reg)
    U = "(Electrons*Holes - n_i^2)/(taup*(Electrons + n1) + taun*(Holes + p1))"
    for nm, ex in (("USRH", U), ("ElectronGeneration", "-ElectronCharge * USRH"),
                   ("HoleGeneration", "+ElectronCharge * USRH")):
        CreateNodeModel(dev, reg, nm, ex)
        for v in ("Electrons", "Holes"):
            CreateNodeModelDerivative(dev, reg, nm, ex, v)
    CreateNodeModel(dev, reg, "Ntot", "Donors+Acceptors+1")
    EnsureEdgeFromNodeModelExists(dev, reg, "Ntot")
    CreateEdgeModel(dev, reg, "Ne", "0.5*(Ntot@n0+Ntot@n1)")
    if cfg["mob"] == "const":
        mln, mlp = "mu_n", "mu_p"
    else:
        mln, mlp = g3.masetti_str("Ne", "P"), g3.masetti_str("Ne", "B")
    CreateEdgeModel(dev, reg, "mun_e", mln)
    CreateEdgeModel(dev, reg, "mup_e", mlp)
    Jn = ("ElectronCharge*mun_e*EdgeInverseLength*V_t*kahan3(Electrons@n1*Bern01, Electrons@n1*vdiff,"
          " -Electrons@n0*Bern01)")
    Jp = "-ElectronCharge*mup_e*EdgeInverseLength*V_t*kahan3(Holes@n1*Bern01, -Holes@n0*Bern01, -Holes@n0*vdiff)"
    CreateEdgeModel(dev, reg, "ElectronCurrent", Jn)
    CreateEdgeModel(dev, reg, "HoleCurrent", Jp)
    for v in ("Electrons", "Potential", "Holes"):
        CreateEdgeModelDerivatives(dev, reg, "ElectronCurrent", Jn, v)
        CreateEdgeModelDerivatives(dev, reg, "HoleCurrent", Jp, v)
    CreateNodeModel(dev, reg, "NCharge", "-ElectronCharge * Electrons")
    CreateNodeModelDerivative(dev, reg, "NCharge", "-ElectronCharge * Electrons", "Electrons")
    CreateNodeModel(dev, reg, "PCharge", "ElectronCharge * Holes")
    CreateNodeModelDerivative(dev, reg, "PCharge", "ElectronCharge * Holes", "Holes")
    ds.equation(device=dev, region=reg, name="ElectronContinuityEquation", variable_name="Electrons",
                time_node_model="NCharge", edge_model="ElectronCurrent", variable_update="positive",
                node_model="ElectronGeneration")
    ds.equation(device=dev, region=reg, name="HoleContinuityEquation", variable_name="Holes",
                time_node_model="PCharge", edge_model="HoleCurrent", variable_update="positive",
                node_model="HoleGeneration")
    for ct in ("top", "bot"):
        sp.CreateSiliconDriftDiffusionAtContact(dev, reg, ct)
    tol = dict(absolute_error=1.0, relative_error=1e-13, maximum_iterations=80)
    ds.solve(type="dc", **tol)
    out = {"case": case, "x": xs, "constants_mode": "devsim_parity", "bias": [], "I_top": [], "I_bot": [],
           "psi0": list(ds.get_node_model_values(device=dev, region=reg, name="Potential"))}
    vprev = 0.0
    for V in cfg["bias"]:
        n = max(1, int(math.ceil(abs(V - vprev) / 0.05 - 1e-9)))
        for k in range(1, n + 1):
            ds.set_parameter(device=dev, name=sp.GetContactBiasName("top"), value=vprev + (V - vprev) * k / n)
            ds.solve(type="dc", **tol)
        vprev = V
        it = sum(ds.get_contact_current(device=dev, contact="top", equation=e)
                 for e in ("ElectronContinuityEquation", "HoleContinuityEquation"))
        ib = sum(ds.get_contact_current(device=dev, contact="bot", equation=e)
                 for e in ("ElectronContinuityEquation", "HoleContinuityEquation"))
        out["bias"].append(V)
        out["I_top"].append(it)
        out["I_bot"].append(ib)
    out["env"] = g.env_info()
    return out


if __name__ == "__main__":
    res = run(sys.argv[1])
    open(sys.argv[2], "w").write(json.dumps(res))
