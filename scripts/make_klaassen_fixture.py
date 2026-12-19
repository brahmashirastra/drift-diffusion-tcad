"""Make tests/data/devsim/klaassen_devsim.json: DEVSIM 2.13.0's own Klaassen.py evaluated on fixed doping and
carrier densities (no solve), four cases x two temperatures, 1e14-1e20 cm^-3.

usage: DEVSIM_MATH_LIBS=/usr/local/lib/libmkl_rt.so.3 python3 scripts/make_klaassen_fixture.py
DEVSIM is a comparison tool only, never a runtime dependency of the package.
"""
import json
from pathlib import Path

import numpy as np

CASES = {"n_type_majority_e": "n", "p_type_majority_h": "p", "p_type_minority_e": "n", "n_type_minority_h": "p"}


def run_devsim(temps=(300.0, 350.0), stride=5):
    import devsim as ds
    from devsim.python_packages.Klaassen import Klaassen_Mobility, Set_Mobility_Parameters
    dev, reg = "kl", "r"
    if dev not in ds.get_device_list():
        ds.create_1d_mesh(mesh="klm")
        ds.add_1d_mesh_line(mesh="klm", pos=0, ps=1e-6, tag="a")
        ds.add_1d_mesh_line(mesh="klm", pos=1e-4, ps=1e-6, tag="b")
        ds.add_1d_contact(mesh="klm", name="a", tag="a", material="metal")
        ds.add_1d_contact(mesh="klm", name="b", tag="b", material="metal")
        ds.add_1d_region(mesh="klm", material="Si", region=reg, tag1="a", tag2="b")
        ds.finalize_mesh(mesh="klm")
        ds.create_device(mesh="klm", device=dev)
    x = np.array(ds.get_node_model_values(device=dev, region=reg, name="x"))
    N = 10 ** (14 + 6 * x / 1e-4)
    small = 1e4
    out = []
    for T in temps:
        for name, car in CASES.items():
            ND, NA, n, p = {"n_type_majority_e": (N, 1.0, N, small), "p_type_majority_h": (1.0, N, small, N),
                            "p_type_minority_e": (1.0, N, small, N), "n_type_minority_h": (N, 1.0, N, small)}[name]
            vals = {}
            for nm, v in (("Donors", ND), ("Acceptors", NA), ("Electrons", n), ("Holes", p)):
                arr = np.broadcast_to(np.asarray(v, float), x.shape).astype(float)
                vals[nm] = arr
                ds.node_solution(device=dev, region=reg, name=nm)
                ds.set_node_values(device=dev, region=reg, name=nm, values=list(arr))
            ds.set_parameter(device=dev, region=reg, name="T", value=T)
            Set_Mobility_Parameters(dev, reg)
            Klaassen_Mobility(dev, reg)
            mu = np.array(ds.get_node_model_values(device=dev, region=reg,
                                                   name="mu_bulk_%s_Node" % ("e" if car == "n" else "h")))
            sl = slice(None, None, stride)
            out.append(dict(name=f"{name}_T{T:g}", carrier=car, T=T, N_D=vals["Donors"][sl].tolist(),
                            N_A=vals["Acceptors"][sl].tolist(), n=vals["Electrons"][sl].tolist(),
                            p=vals["Holes"][sl].tolist(), mu_devsim=mu[sl].tolist()))
    return out


def _devsim_version():
    from importlib.metadata import version
    return version("devsim")


if __name__ == "__main__":
    import devsim
    cases = run_devsim()
    fx = dict(constants_mode="none (model only)", source=f"DEVSIM {_devsim_version()} "
              "python_packages/Klaassen.py, Set_Mobility_Parameters + Klaassen_Mobility, node models",
              note="klaassen_set='devsim' reproduces it (As row for all donors, N_ref1,h 2.2e17, s1 0.892333)",
              cases=cases)
    p = Path(__file__).resolve().parents[1] / "tests" / "data" / "devsim" / "klaassen_devsim.json"
    p.write_text(json.dumps(fx, indent=0))
    print("wrote", p, sum(len(c["mu_devsim"]) for c in cases), "values")
