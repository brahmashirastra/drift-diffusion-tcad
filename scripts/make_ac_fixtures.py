"""Write the D8 AC fixtures tests/data/devsim/ac_ssac_diode.json and ac_mos.json (owner d8-cv).

Sources (DEVSIM 2.13.0 runs, research/1219):
- golden/out/g8_ssac_C.csv: C_top on DEVSIM's own CreateMesh2 node set (column C_top_m1), ssac_diode.py device
  (0.1 um, 1e18/1e18 abrupt, compensated junction node, tau 1e-5, devsim_parity constants), 1 Hz.
- the node set itself: DEVSIM create_1d_mesh lines (0, ps 1e-7), (0.5e-5, ps 1e-8), (1e-5, ps 1e-7), read back with
  get_node_model_values(name="x") (regenerated here when DEVSIM imports, else read from --nodes).
- cv/devsim/devsim_mos_ac.json + mos_mesh.json: DEVSIM drift-diffusion MOS AC sweep (p 1e17, 10 nm, parity).
Usage: python3 scripts/make_ac_fixtures.py /path/to/research/1219
"""
import csv
import json
import os
import sys


def ssac_nodes():
    import devsim as ds
    ds.create_1d_mesh(mesh="tmp")
    ds.add_1d_mesh_line(mesh="tmp", pos=0, ps=1e-7, tag="top")
    ds.add_1d_mesh_line(mesh="tmp", pos=0.5e-5, ps=1e-8, tag="mid")
    ds.add_1d_mesh_line(mesh="tmp", pos=1e-5, ps=1e-7, tag="bot")
    ds.add_1d_contact(mesh="tmp", name="top", tag="top", material="metal")
    ds.add_1d_contact(mesh="tmp", name="bot", tag="bot", material="metal")
    ds.add_1d_region(mesh="tmp", material="Si", region="r", tag1="top", tag2="bot")
    ds.finalize_mesh(mesh="tmp")
    ds.create_device(mesh="tmp", device="tmp")
    return list(ds.get_node_model_values(device="tmp", region="r", name="x"))


def main(root, nodes_json=None):
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests", "data", "devsim")
    x = json.load(open(nodes_json)) if nodes_json else ssac_nodes()
    with open(os.path.join(root, "golden", "out", "g8_ssac_C.csv")) as fh:
        rows = [r for r in csv.reader(fh) if r and not r[0].startswith("#")]
    hdr, data = rows[0], rows[1:]
    iv, ic = hdr.index("V"), hdr.index("C_top_m1")
    fx = {"constants_mode": "devsim_parity", "source": "DEVSIM 2.13.0 ssac_diode.py device; research/1219/golden/out/"
          "g8_ssac_C.csv column C_top_m1 (DEVSIM's own nodes); C = Im(I_V1)/(-2 pi f), f = 1 Hz",
          "mesh": {"x_cm": x, "junction_cm": 0.5e-5, "doping": "Na 1e18 for x <= xj, Nd 1e18 for x >= xj (node "
                                                                       "values; junction node compensated)"},
          "tau_s": 1e-5, "f_Hz": 1.0, "bias": [float(r[iv]) for r in data], "C_F_cm2": [float(r[ic]) for r in data]}
    json.dump(fx, open(os.path.join(out, "ac_ssac_diode.json"), "w"), indent=0)
    d = json.load(open(os.path.join(root, "cv", "devsim", "devsim_mos_ac.json")))
    m = json.load(open(os.path.join(root, "cv", "devsim", "mos_mesh.json")))
    fm = {"constants_mode": "devsim_parity", "source": "DEVSIM 2.13.0 drift-diffusion MOS AC, research/1219/cv/devsim/"
          "devsim_mos_ac.py (gate circuit node; dc seeded from Poisson-Boltzmann); C = gate C per area",
          "mesh": {"x_ox_cm": m["ox"], "x_si_cm": m["si"]}, "NA": 1e17, "tox_cm": 1e-6, "tau_s": 1e-5,
          "VG_devsim": d["VG"], "VG_convention": "DEVSIM gate potential = VG with the body Fermi level at 0; our "
          "V_G = VG - psi_bulk (phi_ms = 0)", "f_Hz": d["freqs"], "C_F_cm2": d["C"], "C_reliable": d["C_reliable"],
          "C_qs_lf": d["C_qs_lf"]}
    json.dump(fm, open(os.path.join(out, "ac_mos.json"), "w"), separators=(",", ":"))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
