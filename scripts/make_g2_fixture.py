"""Build tests/data/devsim/g2_pn_equilibrium[_parity].json from the golden DEVSIM run (research/1219/golden/out, g2_*).

Golden run: DEVSIM 2.13.0 CreateSiliconPotentialOnly, abrupt 1e16/1e17 junction, [-2, 2] um, 300 K, both
constants modes (codata: eps_Si 11.7; parity: DEVSIM's own values, eps_Si 11.1; n_i 1e10 in both), tolerances 1e-14. Two node sets:
  sinh3: M intervals, x = 2e-4 sinh(k s)/sinh(k), k from sinh_k(2e-4, 135, 2e-7), junction at a face midpoint;
         scalars for M = 135 ... 10935 and node potentials of M = 10935 (stored every 27th node = the M = 405 nodes).
  f11:   tcad-plan F11 node set (1201 nodes, node on x = 0 carrying N_D, DEVSIM node-doping convention); all nodes.
Run from the repo root:  python3 scripts/make_g2_fixture.py [path/to/golden/out]
"""
import csv
import json
import sys
from pathlib import Path

GOLD = Path(sys.argv[1] if len(sys.argv) > 1 else "/mnt/project-files/research/1219/golden/out")
OUT = Path(__file__).resolve().parent.parent / "tests" / "data" / "devsim" / "g2_pn_equilibrium.json"


def profile(name, step=1):
    with open(GOLD / name) as fh:
        rows = [r for r in csv.reader(fh) if r and not r[0].startswith("#")][1:]
    return [float(r[0]) for r in rows][::step], [float(r[1]) for r in rows][::step]


meta = json.load(open(GOLD / "g2_meta.json"))
MODES = {"codata": ("codata2022", 11.7, "g2_pn_equilibrium.json"),
         "parity": ("devsim_parity", 11.1, "g2_pn_equilibrium_parity.json")}
for gmode, (mode, eps_si, fname) in MODES.items():
    runs = [r for r in meta["runs"] if r["mode"] == gmode]
    xs, ps = profile(f"g2_profile_{gmode}.csv", 27)
    xf, pf = profile(f"g2_profile_f11mesh_{gmode}.csv")
    env = runs[0]["env"]
    fix = {
        "constants_mode": mode,
        "source": f"research/1219/golden/out g2_meta.json, g2_profile_{gmode}.csv, g2_profile_f11mesh_{gmode}.csv "
                  f"(DEVSIM {env['devsim']}, {env['devsim_solver']}, absolute/relative error 1e-14)",
        "device": {"NA": 1e16, "ND": 1e17, "domain_cm": [-2e-4, 2e-4], "T": 300.0, "eps_si": eps_si, "ni": 1e10},
        "mesh": {"sinh3": {"half": 2e-4, "M0": 135, "h_min0": 2e-7,
                           "levels": [r["M"] for r in runs if r["kind"] == "sinh3"]},
                 "f11": {"length": 4e-4, "n": 1201, "h0": 2e-8, "node_on_junction": "carries N_D"}},
        "scalars": [{k: r[k] for k in ("kind", "M", "nodes", "Vbi_num", "Emax", "x_Emax", "psi_x0", "psi_left",
                                        "psi_right", "Vt")} for r in runs],
        "psi_sinh3_M10935_every27": {"x": xs, "psi": ps},
        "psi_f11": {"x": xf, "psi": pf},
        "precision_note": "profiles printed with 13 significant digits (%.12e)",
    }
    out = OUT.parent / fname
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as fh:
        json.dump(fix, fh)
    print(out, out.stat().st_size, "bytes")
