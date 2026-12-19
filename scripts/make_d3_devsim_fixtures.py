"""Convert research/1219/golden/out/g3_d3_<mode>_<tau>.csv (DEVSIM 2.13.0, extended precision) to compact JSON
fixtures for tests/test_dd_devsim_d3.py (mesh 135 intervals of the nested sinh family, k from sinh_k(2e-4, 135, 2e-7)).
Run from the repo root: python3 scripts/make_d3_devsim_fixtures.py [golden_out_dir]"""
import json
import sys
from pathlib import Path

import numpy as np

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else "/mnt/project-files/research/1219/golden/out")
OUT = Path(__file__).resolve().parent.parent / "tests" / "data" / "devsim"
OUT.mkdir(parents=True, exist_ok=True)
for mode, cm in (("codata", "codata2022"), ("parity", "devsim_parity")):
    for lab, tau in (("srhoff", None), ("tau1e-5", 1e-5), ("tau1e-8", 1e-8)):
        f = SRC / f"g3_d3_{mode}_{lab}.csv"
        d = np.genfromtxt(f, delimiter=",", names=True, skip_header=1)
        fx = {"constants_mode": cm,
              "source": f"research/1219/golden/out/{f.name} (DEVSIM 2.13.0 extended precision, g3_dd1d.py d3)",
              "mesh": {"family": "sinh", "half": 2e-4, "intervals": 135, "k_from": [2e-4, 135, 2e-7],
                       "doping": "N_A 1e16 for x < 0, N_D 1e17 for x >= 0 (node values)"},
              "tau": tau, "mobility": [400.0, 200.0], "contact": "top (x = -2 um, p side)",
              "bias": [float(v) for v in d["V"][1:]], "current": [float(v) for v in d["I_top_mesh135"][1:]]}
        (OUT / f"g3_d3_{mode}_{lab}_m135.json").write_text(json.dumps(fx, separators=(",", ":")))
        print("wrote", f"g3_d3_{mode}_{lab}_m135.json")
# model variants (parity, tau 1e-8): Caughey-Thomas, Masetti (P electrons, B holes), constant mobility + Auger
for var, model in (("ct", {"mobility": "caughey_thomas"}), ("masetti", {"mobility": "masetti"}),
                   ("auger", {"mobility": "constant", "auger": True})):
    f = SRC / f"g3_d3_parity_tau1e-8_{var}.csv"
    d = np.genfromtxt(f, delimiter=",", names=True, skip_header=1)
    fx = {"constants_mode": "devsim_parity",
          "source": f"research/1219/golden/out/{f.name} (DEVSIM 2.13.0 extended precision, g3_dd1d.py d3)",
          "mesh": {"family": "sinh", "half": 2e-4, "intervals": 135, "k_from": [2e-4, 135, 2e-7],
                   "doping": "N_A 1e16 for x < 0, N_D 1e17 for x >= 0 (node values)"},
          "tau": 1e-8, "modelset": model, "contact": "top (x = -2 um, p side)",
          "bias": [float(v) for v in d["V"][1:]], "current": [float(v) for v in d["I_top_mesh135"][1:]]}
    (OUT / f"g3_d3_parity_tau1e-8_{var}_m135.json").write_text(json.dumps(fx, separators=(",", ":")))
    print("wrote", f"g3_d3_parity_tau1e-8_{var}_m135.json")
