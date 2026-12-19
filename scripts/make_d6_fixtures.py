"""Build the D6 DEVSIM fixtures (tests/data/devsim/d6_*.json) from the research run outputs.

Sources (read only): research/1219/guides/devsim/runs/d6_devsim_{uniform,masked}.json (DEVSIM 2.13.0, parity
q/k/eps0 with eps_Si 11.7, D6 guide sec. 5) and research/1219/golden/out/g6_uniform_profile_y0.csv, g6_meta.json.
Usage: python3 scripts/make_d6_fixtures.py [research_dir]   (default /mnt/project-files/research/1219)
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

R = Path(sys.argv[1] if len(sys.argv) > 1 else "/mnt/project-files/research/1219")
OUT = Path(__file__).resolve().parent.parent / "tests" / "data" / "devsim"
OUT.mkdir(parents=True, exist_ok=True)

for case, contacts in (("uniform", {"left": {"x": "xmin"}, "right": {"x": "xmax"}}),
                       ("masked", {"src": {"x": 0.0, "ylo": 0.0, "yhi": 0.3e-4}, "sub": {"x": 1e-4}})):
    d = json.load(open(R / f"guides/devsim/runs/d6_devsim_{case}.json"))
    x, y = np.array(d["x"]), np.array(d["y"])
    xs, ys = np.unique(x), np.unique(y)
    i, j = np.searchsorted(xs, x), np.searchsorted(ys, y)
    N = np.full((xs.size, ys.size), np.nan)
    psi = np.full_like(N, np.nan)
    N[i, j] = d["N"]
    psi[i, j] = d["psi"]
    assert not np.isnan(N).any() and not np.isnan(psi).any()
    fx = {"constants_mode": "devsim_parity", "eps_si": 11.7, "eps_note": "DEVSIM run used eps = 11.7 * 8.85e-14",
          "eps_abs_F_cm": d["eps"], "devsim": d["version"],
          "source": f"research/1219/guides/devsim/runs/d6_devsim_{case}.json (scripts/d6_devsim_2d.py)",
          "axes": "x = first DEVSIM axis, y = second; arrays [ix][iy]",
          "n_nodes": int(x.size), "x": xs.tolist(), "y": ys.tolist(), "net_doping": N.tolist(), "psi": psi.tolist(),
          "contact_charge": d["Qc"], "contacts": contacts}
    (OUT / f"d6_{case}_{x.size}.json").write_text(json.dumps(fx, separators=(",", ":")))
    print(case, x.size, "nodes")

rows = list(csv.reader(l for l in open(R / "golden/out/g6_uniform_profile_y0.csv") if not l.startswith("#")))
meta = json.load(open(R / "golden/out/g6_meta.json"))
fx = {"constants_mode": "codata2022", "source": "research/1219/golden/out/g6_uniform_profile_y0.csv, g6_meta.json "
      "(golden/g6_2d.py: DEVSIM 2.13.0, x = sinh_nodes(2 um, 405, sinh_k(2 um, 135, 2 nm)), y = 0..1 um step 0.1 um)",
      "x_printed": [float(r[0]) for r in rows[1:]], "psi_y0": [float(r[1]) for r in rows[1:]],
      "printed_digits": 13, "meta_uniform": meta.get("uniform", {})}
(OUT / "g6_uniform_profile_y0.json").write_text(json.dumps(fx, separators=(",", ":")))
print("g6 uniform", len(rows) - 1)
