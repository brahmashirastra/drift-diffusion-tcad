"""Build tests/data/devsim/g5_mos_lf.json from the golden run (research/1219/golden/out/g5_mos_lf_*.csv) and the
DEVSIM base node set of g5_mos_lf.py (m = 1, 455 nodes). Needs DEVSIM only to regenerate the node list:
    DEVSIM_MATH_LIBS="liblapack.so.3:libblas.so.3" python3 -I scripts/make_g5_fixture.py <research/1219 path>
"""
import csv
import json
import os
import sys

R = sys.argv[1] if len(sys.argv) > 1 else "/mnt/project-files/research/1219"
sys.path.insert(0, os.path.join(R, "golden"))
import g5_mos_lf as g

x = g.base_nodes()
i0 = min(range(len(x)), key=lambda i: abs(x[i]))
meta = json.load(open(os.path.join(R, "golden/out/g5_meta.json")))
out = {"source": "research/1219/golden g5_mos_lf.py (DEVSIM 2.13.0, extended precision); C = dQ/dV, 1 mV symmetric",
       "units": {"x_cm": "cm", "VG_ideal": "V (gate bias minus psi_bulk; V_FB = 0)", "C": "C/C_ox"},
       "mesh": {"x_cm": x, "iif": i0}, "modes": {}}
for mode, f in (("codata2022", "g5_mos_lf_codata.csv"), ("devsim_parity", "g5_mos_lf_parity.csv")):
    rows = [r for r in csv.reader(open(os.path.join(R, "golden/out", f))) if r and not r[0].startswith("#")][1:]
    runs = [r for r in meta["runs"] if r["mode"] in (mode, mode.replace("2022", ""), mode.replace("devsim_", "")) and r["m"] == 1]
    out["modes"][mode] = {"constants_mode": mode,
                          "VG_ideal": [float(r[0]) for r in rows], "psi_s_finest": [float(r[1]) for r in rows],
                          "C_m1": [float(r[3]) for r in rows], "C_extrap": [float(r[8]) for r in rows],
                          "C_analytic": [float(r[9]) for r in rows],
                          "VT_m1": runs[0]["VT"] if runs else None}
json.dump(out, open("tests/data/devsim/g5_mos_lf.json", "w"), separators=(",", ":"))
print("nodes", len(x), "iif", i0)
