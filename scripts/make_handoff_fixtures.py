"""Make the real process-repo handoff files used by the reader tests (tests/data/handoff/).

The device package never imports the process repos (C-22). This script does, once, to write fixtures with the
frozen v0.02 writers (oxidation io.write_structure / write_thermal_history, implant export.export_structure).
Cases follow research/1219/handoff/scripts/gen_files.py (illustrative, not process-of-record), plus one 2D file:

  ox_structure (+ ox_thermal_history.json) : oxidation example recipe example_dry_1000C_export.yaml
  diode_B30k   : B 30 keV 1e14 cm^-2 into n 1e16, TED anneal 950 C 30 min, 0-2 um, 2001 nodes
  chan_B       : p 1e15 + B 20 keV 2e12 cm^-2, 900 C 20 min, oxide thickness from the oxidation case
  mask2d_B     : chan_B depth profile x the gibbons1975 lateral factor at a mask edge (schema 1.1, 2D)

Run (process repos at tag/branch v0.02):
  PYTHONPATH=<implant>/src:<oxidation>/src python3 scripts/make_handoff_fixtures.py tests/data/handoff
"""
import json
import sys
from pathlib import Path

import numpy as np
from implant_diffusion.export import export_structure
from implant_diffusion.lateral import masked_implant_2d
from implant_diffusion.range_tables import build_implant_profile
from implant_diffusion.ted_anneal import anneal_with_ted
from oxidation_kinetics import examples, run_recipe
from oxidation_kinetics.io import write_structure, write_thermal_history

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)

r = run_recipe(examples.path("example_dry_1000C_export.yaml"))
write_thermal_history(r, out / "ox_thermal_history.json")
write_structure(r, out / "ox_structure.h5")
tox = json.loads((out / "ox_thermal_history.json").read_text())["x_oxide_um"][-1]

x = np.linspace(0.0, 2.0, 2001)
c0, info = build_implant_profile(x, "boron", 30.0, 1e14)
c, ted = anneal_with_ted(x, c0, "boron", 950.0, 1800.0, info["Rp_um"] * 1e-4, 1e14)
export_structure({"x_um": x, "species": {"boron": c}, "ted": ted,
                  "background": {"type": "n", "concentration_cm3": 1e16},
                  "implants": {"boron": dict(info, dose_cm2=1e14)},
                  "parameter_sets": {"diffusivity": "icf", "mobility": "caughey_thomas1967"}}, out / "diode_B30k")

x2 = np.linspace(0.0, 1.0, 2001)
c0, info2 = build_implant_profile(x2, "boron", 20.0, 2e12)
c2, ted2 = anneal_with_ted(x2, c0, "boron", 900.0, 1200.0, info2["Rp_um"] * 1e-4, 2e12)
base = {"species": {"boron": c2}, "ted": ted2, "background": {"type": "p", "concentration_cm3": 1e15},
        "oxide_thickness_um": tox, "x_original_surface_um": -0.44 * tox,
        "parameter_sets": {"diffusivity": "icf", "mobility": "caughey_thomas1967"}}
export_structure(dict(base, x_um=x2, implants={"boron": dict(info2, dose_cm2=2e12)}), out / "chan_B")

y = x2[::10]
xl = np.linspace(-0.5, 0.5, 51)
c2d, lat = masked_implant_2d(xl, c2[::10], dR_perp=info2.get("dRp_um", 0.05), source="gibbons1975")
export_structure(dict(base, x_um=xl, y_um=y, species={"boron": c2d}, lateral=lat), out / "mask2d_B")
print("wrote", sorted(p.name for p in out.iterdir()))
