"""Write src/drift_diffusion_tcad/data/measured_comparison.json: the published measurements of tests/data beside this
package's result for each, for the validation view (`views.validation`).

    python scripts/make_measured_reference.py

The model results come from the same helper functions the measured-data tests use (tests/test_mos_measured.py,
test_sproul_diode.py, test_sproul_temperature.py, test_neugroschel_bgn.py), so the page cannot drift from the tests;
tests/test_views.py recomputes the file. `sigma` is the relative one-sigma of the current, twice that of n_i because the current goes as
n_i squared. The C-V rows hold measurements only: that curve is solved in the view.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "src" / "drift_diffusion_tcad" / "data" / "measured_comparison.json"
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), str(ROOT / "src")]


def _call(fixture):
    """The plain function behind a pytest fixture."""
    fn = getattr(fixture, "__wrapped__", None)
    return (fn or fixture.__pytest_wrapped__.obj)()


def _g(v, n=6):
    return float(f"{float(v):.{n}g}")


def build() -> dict:
    import numpy as np
    import test_mos_measured as mos
    import test_neugroschel_bgn as bgn
    import test_sproul_diode as s300
    import test_sproul_temperature as st

    bk = _call(mos.bk)
    v, c, cox = bk["Vm"], bk["Cm"], bk["cox_a"]

    def worst(shift):                                   # solved at the measured voltages, not interpolated
        return float(np.max(np.abs(mos.curve(bk["tox"], v - shift) - c)) / cox)
    grid = np.round(np.arange(bk["vfb"] - 0.004, bk["vfb"] + 0.00401, 0.0005), 4)
    vfb = float(min(grid, key=worst))
    cells = []
    for r, i0 in _call(s300.cells):
        cells.append({"rho": r["rho_ohmcm"], "N_A": _g(r["NA_cm3"]), "T": 300.0, "measured": _g(float(r["I01_A"]) - s300.I0E),
                      "model": _g(i0), "sigma": _g(2 * float(r["ni_sig"]) / float(r["ni_cm3"]), 4)})
    warm = []
    for r, i0 in _call(st.cells):
        t = float(r["T_K"])
        warm.append({"rho": r["rho_ohmcm"], "T": t, "measured": _g(float(r["I01_A"]) - st.I0E[int(t)]), "model": _g(i0),
                     "sigma": _g(2 * float(r["u_ni_cm3"]) / float(r["ni_cm3"]), 4)})
    heavy = [{"device": d, "T": _g(t), "measured": _g(m), "model": _g(r1 * m), "without_bgn": _g(r0 * m)} for d, t, m, r0, r1 in _call(bgn.results)]
    return {"cv": {"t_ox_nm": _g(bk["tox"] * 1e7), "v_fb": vfb, "n_sub_cm3": 4.55e15, "c_ox_pF": _g(cox * 1e12), "area_cm2": _g(mos.AREA),
                   "points": [[_g(a), _g(b * 1e12)] for a, b in zip(v, c)]},
            "cells_300K": cells, "cells_T": warm, "heavy": {"band": _g(math.exp(2 * math.hypot(0.23, 0.30))), "rows": heavy}}


if __name__ == "__main__":
    data = build()
    text = json.dumps(data, indent=1)
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(text + "\n", encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}: " + ", ".join(f"{k} {len(v.get('points') or v.get('rows')) if isinstance(v, dict) else len(v)}" for k, v in data.items()), "v_fb", data["cv"]["v_fb"])
