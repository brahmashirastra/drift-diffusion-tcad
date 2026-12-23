"""Reviewer blind DEVSIM cases (not in SPEC; guards against a solver tuned to the SPEC devices). T9a 1e-9.

Devices not used during the build: (A) p+ 1e18 / n 1e15 one-sided diode, [-1, 3] um, 801 uniform nodes, Masetti
(P / B, total doping on the edge), SRH tau 1e-7, 0.1-0.6 V; (B) p+ 1e18 / n 1e15 / n+ 1e19 back region beyond 2.5
um, constant mobility 400/200, tau 3e-6, 0.1-0.7 V. Parity constants. DEVSIM run in extended precision: its two
contact currents agree to 11 digits. Package vs DEVSIM measured 1e-14 relative at every bias (review round 5).
Fixture: tests/data/devsim/review_blind.json, made by scripts/review_blind_devsim.py.
"""
import json
from pathlib import Path

import numpy as np
import pytest
from tolerance import assert_T9a_current

from drift_diffusion_tcad.constants import check_mode, get_constants
from drift_diffusion_tcad.dd import DDOptions, sweep
from drift_diffusion_tcad.mesh.grid1d import Mesh1D
from drift_diffusion_tcad.physics.models import ModelSet
from drift_diffusion_tcad.structure import Contact, Device1D

FIX = json.loads((Path(__file__).parent / "data" / "devsim" / "review_blind.json").read_text())
CASES = {"A": ("masetti", 1e-7), "B": ("constant", 3e-6)}


@pytest.mark.medium
@pytest.mark.parametrize("case", ["A", "B"])
def test_review_blind_diode_parity(case):
    c = get_constants("devsim_parity")
    check_mode(FIX["constants_mode"], c)
    f = FIX["cases"][case]
    x = np.array([-1e-4 + 4e-4 * i / 800 for i in range(801)])
    x = np.round(x, 15)
    x[200] = 0.0
    Na = np.where(x < 0, 1e18, 0.0)
    Nd = np.where(x < 0, 0.0, 1e15) if case == "A" else np.where(x < 0, 0.0, np.where(x > 2.5e-4, 1e19, 1e15))
    dev = Device1D(Mesh1D(x), Nd, Na, [Contact("anode", 0), Contact("cathode", 800)], dopant_n="phosphorus",
                   dopant_p="boron")
    mob, tau = CASES[case]
    rs = sweep(dev, "anode", f["bias"][1:], c, models=ModelSet(mobility=mob, tau_n=tau, tau_p=tau), step=0.05,
               options=DDOptions(tol_update=1e-12))
    J = [r.current["anode"] for r in rs]
    assert_T9a_current(J, f["I_top"][1:])
    assert_T9a_current([-r.current["cathode"] for r in rs], f["I_top"][1:])
