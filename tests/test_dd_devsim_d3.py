"""D3 diode against DEVSIM 2.13.0 extended-precision curves (spec D3/D4; golden/MANIFEST.md row "D3 diode").

Rows: test_dd_devsim_d3_curve (all 80 biases 0.01-0.8 V, both constants modes, SRH off / tau 1e-5 / tau 1e-8, and
parity tau 1e-8 with physics.ModelSet Caughey-Thomas, Masetti (P/B) and constant mobility + Dziewior Auger,
class T9a: relative 1e-9 on the terminal current; measured agreement 3.6e-13 to 4.8e-13), test_d3_fixture_mode_refused
(T8: a fixture whose constants mode differs from the run is refused).
Fixtures: tests/data/devsim/g3_d3_*_m135.json made by scripts/make_d3_devsim_fixtures.py from golden/out.
"""
import json
import math
from pathlib import Path

import numpy as np
import pytest
from tolerance import assert_T9a_current

from drift_diffusion_tcad.constants import check_mode, get_constants
from drift_diffusion_tcad.dd import ConstantMobility, Recombination, sweep
from drift_diffusion_tcad.errors import ModeMismatchError
from drift_diffusion_tcad.mesh.grid1d import Mesh1D
from drift_diffusion_tcad.physics.models import ModelSet
from drift_diffusion_tcad.structure import Contact, Device1D

DATA = Path(__file__).parent / "data" / "devsim"
CASES = sorted(p.name for p in DATA.glob("g3_d3_*_m135.json"))


def _sinh_k(half, M0, hmin):
    k = 1.0
    for _ in range(300):
        k = math.asinh(half * k * (2.0 / M0) / hmin)
    return k


def _device(fx):
    m = fx["mesh"]
    M, half = m["intervals"], m["half"]
    k = _sinh_k(*m["k_from"])
    x = half * np.sinh(k * np.linspace(-1, 1, M + 1)) / math.sinh(k)
    x[0], x[-1] = -half, half
    return Device1D(Mesh1D(x), np.where(x < 0, 0, 1e17), np.where(x < 0, 1e16, 0),
                    [Contact("top", 0), Contact("bot", M)])


@pytest.mark.medium
@pytest.mark.parametrize("name", CASES)
def test_dd_devsim_d3_curve(name):
    fx = json.loads((DATA / name).read_text())
    consts = get_constants(fx["constants_mode"])
    check_mode(fx["constants_mode"], consts)
    tau = fx["tau"]
    if "modelset" in fx:
        models = ModelSet(tau_n=tau, tau_p=tau, **fx["modelset"])
    else:
        models = (Recombination(tau, tau), ConstantMobility(*fx["mobility"]))
    rs = sweep(_device(fx), "top", fx["bias"], consts, models=models, step=0.05)
    J = np.array([r.current["top"] for r in rs])
    assert_T9a_current(J, np.array(fx["current"]))


def test_d3_fixture_mode_refused():
    fx = json.loads((DATA / CASES[0]).read_text())
    other = "devsim_parity" if fx["constants_mode"] == "codata2022" else "codata2022"
    with pytest.raises(ModeMismatchError):
        check_mode(fx["constants_mode"], get_constants(other))
