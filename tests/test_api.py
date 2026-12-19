"""Top-level API wiring (ch04 sec. Public API): the entry points exist and route to the modules (T8)."""
import numpy as np

import drift_diffusion_tcad as ddt
from drift_diffusion_tcad.dd import plan_diode
from drift_diffusion_tcad.structure import BiasResult, Result


def test_entry_points_exist():
    for name in ("get_constants", "solve_equilibrium", "solve_bias", "mos_cv", "read_structure", "__version__"):
        assert hasattr(ddt, name)


def test_solve_equilibrium_and_bias_route():
    c = ddt.get_constants()
    dev = plan_diode(201, junction="node")
    eq = ddt.solve_equilibrium(dev, c)
    assert isinstance(eq, Result) and eq.provenance["constants_mode"] == "codata2022"
    r = ddt.solve_bias(dev, {"anode": 0.3}, c)
    assert isinstance(r, BiasResult)
    assert r.current["anode"] > 0 and np.isclose(r.current["anode"], -r.current["cathode"], rtol=1e-9)
