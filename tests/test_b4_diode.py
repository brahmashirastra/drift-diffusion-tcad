"""D7 parity B4-D: 0.1 um 1e18/1e18 diode with Masetti and Masetti + Canali (plain edge field) mobility in the SG
flux, against DEVSIM 2.13.0 with the same model strings (research/1219/guides/D7.md sec. 6; SPEC D7 block).

Fixtures (tests/data/devsim/, made by benchmarks/devsim/b4_mobility.py, devsim_parity constants, DEVSIM's own node set
of 465 nodes, acceptors on the top side, step(0) = 1 so the junction node is compensated, tau 1e-8 s):
- b4_diode_<mob>_eq2.json: extended precision (top and bottom currents agree to ~1e-16): T9a, 1e-9 relative at every
  bias 0.3-0.8 V.
- b4_diode_masetti_eq2_f64.json: DEVSIM double precision, which prints the SPEC values (3.420748271028732e-04 at 0.4 V,
  1.3350199932391397e-02 at 0.5 V, harvest D7-13) exactly; its top-bottom spread is 1.3e-4 at 0.4 V, so the SPEC row
  test_b4_diode uses T9b (max(1e-6 |I|, 10 x spread)), compared only where the spread is below 1e-3.
Current sign: BiasResult.current['top'] flows from the contact into the device; DEVSIM's top current has the same sign.
"""
import json
from pathlib import Path

import numpy as np
import pytest
from tolerance import assert_rel, assert_T9a_current, assert_T9b

from drift_diffusion_tcad.constants import check_mode, get_constants
from drift_diffusion_tcad.dd.solve import build_system, sweep
from drift_diffusion_tcad.mesh.grid1d import Mesh1D
from drift_diffusion_tcad.physics.mobility import FieldMobilityWarning
from drift_diffusion_tcad.physics.models import ModelSet
from drift_diffusion_tcad.structure import Contact, Device1D

DATA = Path(__file__).parent / "data" / "devsim"
PAR = get_constants("devsim_parity")
XJ = 0.5e-5


def _fixture(name):
    fx = json.loads((DATA / name).read_text())
    check_mode(fx["constants_mode"], PAR)
    return fx


def _device(fx):
    x = np.asarray(fx["x"], float)
    Na = np.where(x <= XJ, 1e18, 0.0)
    Nd = np.where(x >= XJ, 1e18, 0.0)
    return Device1D(Mesh1D(x), Nd=Nd, Na=Na, contacts=[Contact("top", 0), Contact("bot", len(x) - 1)])


def _models(mob):
    if mob == "const":
        return ModelSet(mobility="constant", tau_n=1e-8, tau_p=1e-8)
    if mob == "masetti":
        return ModelSet(mobility="masetti", tau_n=1e-8, tau_p=1e-8)
    return ModelSet(mobility="masetti", tau_n=1e-8, tau_p=1e-8, field_mobility="canali", canali_set="eq2")


def _run(fx, mob, vmin=0.3):
    rows = [r for r in fx["rows"] if r[0] >= vmin]
    with pytest.warns(FieldMobilityWarning) if mob == "canaliE" else _null():
        res = sweep(_device(fx), "top", [r[0] for r in rows], PAR, models=_models(mob))
    return rows, np.array([r.current["top"] for r in res])


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


@pytest.mark.parametrize("mob", ["const", "masetti", "canaliE"])
def test_b4_diode_extended(mob):
    fx = _fixture(f"b4_diode_{mob}_eq2.json")
    assert fx["extended"] is True and len(fx["x"]) == 465
    rows, J = _run(fx, mob)
    ref = np.array([r[1] for r in rows])
    assert_rel([r[2] for r in rows], -ref, 1e-12, "DEVSIM top/bottom")   # fixture self-check
    assert_T9a_current(J, ref)


def test_b4_diode():
    """SPEC row: 0.4 and 0.5 V against DEVSIM's double-precision currents (harvest D7-13), T9b."""
    fx = _fixture("b4_diode_masetti_eq2_f64.json")
    assert fx["extended"] is False
    rows = {r[0]: r for r in fx["rows"]}
    # SPEC digits; this regeneration (MKL BLAS) agrees to 2e-13
    assert_rel([rows[0.4][1], rows[0.5][1]], [3.420748271028732e-04, 1.3350199932391397e-02], 1e-12, "fixture")
    _, J = _run(fx, "masetti", vmin=0.4)
    V = [r[0] for r in fx["rows"] if r[0] >= 0.4]
    for v, j in zip(V, J):
        if v not in (0.4, 0.5):
            continue
        top, bot = rows[v][1], rows[v][2]
        spread = abs(top + bot)
        assert spread / abs(top) < 1e-3
        assert_T9b(j, top, spread)


def test_field_mobility_lowers_diode_current():
    # D7 guide P1: plain-field Canali lowers the current about 12.6 % at 0.5 V (DEVSIM, d7_diode_table.out)
    a = _fixture("b4_diode_masetti_eq2.json")
    b = _fixture("b4_diode_canaliE_eq2.json")
    ra = {r[0]: r[1] for r in a["rows"]}
    rb = {r[0]: r[1] for r in b["rows"]}
    assert 0.12 < 1 - rb[0.5] / ra[0.5] < 0.13
    assert 0.06 < 1 - rb[0.3] / ra[0.3] < 0.075


def test_field_mobility_jacobian():
    """Taylor remainder of the assembled residual with Canali edge mobility: ratio 4 per halving (D1 checker)."""
    from drift_diffusion_tcad.dd.solve import equilibrium_state
    from drift_diffusion_tcad.kernels.jacobian_check import taylor_ratios
    fx = _fixture("b4_diode_canaliE_eq2.json")
    with pytest.warns(FieldMobilityWarning):
        system, _ = build_system(_device(fx), PAR, _models("canaliE"))
    assert system.field_on
    u, n, p = equilibrium_state(system)
    rng = np.random.default_rng(3)
    u = u + 0.3 * np.linspace(0, 1, u.size)          # a biased-looking potential, not an equilibrium
    z = system.pack(u, n, p)
    dz = np.empty_like(z)
    dz[0::3] = rng.standard_normal(z[0::3].size) * 0.05
    dz[1::3] = rng.standard_normal(z[1::3].size) * 1e-3 * z[1::3]
    dz[2::3] = rng.standard_normal(z[2::3].size) * 1e-3 * z[2::3]
    ufix, nfix, pfix = u.copy(), n.copy(), p.copy()

    def F(zz):
        return system.residual(*system.unpack(zz, ufix, nfix, pfix), jac=False)

    def J(zz):
        return system.residual(*system.unpack(zz, ufix, nfix, pfix), jac=True)[1]

    _, _, r = taylor_ratios(F, J, z, dz, n_halvings=10, h0=1.0)
    ok = np.abs(r - 4.0) <= 0.1
    assert np.any(ok[:-1] & ok[1:]), r      # two consecutive ratios at 4
