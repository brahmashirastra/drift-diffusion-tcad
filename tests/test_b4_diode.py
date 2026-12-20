"""D7 parity B4-D: 0.1 um 1e18/1e18 diode with Masetti and Masetti + Canali (plain edge field) mobility in the SG
flux, against DEVSIM 2.13.0 with the same model strings (research/1219/guides/D7.md sec. 6; SPEC D7 block).

Fixtures (tests/data/devsim/, made by validation/devsim/b4_mobility.py, devsim_parity constants, DEVSIM's own node set
of 465 nodes, acceptors on the top side, step(0) = 1 so the junction node is compensated, tau 1e-8 s):
- b4_diode_<mob>_eq2.json: extended precision (top and bottom currents agree to ~1e-16): T9a, 1e-9 relative at every
  bias 0.3-0.8 V.
- b4_diode_klaassen_eq2.json, b4_diode_klaassen_eq2_T350.json: DEVSIM's own Klaassen.py (node models, geometric-mean
  edge mobility, As row for every donor) at 300 and 350 K, doping +1 cm^-3 on both species (Klaassen.py divides by
  them); compared with klaassen_set='devsim' at T9a. 350 K is a parity check only (DEVSIM keeps n_i = 1e10).
- b4_diode_klaassen_canaliE_eq2.json: Canali (plain edge field, eq2) on top of DEVSIM's Klaassen edge mobility, with
  the chain rule through d mu / d mu_L (Klaassen depends on n and p).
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


def _device(fx, floor=0.0):
    x = np.asarray(fx["x"], float)
    Na = np.where(x <= XJ, 1e18, 0.0) + floor
    Nd = np.where(x >= XJ, 1e18, 0.0) + floor
    return Device1D(Mesh1D(x), Nd=Nd, Na=Na, contacts=[Contact("top", 0), Contact("bot", len(x) - 1)])


def _models(mob):
    if mob == "const":
        return ModelSet(mobility="constant", tau_n=1e-8, tau_p=1e-8)
    if mob == "masetti":
        return ModelSet(mobility="masetti", tau_n=1e-8, tau_p=1e-8)
    if mob == "klaassen":
        return ModelSet(mobility="klaassen", tau_n=1e-8, tau_p=1e-8, klaassen_set="devsim")
    if mob == "klaassen_canali":
        return ModelSet(mobility="klaassen", tau_n=1e-8, tau_p=1e-8, klaassen_set="devsim", field_mobility="canali")
    return ModelSet(mobility="masetti", tau_n=1e-8, tau_p=1e-8, field_mobility="canali", canali_set="eq2")


def _run(fx, mob, vmin=0.3):
    rows = [r for r in fx["rows"] if r[0] >= vmin]
    consts = PAR.with_T(fx.get("T", 300.0))
    floor = 1.0 if mob.startswith("klaassen") else 0.0
    with pytest.warns(FieldMobilityWarning) if "canali" in mob else _null():
        res = sweep(_device(fx, floor), "top", [r[0] for r in rows], consts, models=_models(mob))
    return rows, np.array([r.current["top"] for r in res])


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


@pytest.mark.parametrize("mob,name", [("const", "const_eq2"), ("masetti", "masetti_eq2"), ("canaliE", "canaliE_eq2"),
                                      ("klaassen", "klaassen_eq2"), ("klaassen", "klaassen_eq2_T350"),
                                      ("klaassen_canali", "klaassen_canaliE_eq2")])
def test_b4_diode_extended(mob, name):
    fx = _fixture(f"b4_diode_{name}.json")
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


@pytest.mark.parametrize("mob", ["canaliE", "klaassen", "klaassen_canali"])
def test_variable_mobility_jacobian(mob):
    """Taylor remainder of the assembled residual with Canali and/or Klaassen edge mobility: ratio 4 per halving
    (D1 checker). Klaassen adds n-p cross terms (dmu_n/dp) to the continuity rows."""
    from drift_diffusion_tcad.dd.solve import equilibrium_state
    from drift_diffusion_tcad.kernels.jacobian_check import taylor_ratios
    fx = _fixture("b4_diode_canaliE_eq2.json")
    with pytest.warns(FieldMobilityWarning) if "canali" in mob else _null():
        system, _ = build_system(_device(fx, 1.0), PAR, _models(mob))
    assert system.variable_mobility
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


@pytest.mark.parametrize("mob", ["klaassen", "klaassen_canali", "canaliE"])
def test_variable_mobility_jacobian_columns(mob):
    """Column-wise check of the Jacobian against central differences on sampled unknowns (u, n and p columns across
    the device), entry by entry. Catches small cross terms (dmu_n/dp in the electron rows) that a residual-norm Taylor
    test cannot see because the minority-flux rows are tiny in the norm."""
    from drift_diffusion_tcad.dd.solve import equilibrium_state
    fx = _fixture("b4_diode_canaliE_eq2.json")
    with pytest.warns(FieldMobilityWarning) if "canali" in mob else _null():
        system, _ = build_system(_device(fx, 1.0), PAR, _models(mob))
    u, n, p = equilibrium_state(system)
    u = u + 0.3 * np.linspace(0, 1, u.size)
    z = system.pack(u, n, p)

    def F(zz):
        return system.residual(*system.unpack(zz, u, n, p), jac=False)

    Jm = system.residual(*system.unpack(z, u, n, p), jac=True)[1].tocsc()
    nodes = np.linspace(2, z.size // 3 - 3, 25).astype(int)
    worst = 0.0
    for k in nodes:
        for var in (0, 1, 2):
            col = 3 * k + var
            h = 1e-6 if var == 0 else 1e-6 * z[col]
            e = np.zeros_like(z)
            e[col] = h
            Fp_, Fm_ = F(z + e), F(z - e)
            fd = (Fp_ - Fm_) / (2 * h)
            an = Jm[:, col].toarray().ravel()
            noise = 1e-14 * np.maximum(np.abs(Fp_), np.abs(Fm_)) / h     # what the difference can resolve
            scale = np.maximum(np.abs(fd), np.abs(an))
            big = (scale > 1e-7 * np.max(scale)) & (scale > 1e3 * noise)
            worst = max(worst, float(np.max(np.abs(fd - an)[big] / scale[big])))
    assert worst < 1e-5, worst
