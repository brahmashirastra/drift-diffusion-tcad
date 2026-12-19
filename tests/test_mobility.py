"""D3 low-field mobility (specs/D3_dd1d.md; tcad-plan vol1 ch04 tab:dd-mob) and the v1.1 low-field models.

SPEC rows (research/1219/tests/SPEC.md, D3 block): test_ct_mobility (T2), test_masetti_mobility (T2, full D7-01
table at 1e-12 rel as a formula check), test_masetti_cs_effect (<= 1.9 %), test_mobility_uses_total_doping (T2),
test_mobility_zero_doping (T2). Extra: refusals (T8), Arora limits (independent derivation from the printed form),
Klaassen against the models run's independent script (T2) and against DEVSIM's own Klaassen.py (fixture, 1e-13).

Expected numbers and where they come from:
- CT 1280.4 / 476.6 (1e15), 248.3 / 96.5 (1e18): harvest D3-15 (own calc from registry dev.ct.*, VERIFIED).
- Masetti 1e18: B 160.31, As 283.78, P 276.96; table 1e15-1e20: harvest D7-01 (guides/scripts/mobility_ref.py).
- Total vs net doping: harvest D3-19 (d3_models.py). Zero doping: harvest D3-18.
- Klaassen P/B set: models-report sec. 2 own calc (models/scripts/mobmodels.py, a separate implementation).
"""
import json
from pathlib import Path

import numpy as np
import pytest
from tolerance import assert_rel, assert_T2

from drift_diffusion_tcad.errors import RefusalError
from drift_diffusion_tcad.physics import mobility as mob

DATA = Path(__file__).parent / "data"


def test_ct_mobility():
    assert_T2(mob.caughey_thomas(1e15, "n"), "1280.4")
    assert_T2(mob.caughey_thomas(1e15, "p"), "476.6")
    assert_T2(mob.caughey_thomas(1e18, "n"), "248.3")
    assert_T2(mob.caughey_thomas(1e18, "p"), "96.5")


def test_ct_parameters_transcribed():
    # T1 against dev.ct.* (caughey1967 Table I, printed p.2192)
    assert mob.CAUGHEY_THOMAS["n"] == (1330.0, 65.0, 0.72, 8.5e16)
    assert mob.CAUGHEY_THOMAS["p"] == (495.0, 47.7, 0.76, 6.3e16)


def test_masetti_parameters_transcribed():
    # T1 against dev.masetti.* (masetti1983 Table I, printed p.766; boron alpha, p_c = Thurber 1980b Table III)
    assert mob.MASETTI["arsenic"] == dict(mu0=52.2, mu_max=1417.0, mu1=43.4, C_r=9.68e16, C_s=3.43e20, alpha=0.680,
                                          beta=2.00, p_c=0.0)
    assert mob.MASETTI["phosphorus"] == dict(mu0=68.5, mu_max=1414.0, mu1=56.1, C_r=9.20e16, C_s=3.41e20,
                                             alpha=0.711, beta=1.98, p_c=0.0)
    assert mob.MASETTI["boron"] == dict(mu0=44.9, mu_max=470.5, mu1=29.0, C_r=2.23e17, C_s=6.10e20, alpha=0.719,
                                        beta=2.00, p_c=9.23e16)


def test_masetti_mobility():
    assert_T2(mob.masetti(1e18, "p"), "160.31")
    assert_T2(mob.masetti(1e18, "n", "arsenic"), "283.78")
    assert_T2(mob.masetti(1e18, "n", "phosphorus"), "276.96")
    N = [1e15, 1e16, 1e17, 1e18, 1e19, 1e20]
    table = {  # harvest D7-01, quoted to 2 decimals
        ("n", "arsenic"): ["1358.69", "1176.79", "727.05", "283.78", "108.05", "60.87"],
        ("n", "phosphorus"): ["1362.06", "1183.79", "721.31", "276.96", "114.78", "73.23"],
        ("p", "boron"): ["461.05", "424.91", "319.10", "160.31", "73.17", "49.86"],
    }
    for (c, sp), vals in table.items():
        mu = mob.masetti(N, c, sp)
        for m, q in zip(mu, vals):
            assert_T2(float(m), q)


def test_masetti_cs_effect():
    # As row with C_s 3.43e20 (Table I) vs 3.34e20 (the misprint the plan warns about): max 1.86 % at 5.25e20
    N = np.logspace(14, 21, 7001)
    a = mob.masetti_row(N, mob.MASETTI["arsenic"], hole_form=False)
    b = mob.masetti_row(N, dict(mob.MASETTI["arsenic"], C_s=3.34e20), hole_form=False)
    d = np.abs(b / a - 1)  # relative to the Table I value (harvest D3-17 convention)
    assert d.max() <= 0.019
    assert_T2(100 * d.max(), "1.86")
    assert 5.0e20 < N[np.argmax(d)] < 5.5e20


def test_mobility_uses_total_doping():
    # N_A 1e18, N_D 5e17: total 1.5e18 -> 137.5; |net| 5e17 would give 206.2
    assert_T2(mob.masetti(1e18 + 5e17, "p"), "137.5")
    assert_T2(mob.masetti(1e18 - 5e17, "p"), "206.2")
    assert_T2(mob.masetti(1e18 + 9.9e17, "p"), "123.6")
    assert_T2(mob.masetti(1e18 - 9.9e17, "p"), "424.9")


def test_mobility_dispatch_uses_device_total():
    from drift_diffusion_tcad.constants import get_constants
    from drift_diffusion_tcad.mesh.grid1d import Mesh1D
    from drift_diffusion_tcad.physics.models import ModelSet
    from drift_diffusion_tcad.structure import Device1D
    mesh = Mesh1D(np.array([0.0, 1e-5, 2e-5]))
    dev = Device1D(mesh, Nd=[5e17, 5e17, 5e17], Na=[1e18, 1e18, 1e18])
    mu = mob.mobility(ModelSet(), dev, get_constants(), "p", at="node")
    assert_T2(float(mu[0]), "137.5")
    mu_e = mob.mobility(ModelSet(), dev, get_constants(), "p")  # edges: average of node totals
    assert mu_e.shape == (2,)
    assert_T2(float(mu_e[0]), "137.5")


def test_mobility_zero_doping():
    for N in (0.0, 1e10):
        assert np.isfinite(mob.masetti(N, "p")) and np.isfinite(mob.masetti(N, "n", "arsenic"))
    assert_T2(float(mob.masetti(1e10, "p")), "470.50")
    assert_T2(float(mob.masetti(1e10, "n", "arsenic")), "1416.98")
    with np.errstate(all="raise"):
        mob.masetti(np.array([0.0, 1.0, 1e21]), "p")
        mob.masetti(np.array([0.0, 1.0, 1e21]), "n", "phosphorus")


def test_mobility_refusals():
    with pytest.raises(RefusalError):
        mob.masetti(1e17, "n")              # donor species must be named (C-07)
    with pytest.raises(RefusalError):
        mob.masetti(1e17, "n", "boron")
    with pytest.raises(RefusalError):
        mob.masetti(1e17, "p", "indium")
    with pytest.raises(RefusalError):
        mob.masetti(1e17, "p", T=350.0)     # 300 K fit
    with pytest.raises(RefusalError):
        mob.caughey_thomas(1e17, "n", T=250.0)
    with pytest.raises(RefusalError):
        mob.masetti(-1.0, "p")
    with pytest.raises(RefusalError):
        mob.masetti(np.nan, "p")
    with pytest.raises(RefusalError):
        mob.low_field("lombardi", 1e17, "n")


def test_constant_mobility():
    from drift_diffusion_tcad.constants import get_constants
    assert mob.constant(1e17, get_constants("devsim_parity"), "n") == 400.0
    assert mob.constant(1e17, get_constants("devsim_parity"), "p") == 200.0
    assert mob.constant(1e17, get_constants("codata2022"), "p") == 200.0  # DEVSIM default when not set
    assert np.all(mob.constant(np.ones(3), None, "n", value=1000.0) == 1000.0)


def test_arora_limits():
    # Independent derivation from the printed form (Selberherr eq. 4.1-24/25): N -> 0 gives the sum of the two
    # terms; at N = N_ref the second term halves. t = 1.
    assert_rel(mob.arora(0.0, "n"), 88.0 + 1252.0, 1e-15)
    assert_rel(mob.arora(0.0, "p"), 54.3 + 407.0, 1e-15)
    assert_rel(mob.arora(1.432e17, "n"), 88.0 + 626.0, 1e-15)
    assert_rel(mob.arora(2.67e17, "p"), 54.3 + 203.5, 1e-15)
    # the two reprints disagree by up to ~7 % at 1e17-1e18 (models-report finding 6)
    r = mob.arora(1e17, "n", variant="comsol") / mob.arora(1e17, "n") - 1
    assert 0.0 < abs(r) < 0.08


def test_klaassen_species_set_values():
    # models-report sec. 2 (own calc, mobmodels.py with the P/B set), quoted to 2 decimals
    assert_T2(float(mob.klaassen("n", 1e16, 1, 1e16, 1e4)), "1183.79")
    assert_T2(float(mob.klaassen("n", 1e16, 1, 1e16, 1e4, T=350.0)), "884.35")
    assert_T2(float(mob.klaassen("p", 1, 1e17, 1e3, 1e17)), "317.41")
    assert_T2(float(mob.klaassen("n", 1, 1e17, 1e3, 1e17)), "665.61")
    assert_T2(float(mob.klaassen("p", 1e19, 1, 1e19, 10)), "126.80")


def test_klaassen_low_doping_is_lattice():
    # Independent limit: no impurities and few carriers -> lattice mobility mu_max (T/300)^-theta
    mu = mob.klaassen("n", 0.0, 0.0, 1e8, 1e8)
    assert abs(mu / 1414.0 - 1) < 1e-3
    mu350 = mob.klaassen("p", 0.0, 0.0, 1e8, 1e8, T=350.0)
    assert abs(mu350 / (470.5 * (350 / 300) ** -2.247) - 1) < 1e-3


def test_klaassen_devsim_fixture():
    """DEVSIM 2.13.0 Klaassen.py (node model mu_bulk_*_Node) vs klaassen_set='devsim': 1e-13 rel.
    Fixture made by scripts/make_klaassen_fixture.py (needs DEVSIM); this test reads the JSON only."""
    fx = json.loads((DATA / "devsim" / "klaassen_devsim.json").read_text())
    worst = 0.0
    for case in fx["cases"]:
        mu = mob.klaassen(case["carrier"], case["N_D"], case["N_A"], case["n"], case["p"], case["T"],
                          klaassen_set="devsim")
        worst = max(worst, float(np.max(np.abs(np.asarray(mu) / np.asarray(case["mu_devsim"]) - 1))))
    assert worst <= 1e-13, worst


def test_klaassen_devsim_differs_from_species_on_phosphorus():
    # DEVSIM's file uses the As row for every donor: 17-23 % low on phosphorus at 1e20 (verify E2: write 17-23 %)
    a = mob.klaassen("n", 1e20, 1, 1e20, 1, klaassen_set="devsim")
    b = mob.klaassen("n", 1e20, 1, 1e20, 1, donor="phosphorus")
    assert 0.10 < 1 - a / b < 0.25


@pytest.mark.devsim
def test_klaassen_devsim_live():
    """Regenerate the DEVSIM side and compare (skipped without DEVSIM)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("mkf", Path(__file__).parents[1] / "scripts" /
                                                  "make_klaassen_fixture.py")
    mkf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mkf)
    for case in mkf.run_devsim():
        mu = mob.klaassen(case["carrier"], case["N_D"], case["N_A"], case["n"], case["p"], case["T"],
                          klaassen_set="devsim")
        assert_rel(mu, case["mu_devsim"], 1e-13, case["name"])
