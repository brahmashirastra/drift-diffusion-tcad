"""Band-gap narrowing inside the 1D drift-diffusion solver (v1.1, opt-in; tcad-plan vol1 ch04 par. Band-gap narrowing
and the contacts paragraph: "the contact must use the same statistics and the same effective n_i as the bulk").

Implementation under test: ModelSet(bgn='klaassen') gives n_ie per node (physics.bgn, majority dopant); equilibrium
n = n_ie e^u, p = n_ie e^-u; ohmic contacts neutral with their node's n_ie; SRH with n1 = p1 = n_ie; SG fluxes with
u + theta (electrons) and u - theta (holes), theta = ln(n_ie/n_i) (symmetric split).

Reference: DEVSIM 2.13.0 with the same physics written as model strings (benchmarks/devsim/b4_mobility.py with
BGN=klaassen: node model n_i = n_ie overriding the parameter in intrinsic densities, SRH and contacts; custom vdiff and
Bernoulli edge models for each carrier). Fixtures: 0.1 um diodes on DEVSIM's 465 nodes, Masetti mobility, tau 1e-8,
devsim_parity constants, extended precision: 1e18/1e18 (theta uniform: tests n_ie in contacts, SRH, equilibrium) and
p+ 1e19 / n 1e17 (theta jumps at the junction: tests the flux shift). Tolerance T9a (1e-9). Measured: within 5e-15.
"""
import json
from pathlib import Path

import numpy as np
import pytest
from tolerance import assert_rel, assert_T9a_current

from drift_diffusion_tcad.constants import check_mode, get_constants
from drift_diffusion_tcad.dd.solve import build_system, equilibrium_state, solve_bias_1d, sweep
from drift_diffusion_tcad.errors import RefusalError
from drift_diffusion_tcad.mesh.grid1d import Mesh1D
from drift_diffusion_tcad.physics import bgn
from drift_diffusion_tcad.physics.models import ModelSet
from drift_diffusion_tcad.structure import Contact, Device1D

DATA = Path(__file__).parent / "data" / "devsim"
PAR = get_constants("devsim_parity")
XJ = 0.5e-5


def _fx(name):
    fx = json.loads((DATA / name).read_text())
    check_mode(fx["constants_mode"], PAR)
    return fx


def _device(fx):
    x = np.asarray(fx["x"], float)
    NA = fx.get("NA_top") or 1e18
    ND = fx.get("ND_bot") or 1e18
    return Device1D(Mesh1D(x), Nd=np.where(x >= XJ, ND, 0.0), Na=np.where(x <= XJ, NA, 0.0),
                    contacts=[Contact("top", 0), Contact("bot", len(x) - 1)])


@pytest.mark.parametrize("name,bgn_set", [("b4_diode_masetti_eq2_bgnklaassen.json", "klaassen"),
                                          ("b4_diode_masetti_eq2_bgnklaassen_A1e+19_D1e+17.json", "klaassen"),
                                          ("b4_diode_masetti_eq2_A1e+19_D1e+17.json", None)])
def test_bgn_diode_vs_devsim(name, bgn_set):
    fx = _fx(name)
    assert fx["bgn"] == (bgn_set or "none") and fx["extended"] is True
    rows = [r for r in fx["rows"] if r[0] > 0]
    res = sweep(_device(fx), "top", [r[0] for r in rows], PAR,
                models=ModelSet(mobility="masetti", tau_n=1e-8, tau_p=1e-8, bgn=bgn_set))
    assert_T9a_current([r.current["top"] for r in res], [r[1] for r in rows])


def test_bgn_raises_current_by_about_exp_dEg_over_kT():
    # 1e18/1e18 diode: narrowing 29.1 meV on both sides; the diffusion current rises by about exp(29.1 meV/kT) = 3.08;
    # DEVSIM's own ratio at 0.5 V (2.98) is a little lower because depletion recombination rises only by n_ie/n_i
    a = {r[0]: r[1] for r in _fx("b4_diode_masetti_eq2.json")["rows"]}
    b = {r[0]: r[1] for r in _fx("b4_diode_masetti_eq2_bgnklaassen.json")["rows"]}
    full = np.exp(float(bgn.klaassen_dEg(1e18)) / PAR.Vt)
    half = np.sqrt(full)
    for v in (0.4, 0.5, 0.6):
        assert half < b[v] / a[v] <= full * (1 + 1e-9)


def test_bgn_equilibrium_and_contacts():
    fx = _fx("b4_diode_masetti_eq2_bgnklaassen_A1e+19_D1e+17.json")
    dev = _device(fx)
    m = ModelSet(mobility="masetti", tau_n=1e-8, tau_p=1e-8, bgn="klaassen")
    system, prov = build_system(dev, PAR, m)
    assert prov["bgn"] == "klaassen"
    _, nie = bgn.klaassen(dev.Nd, dev.Na, PAR)
    assert_rel(system.ni, nie, 1e-15)
    u, n, p = equilibrium_state(system)
    assert_rel(n * p, nie ** 2, 1e-12, "np = n_ie^2 at equilibrium")
    for node in (0, len(n) - 1):   # contacts: neutral with their own n_ie (C - n + p = 0 relative to |C|)
        C = dev.net[node]
        assert abs(C - n[node] + p[node]) <= 1e-9 * abs(C)
    r = solve_bias_1d(dev, {"top": 0.0}, PAR, models=m)
    assert abs(r.current["top"]) < 1e-12 * abs(_fx("b4_diode_masetti_eq2_bgnklaassen_A1e+19_D1e+17.json")["rows"][1][1])


def test_mixed_bundle_refused_in_solver():
    fx = _fx("b4_diode_masetti_eq2_bgnklaassen.json")
    with pytest.raises(RefusalError):     # ProvenanceError: Slotboom's 9 mV set with the 1.0e10 lock
        solve_bias_1d(_device(fx), {"top": 0.1}, PAR, models=ModelSet(mobility="masetti", bgn="slotboom"))
    with pytest.raises(RefusalError):
        solve_bias_1d(_device(fx), {"top": 0.1}, PAR, models=ModelSet(mobility="masetti", fermi_dirac=True))


def test_slotboom_bundle_runs_with_its_own_ni():
    fx = _fx("b4_diode_masetti_eq2_bgnklaassen.json")
    Cs = bgn.slotboom_constants(PAR)
    r = solve_bias_1d(_device(fx), {"top": 0.4}, Cs, models=ModelSet(mobility="masetti", tau_n=1e-8, tau_p=1e-8,
                                                                       bgn="slotboom"))
    J_kl = {row[0]: row[1] for row in fx["rows"]}[0.4]
    # Slotboom 42.4 meV with n_i0 1.194e10 vs Klaassen 29.1 meV with 1e10 at 1e18: n_ie^2 ratio
    # (1.194)^2 exp(13.3 meV / kT) = 2.4 in the diffusion current
    ratio = r.current["top"] / J_kl
    assert 1.5 < ratio < 3.0
