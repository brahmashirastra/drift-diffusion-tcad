"""Band-gap narrowing bundles (tcad-plan vol1 ch04 par. Band-gap narrowing; referee fix 8; verify A8).

Rows: Klaassen 1.26 meV at 3.6e16, 29.1 meV at 1e18, 60.5 meV at 1e19; Slotboom 42.4 meV at 1e18, 83.4 meV at 1e19;
factor 2.42 in n_ie^2 at 1e19; Slotboom n_i0(300 K) 1.194e10 and the 30 % low n_ie^2 when mixed with 1.0e10
(verify s.1 item 8 and s.5, own calc; models-report sec. 2). Bundle refusals T8 (ProvenanceError).
"""
import math

import numpy as np
import pytest
from tolerance import assert_T2

from drift_diffusion_tcad.constants import get_constants
from drift_diffusion_tcad.errors import ProvenanceError, RefusalError
from drift_diffusion_tcad.physics import bgn
from drift_diffusion_tcad.physics.models import ModelSet

C = get_constants("codata2022")


def test_klaassen_bgn_values():
    assert_T2(1e3 * float(bgn.klaassen_dEg(3.6e16)), "1.26")
    assert_T2(1e3 * float(bgn.klaassen_dEg(1e18)), "29.1")
    assert_T2(1e3 * float(bgn.klaassen_dEg(1e19)), "60.5")


def test_slotboom_bgn_values():
    assert_T2(1e3 * float(bgn.slotboom_dEg(1e18)), "42.4")
    assert_T2(1e3 * float(bgn.slotboom_dEg(1e19)), "83.4")


def test_bundle_spread_at_1e19():
    # Slotboom vs Klaassen at 1e19: factor 2.42 in n_ie^2 (models-report finding 4; verify s.5), exp(d dEg / kT)
    d = float(bgn.slotboom_dEg(1e19) - bgn.klaassen_dEg(1e19))
    assert_T2(math.exp(d / C.Vt), "2.42")


def test_bgn_form_parameters_transcribed():
    assert bgn.KLAASSEN_BGN == dict(V1=6.92e-3, N0=1.3e17, C=0.5)     # Taur-Ning eq. 9.18
    assert bgn.SLOTBOOM_BGN == dict(V1=9.0e-3, N0=1.0e17, C=0.5)      # dev.bgn.slotboom.*
    assert bgn.SLOTBOOM_NI == dict(C=9.6e32, Vg0=1.206)


def test_bgn_small_and_zero_doping_finite():
    with np.errstate(all="raise"):
        d = bgn.klaassen_dEg(np.array([0.0, 1.0, 1e10, 1e14]))
    assert np.all(d >= 0) and np.all(np.diff(d) >= 0) and np.all(np.diff(d[1:]) > 0)
    assert d[0] < 1e-4  # 0.04 meV: the form's tail C/(2|F|) at the 1 cm^-3 floor


def test_slotboom_ni0():
    assert_T2(bgn.slotboom_ni0(C), "1.194e10")


def test_slotboom_with_lock_is_30_percent_low():
    # Slotboom's 9 mV set over 1.0e10 instead of its own n_i0 makes n_ie^2 low by (1e10/1.194e10)^2 = 0.702
    assert_T2((C.ni / bgn.slotboom_ni0(C)) ** 2, "0.702")


def test_effective_ni_none_and_klaassen():
    ND = np.array([1e16, 1e18, 1e19, 0.0])
    NA = np.array([0.0, 0.0, 0.0, 1e18])
    d0, n0 = bgn.effective_ni(ND, NA, C, None)
    assert np.all(d0 == 0) and np.all(n0 == 1.0e10)
    d, ni_e = bgn.klaassen(ND, NA, C)
    assert np.allclose(ni_e, C.ni * np.exp(d / (2 * C.Vt)), rtol=1e-15)
    assert d[1] == d[3]                      # majority dopant: N_D in n-type, N_A in p-type
    d2, _ = bgn.klaassen(np.array([1e18]), np.array([5e17]), C)
    assert d2[0] == bgn.klaassen_dEg(1e18)   # compensated: the majority dopant density


def test_mixed_bundles_refused():
    with pytest.raises(ProvenanceError):
        bgn.slotboom(1e18, 0.0, C)                                   # Slotboom with the 1.0e10 lock
    with pytest.raises(ProvenanceError):
        bgn.klaassen(1e18, 0.0, bgn.slotboom_constants(C))           # Klaassen with Slotboom's n_i0
    from dataclasses import replace
    with pytest.raises(ProvenanceError):
        bgn.check_bundle(replace(C, ni=9.65e9), None)                # 9.65e9 outside Altermatt's bundle
    with pytest.raises(ProvenanceError):
        bgn.check_bundle(C, "klaassen", fermi_dirac=True)            # apparent BGN with Fermi-Dirac
    with pytest.raises(RefusalError):
        bgn.check_bundle(C, "schenk")                                 # not implemented (paywalled)
    with pytest.raises(RefusalError):
        bgn.check_bundle(C, "delalamo")


def test_matched_bundles_accepted():
    assert bgn.check_bundle(C, None) == "none"
    assert bgn.check_bundle(C, "klaassen") == "klaassen"
    Cs = bgn.slotboom_constants(C)
    assert bgn.check_bundle(Cs, "slotboom") == "slotboom"
    d, ni_e = bgn.slotboom(1e18, 0.0, Cs)
    assert ni_e > Cs.ni
    assert bgn.check_bundle(get_constants("devsim_parity"), "klaassen") == "klaassen"


def test_modelset_checks_bundle():
    ModelSet(bgn="klaassen").check(C)
    with pytest.raises(ProvenanceError):
        ModelSet(bgn="slotboom").check(C)
    with pytest.raises(ProvenanceError):
        ModelSet(bgn="klaassen", fermi_dirac=True)


def test_ni_lock_temperature_law():
    # Misiakos shape scaled to the lock: 1e10 at 300 K; own calc 1e10 (T/300)^2 exp(6880/300 - 6880/T)
    assert bgn.ni_lock_T(300.0) == 1.0e10
    import math as _m
    assert_T2(bgn.ni_lock_T(350.0) / 1e10, f"{(350 / 300) ** 2 * _m.exp(6880 / 300 - 6880 / 350):.6f}")
    c350 = get_constants(T=350.0)
    assert bgn.check_bundle(c350, "klaassen") == "klaassen"                    # lock as given (DEVSIM style)
    assert bgn.check_bundle(bgn.constants_at_T(c350), "klaassen") == "klaassen"  # lock carried to T
    from dataclasses import replace
    with pytest.raises(ProvenanceError):
        bgn.check_bundle(replace(c350, ni=2e11), None)
