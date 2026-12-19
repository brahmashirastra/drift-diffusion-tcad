"""Package vs independent derivations (owner: reviewer; SPEC.md sec. 0, as the implant repo does).

`tests/derivations/device.py` computes each quantity from a closed form in 50-digit mpmath or SymPy, with no import of
the package. Code vs derivation: relative 1e-12 (T6, 1e-12) unless a row says otherwise. The second group checks the
derivations themselves against the quoted SPEC digits (T2), so a wrong SPEC number shows up here and not as a
mysterious code failure.

Rows: D0 thermal voltage, contact potential, contact densities; derivation-vs-SPEC: D2 V_bi, exact peak field,
depletion estimate; D5 MOS closed forms (codata, parity), Q_f shift; D6 parallel dielectric. More rows are added as
modules land on main (Bernoulli, D2 Poisson, D5 MOS analytic).
"""
import numpy as np
import pytest

from derivations import device as dv
from tolerance import assert_rel, assert_T2

from drift_diffusion_tcad.constants import contact_densities, contact_potential, get_constants

MODES = ("codata2022", "devsim_parity")


@pytest.mark.parametrize("mode", MODES)
def test_thermal_voltage_vs_derivation(mode):
    assert_rel(get_constants(mode).Vt, dv.thermal_voltage(mode), 1e-15, mode)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("C", [1e14, 1e16, 1e18, 1e20, -1e14, -1e16, -1e18, -1e20, 0.0])
def test_contact_potential_vs_derivation(mode, C):
    psi = float(contact_potential(C, get_constants(mode)))
    ref = dv.contact_potential(C, mode)
    if C == 0.0:
        assert psi == 0.0
    else:
        assert_rel(psi, ref, 1e-14, f"psi_c({C:g})")


@pytest.mark.parametrize("C", [1e20, 1e18, 1e16, 1e15, 1e12, 0.0, -1e12, -1e15, -1e16, -1e18, -1e20])
def test_contact_densities_vs_derivation(C):
    c = get_constants("codata2022")
    n, p = contact_densities(C, c)
    rn, rp = dv.contact_densities(C)
    assert_rel(n, rn, 1e-14, f"n({C:g})")
    assert_rel(p, rp, 1e-14, f"p({C:g})")


# --- derivations vs quoted SPEC digits (validates the SPEC numbers independently of the code) ---

def test_derivation_vbi_matches_spec():
    assert abs(dv.vbi(1e17, 1e16) - 0.773844) <= 1e-6          # SPEC test_vbi
    assert abs(dv.psi_drop_exact(1e17, 1e16) - dv.vbi(1e17, 1e16)) < 1e-12


def test_derivation_peak_field_matches_spec():
    emax, _ = dv.junction_peak_field(1e17, 1e16)
    assert_T2(emax, "45319.534")                                 # verify-report s4, SPEC test_emax_converged
    assert abs(emax / 4.5319536e4 - 1) <= 1e-4                   # T10 row value
    est = dv.depletion_emax(1e17, 1e16)
    assert_T2(est, "4.5063e4")                                   # SPEC test_emax_vs_depletion
    assert 0.0050 < emax / est - 1 < 0.0065                      # "0.57 % above"
    assert_T2(dv.depletion_emax(1e17, 1e16, tail=False), "4.6648e4")  # referee item 2 (2.85 % gap)


def test_derivation_mos_matches_spec():
    m = dv.mos_closed_forms()
    assert_T2(m["phi_F"], "0.41669")
    assert_T2(m["W_max"] * 1e7, "103.81")
    assert_T2(m["C_ox"] * 1e6, "0.34531")
    assert_T2(m["Cmin_over_Cox"], "0.2242")
    assert_T2(m["L_D"] * 1e7, "12.929")
    assert_T2(m["CFB_over_Cox"], "0.6988")
    assert_T2(m["V_T"], "1.3150")
    p = dv.mos_closed_forms(mode="devsim_parity")
    assert_T2(p["V_T"], "1.3038")
    assert_T2(p["Cmin_over_Cox"], "0.2195")
    assert_T2(p["W_max"] * 1e7, "101.23")


def test_derivation_charge_shifts_match_spec():
    assert_T2(dv.qf_shift(1e11) * 1e3, "-46.398")               # SPEC test_qf_shift_every_psi (mV)
    assert_T2(dv.qf_shift(1e11), "-4.640e-2")                   # SPEC test_qf_shift
    t = 10e-7
    shifts = [dv.mobile_ion_shift(2e10, x) * 1e3 for x in (t, t / 2, 0.0)]
    for s, q in zip(shifts, ("-9.28", "-4.64", "0")):            # SPEC test_mobile_ion_centroid (mV)
        assert abs(s - float(q)) <= 0.005 + 1e-12


def test_derivation_parallel_dielectric_matches_spec():
    # SPEC test_parallel_dielectric: SiO2 3.9 under Si 11.7, 1 V across x, C = 1.380600e-12 F/cm.
    # Geometry not stated in the SPEC row; layer thicknesses that give it (D6-04 in harvest.md) are checked by the
    # D6 owner. Here only the closed form's linearity is checked: equal 1 um layers over 1 um width.
    C = dv.parallel_dielectric_C(1e-4, 1e-4, 1e-4)
    assert np.isclose(C, (3.9 + 11.7) * 8.8541878188e-14, rtol=1e-15)


def test_bernoulli_identity_symbolic():
    assert dv.bernoulli_identity_symbolic() == 0
    c = dv.bernoulli_series(6)
    assert [str(v) for v in c[:5]] == ["1", "-1/2", "1/12", "0", "-1/720"]
