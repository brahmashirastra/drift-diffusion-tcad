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


def test_derivation_mobility_matches_spec():
    # SPEC test_masetti_mobility, test_ct_mobility, test_mobility_uses_total_doping, test_mobility_zero_doping (T2)
    assert_T2(dv.masetti(1e18, "boron"), "160.31")
    assert_T2(dv.masetti(1e18, "arsenic"), "283.78")
    assert_T2(dv.masetti(1e18, "phosphorus"), "276.96")
    assert_T2(dv.masetti(1.5e18, "boron"), "137.5")      # total N_A 1e18 + N_D 5e17
    assert_T2(dv.masetti(5e17, "boron"), "206.2")        # net (wrong) value
    assert_T2(dv.masetti(1.99e18, "boron"), "123.6")
    assert_T2(dv.masetti(1e16, "boron"), "424.9")
    assert_T2(dv.masetti(1e10, "boron"), "470.50")
    assert_T2(dv.masetti(1e10, "arsenic"), "1416.98")
    for N, carrier, q in ((1e15, "n", "1280.4"), (1e15, "p", "476.6"), (1e18, "n", "248.3"), (1e18, "p", "96.5")):
        assert_T2(dv.caughey_thomas(N, carrier), q)
    # B4 model-string values at edge N 1e17 (D7-02), 1e-12
    assert_rel(dv.masetti(1e17, "phosphorus"), 721.3140684625712, 1e-12)
    assert_rel(dv.masetti(1e17, "boron"), 319.0980929489702, 1e-12)


def test_derivation_masetti_cs_effect_matches_spec():
    Ns = np.logspace(14, 21, 1401)
    d = np.array([abs(dv.masetti(N, "arsenic", Cs=3.34e20) / dv.masetti(N, "arsenic") - 1) for N in Ns])
    assert 0.0185 <= d.max() <= 0.0190                    # "max 1.86 %"
    assert 4.9e20 <= Ns[d.argmax()] <= 5.5e20             # "at 5.25e20"


def test_derivation_canali_matches_spec():
    b, vs = dv.canali_eq2("n")
    assert_T2(b, "1.1087")
    assert_T2(vs, "1.0035e7")
    b, vs = dv.canali_eq2("p")
    assert_T2(b, "1.2130")
    assert_T2(vs, "8.3674e6")
    b, vs = dv.canali_eq2("n")
    mu = dv.masetti(1e17, "phosphorus")
    v = [dv.canali_velocity(mu, E, b, vs) for E in (1e3, 1e4, 3e4, 1e5)]
    assert_rel(v, [687907.2199, 4485284.5442, 7283808.5784, 9116729.5657], 1e-9)  # SPEC tol 1e-4


def test_derivation_lifetimes_match_spec():
    assert_T2(dv.srh_lifetime_doping(1e18, "n"), "2.785e-6")  # verify list E5
    assert_T2(dv.srh_lifetime_doping(1e18, "p"), "2.482e-7")
    assert_T2(dv.auger_lifetime(1e18, 2.8e-31), "3.571e-6")   # SPEC test_auger_coefficients


# --- code vs derivation: D1 Bernoulli, D3/D7 models (added when physics/ and kernels/ landed on main) ---

def test_bernoulli_code_vs_mpmath():
    from drift_diffusion_tcad.kernels.bernoulli import bernoulli, bernoulli_deriv
    xs = np.r_[-np.logspace(-12, np.log10(700), 401)[::-1], 0.0, np.logspace(-12, np.log10(700), 401),
               [-37 - 1e-12, -37 + 1e-12, 37 - 1e-12, 37 + 1e-12, -0.02, 0.02]]
    with np.errstate(all="raise"):
        B = bernoulli(xs)
        dB = bernoulli_deriv(xs)
    refB = np.array([float(dv.bernoulli_mp(x)) for x in xs])
    refd = np.array([float(dv.bernoulli_deriv_mp(x)) for x in xs])
    nz = refB > 1e-300
    assert_rel(B[nz], refB[nz], 1e-13, "B vs mpmath")        # SPEC test_bernoulli_vs_reference tolerance
    m = np.abs(refd) > 1e-300
    assert_rel(dB[m], refd[m], 1e-13, "B' vs mpmath")


@pytest.mark.parametrize("N", [1e10, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19, 1e20, 5.25e20, 1e21])
def test_mobility_code_vs_derivation(N):
    from drift_diffusion_tcad.physics import mobility as mob
    assert_rel(mob.masetti(N, "n", "arsenic"), dv.masetti(N, "arsenic"), 1e-12, "Masetti As")
    assert_rel(mob.masetti(N, "n", "phosphorus"), dv.masetti(N, "phosphorus"), 1e-12, "Masetti P")
    assert_rel(mob.masetti(N, "p", "boron"), dv.masetti(N, "boron"), 1e-12, "Masetti B")
    assert_rel(mob.caughey_thomas(N, "n"), dv.caughey_thomas(N, "n"), 1e-12, "CT n")
    assert_rel(mob.caughey_thomas(N, "p"), dv.caughey_thomas(N, "p"), 1e-12, "CT p")


@pytest.mark.parametrize("carrier", ["n", "p"])
def test_canali_code_vs_derivation(carrier):
    from drift_diffusion_tcad.physics import mobility as mob
    b, vs = dv.canali_eq2(carrier)
    beta_c, vs_c = mob.canali_parameters(carrier, 300.0, "eq2")
    assert_rel([beta_c, vs_c], [b, vs], 1e-12, "Canali eq2 params")
    mu = dv.masetti(1e17, "phosphorus" if carrier == "n" else "boron")
    E = np.array([1e2, 1e3, 1e4, 3e4, 1e5, 1e6])
    v_code = mob.drift_velocity(mu, E, carrier, 300.0, "eq2", E0=1e-30)   # E0 -> 0 for the plain law
    v_ref = [dv.canali_velocity(mu, e, b, vs) for e in E]
    assert_rel(v_code, v_ref, 1e-12, "Canali velocity")


def test_lifetimes_code_vs_derivation():
    from drift_diffusion_tcad.physics.recombination import lifetime_doping
    for N in (1e14, 1e16, 1e18, 1e20):
        assert_rel(lifetime_doping(N, "n"), dv.srh_lifetime_doping(N, "n"), 1e-14)
        assert_rel(lifetime_doping(N, "p"), dv.srh_lifetime_doping(N, "p"), 1e-14)


def test_device_mobility_uses_total_doping():
    """Referee fix 6 at the device level: Device1D with compensated doping -> mobility() from N_D + N_A."""
    from drift_diffusion_tcad.mesh.grid1d import Mesh1D
    from drift_diffusion_tcad.physics.mobility import mobility
    from drift_diffusion_tcad.physics.models import ModelSet
    from drift_diffusion_tcad.structure import Contact, Device1D
    m = Mesh1D(np.linspace(0, 1e-4, 5))
    Nd = np.full(5, 5e17)
    Na = np.full(5, 1e18)
    dev = Device1D(m, Nd, Na, [Contact("a", 0), Contact("b", 4)], dopant_n="phosphorus", dopant_p="boron")
    c = get_constants()
    mu_p = mobility(ModelSet(mobility="masetti"), dev, c, "p", at="node")
    mu_n = mobility(ModelSet(mobility="masetti"), dev, c, "n")
    assert_rel(mu_p, dv.masetti(1.5e18, "boron"), 1e-12, "holes from total")
    assert_rel(mu_n, dv.masetti(1.5e18, "phosphorus"), 1e-12, "electrons from total (edge)")


def test_derivation_mos_lf_matches_spec():
    # SPEC test_lf_curve (5e-4 abs): exact semi-infinite Boltzmann LF curve vs the SPEC's numerical values
    V = [-1.0, 0.0, 0.3, 0.6, 0.9, 1.3150, 1.5, 2.0, 3.0]
    exp = [0.94660, 0.69884, 0.44823, 0.32881, 0.27157, 0.36624, 0.79279, 0.93948, 0.97315]
    got = [c for c, _ in dv.mos_lf_exact(V)]
    assert np.max(np.abs(np.array(got) - exp)) <= 1e-4          # measured 5.3e-5 (at V_T)
    m = dv.mos_closed_forms()
    assert abs(got[1] - m["CFB_over_Cox"]) <= 1e-5               # flat band C equals the closed form
