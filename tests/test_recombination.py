"""D3 recombination (specs/D3_dd1d.md; tcad-plan vol1 ch04 sec. Recombination).

SPEC rows: test_srh_zero_at_equilibrium (T6, 1e-15 of n/tau), test_auger_coefficients (T1, T2). Extra: SRH and Auger
derivatives against an independent central difference (T6 1e-7), doping-dependent lifetimes at 1e18
(verify-report E5: tau_n 2.785e-6 s, tau_p 2.482e-7 s; own calc 3.95e-4/(1 + 1e18/7.1e15)), the effective
minority-hole SRH lifetime 2.509e-7 s (verify s.5: what the old "2.51e-7" label meant), Auger and radiative
lifetimes (models-report sec. 2, verify s.5: 3.56e-6 s, 1.01e-5 s, 2.11e-4 s), ni_eff use, refusals (T8).
"""
import numpy as np
import pytest
from tolerance import assert_rel, assert_T2

from drift_diffusion_tcad.constants import get_constants
from drift_diffusion_tcad.errors import RefusalError
from drift_diffusion_tcad.physics import recombination as rec
from drift_diffusion_tcad.physics.models import ModelSet

C = get_constants("codata2022")
P = get_constants("devsim_parity")


def test_srh_zero_at_equilibrium():
    rng = np.random.default_rng(1)
    n = 10 ** rng.uniform(0, 20, 200)
    p = C.ni ** 2 / n
    for tn, tp in ((1e-8, 1e-8), (1e-5, 3e-7)):
        R, _, _ = rec.srh(n, p, C, tn, tp)
        scale = np.maximum(n, p) / min(tn, tp)
        assert np.all(np.abs(R) <= 1e-15 * scale)


def test_srh_sign_and_form():
    # independent form: n = p = 1e15 in intrinsic-free terms, tau 1e-6: R = (1e30 - 1e20)/(1e-6 (2e15 + 2e10))
    R, _, _ = rec.srh(1e15, 1e15, C, 1e-6, 1e-6)
    assert_rel(R, (1e30 - 1e20) / (1e-6 * (2e15 + 2e10)), 1e-14)
    assert rec.srh(1e5, 1e5, C, 1e-6, 1e-6)[0] < 0  # generation below n_i^2


def test_srh_parity_default_lifetime():
    R1 = rec.srh(1e16, 1e10, P)[0]   # parity constants carry tau 1e-5 (DEVSIM simple_physics.py)
    R2 = rec.srh(1e16, 1e10, P, 1e-5, 1e-5)[0]
    assert R1 == R2
    with pytest.raises(RefusalError):
        rec.srh(1e16, 1e10, C)       # codata set carries no lifetime: must be given


def _fd(f, x, h):
    return (f(x + h) - f(x - h)) / (2 * h)


def test_srh_derivatives():
    n, p, tn, tp = 3e15, 2e12, 2e-7, 5e-8
    R, dn, dp = rec.srh(n, p, C, tn, tp)
    assert_rel(dn, _fd(lambda x: rec.srh(x, p, C, tn, tp)[0], n, n * 1e-5), 1e-7)
    assert_rel(dp, _fd(lambda x: rec.srh(n, x, C, tn, tp)[0], p, p * 1e-5), 1e-7)


def test_auger_coefficients():
    assert rec.AUGER_DZIEWIOR == {"Cn": 2.8e-31, "Cp": 9.9e-32}   # T1, dev.auger.Cn/Cp (dziewior1977 Table I)
    assert_T2(1.0 / (rec.AUGER_DZIEWIOR["Cn"] * 1e18 ** 2), "3.571e-6")


def test_auger_lifetimes_low_injection():
    # tau = dn / R at dn = 1e-3 N in n-type and p-type 1e18 (models-report sec. 2: 3.56e-6, 1.01e-5 s)
    N, dn = 1e18, 1e15
    n0, p0 = N, C.ni ** 2 / N
    R = rec.auger(n0 + dn, p0 + dn, C)[0]
    assert_T2(dn / R, "3.56e-6")
    R = rec.auger(p0 + dn, n0 + dn, C)[0]
    assert_T2(dn / R, "1.01e-5")


def test_auger_derivatives_and_zero():
    n, p = 1e19, 1e5
    R, dn, dp = rec.auger(n, p, C)
    assert_rel(dn, _fd(lambda x: rec.auger(x, p, C)[0], n, n * 1e-6), 1e-7)
    assert_rel(dp, _fd(lambda x: rec.auger(n, x, C)[0], p, p * 1e-6), 1e-7)
    assert rec.auger(1e18, C.ni ** 2 / 1e18, C)[0] == pytest.approx(0.0, abs=1e-30 * 1e36)


def test_radiative_lifetime():
    # tau = 1/(B N) = 2.11e-4 s at 1e18 (models-report sec. 2; B = 4.73e-15 text-only)
    N, dn = 1e18, 1e12
    R = rec.radiative(N + dn, C.ni ** 2 / N + dn, C)[0]
    assert_T2(dn / R, "2.11e-4")


def test_lifetime_doping_values():
    # verify-report E5 (own calc 3.95e-4/(1 + 1e18/7.1e15), 3.52e-5/(...)), quoted to 4 digits
    assert_T2(float(rec.lifetime_doping(1e18, "n")), "2.785e-6")
    assert_T2(float(rec.lifetime_doping(1e18, "p")), "2.482e-7")
    assert rec.lifetime_doping(0.0, "n") == 3.95e-4
    assert rec.LIFETIME_SETS["selberherr3"] == (3.95e-4, 7.1e15, 3.52e-5, 7.1e15)  # T1 dev.srh.tauN.set3.*


def test_effective_minority_hole_lifetime():
    # The printed "2.51e-7" (models table) is the SRH lifetime of minority holes in n-type 1e18 at a 1e15 excess
    # (verify s.5, own calc 2.509e-7): tau = dp / R_SRH with the set-3 lifetimes.
    N, dp = 1e18, 1e15
    tn, tp = rec.lifetime_doping(N, "n"), rec.lifetime_doping(N, "p")
    R = rec.srh(N + dp, C.ni ** 2 / N + dp, C, tn, tp)[0]
    assert_T2(dp / R, "2.509e-7")


def test_ni_eff_used():
    ni_e = 3.0e10
    R = rec.srh(ni_e, ni_e, C, 1e-6, 1e-6, ni_eff=ni_e)[0]
    assert R == 0.0
    assert rec.auger(ni_e, ni_e, C, ni_eff=ni_e)[0] == 0.0


def test_net_recombination_sums_paths():
    from drift_diffusion_tcad.mesh.grid1d import Mesh1D
    from drift_diffusion_tcad.structure import Device1D
    n = np.array([1e17, 1e16])
    p = np.array([1e5, 1e14])
    m = ModelSet(recombination=("srh",), tau_n=1e-7, tau_p=1e-7, auger=True, radiative=True)
    R, dn, dp = rec.net_recombination(n, p, C, m)
    s = rec.srh(n, p, C, 1e-7, 1e-7)
    a = rec.auger(n, p, C)
    r = rec.radiative(n, p, C)
    assert_rel(R, s[0] + a[0] + r[0], 1e-15)
    assert_rel(dn, s[1] + a[1] + r[1], 1e-15)
    dev = Device1D(Mesh1D(np.array([0.0, 1e-5])), Nd=[1e18, 1e18], Na=[0.0, 0.0])
    md = ModelSet(lifetime="doping")
    R2 = rec.net_recombination(n, p, C, md, dev)[0]
    assert_rel(R2, rec.srh(n, p, C, rec.lifetime_doping(1e18, "n"), rec.lifetime_doping(1e18, "p"))[0], 1e-15)


def test_recombination_refusals():
    with pytest.raises(RefusalError):
        rec.srh(1e16, 1e4, C, -1e-6, 1e-6)
    with pytest.raises(RefusalError):
        rec.srh(np.inf, 1e4, C, 1e-6, 1e-6)
    with pytest.raises(RefusalError):
        rec.lifetime_doping(-1.0)
    with pytest.raises(RefusalError):
        rec.lifetime_doping(1e17, lifetime_set="nope")
    with pytest.raises(RefusalError):
        rec.auger(1e16, 1e4, C, Cn=-1.0)
