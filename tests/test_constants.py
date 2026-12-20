"""D0 constants modes and n_i lock (specs/01_units_scaling.md; research/1219/tests/SPEC.md sec. D0).

Rows: test_codata_constants (T1), test_parity_constants (T1), test_thermal_voltage (T6), test_mode_mismatch_refused
(T8), test_ni_lock (T1), test_ni_bundle_rejects_mix (T8), test_contact_potential_asinh (T6 1e-14),
test_contact_minority_stable (T6 1e-14), plus physical-limit refusals (T8) and V_bi mode shift (D0 guide).
"""
import math

import mpmath as mp
import numpy as np
import pytest
from tolerance import assert_abs, assert_rel, assert_T1

from drift_diffusion_tcad.constants import check_mode, contact_densities, contact_potential, get_constants
from drift_diffusion_tcad.errors import ModeMismatchError, ProvenanceError, RefusalError
from drift_diffusion_tcad.materials import check_ni_bundle, get_material, ni_from_bundle


def test_codata_constants():
    c = get_constants("codata2022")
    assert_T1(c.q, 1.602176634e-19)
    assert_T1(c.k, 1.380649e-23)
    assert_T1(c.eps0, 8.8541878188e-14)
    assert_T1(c.eps_si, 11.7)
    assert_T1(c.eps_ox, 3.9)


def test_parity_constants():
    c = get_constants("devsim_parity")
    for name, v in (("q", 1.6e-19), ("k", 1.3806503e-23), ("eps0", 8.85e-14), ("eps_si", 11.1), ("eps_ox", 3.9),
                    ("ni", 1.0e10), ("mu_n", 400.0), ("mu_p", 200.0), ("tau_n", 1e-5), ("tau_p", 1e-5)):
        assert_T1(getattr(c, name), v)
    assert c.contact_eps_density == 1e-10


def test_thermal_voltage():
    assert_abs(get_constants("codata2022").Vt, 0.025852000, 1e-9)
    assert_abs(get_constants("devsim_parity").Vt, 0.025887193125, 1e-15)


def test_mode_mismatch_refused():
    with pytest.raises(ModeMismatchError):
        check_mode("devsim_parity", get_constants("codata2022"))
    check_mode("codata2022", get_constants("codata2022"))


def test_ni_lock():
    for mode in ("codata2022", "devsim_parity"):
        c = get_constants(mode)
        assert_T1(c.ni, 1.0e10)
        assert c.sources["ni"]
    assert "C-19" in get_constants().sources["ni"]
    assert get_material("Si", get_constants()).ni.value == 1.0e10


def test_ni_bundle_rejects_mix():
    c = get_constants()
    ni = ni_from_bundle(2.8e19, 2.65e19, 1.12, c)
    assert_rel(ni, 1.066e10, 5e-4)  # T2 on the quoted 1.066e10
    assert_rel(ni / 9.65e9 - 1.0, 0.104, 0.01)
    with pytest.raises(ProvenanceError):
        check_ni_bundle(2.8e19, 2.65e19, 1.12, 9.65e9, c)


def test_contact_potential_asinh():
    c = get_constants("codata2022")
    psi = contact_potential([1e14, 1e16, 1e18], c)
    assert_rel(psi, [0.238105717587847, 0.357158575994016, 0.476211434658654], 1e-14)


def _exact_minority(C, consts):
    mp.mp.dps = 50
    C = mp.mpf(C)
    ni = mp.mpf(consts.ni)
    p = (mp.sqrt(C * C + 4 * ni * ni) - C) / 2
    return float(ni * ni / p)


def test_contact_minority_stable():
    """SPEC quotes 100, 1e4, 1e5 (= n_i^2/|N|); the exact roots of n - p = C, n p = n_i^2 differ from those by up to
    1e-10 relative (1e15), so the 1e-14 gate is taken against the exact root (mpmath, 50 digits). The naive route
    (C + sqrt(C^2 + 4 n_i^2))/2 gives 128 at -1e18 and is checked to fail."""
    c = get_constants("codata2022")
    Cs = np.array([-1e18, -1e16, -1e15])
    n, p = contact_densities(Cs, c)
    exact = [_exact_minority(C, c) for C in Cs]
    assert_rel(n, exact, 1e-14)
    assert_rel(n, [100.0, 1e4, 1e5], 1e-9)
    naive = (Cs[0] + math.sqrt(Cs[0] ** 2 + 4 * c.ni ** 2)) / 2
    assert abs(naive / 100.0 - 1.0) > 0.1
    assert_rel(p - n, -Cs, 1e-15)  # charge neutrality


def test_vbi_mode_shift():
    """D0 guide sec. 3: V_bi(1e16/1e17) 0.773844 V (codata) vs 0.774897 V (devsim parity), to 1e-6 V."""
    for mode, v in (("codata2022", 0.773844), ("devsim_parity", 0.774897)):
        c = get_constants(mode)
        assert_abs(c.Vt * math.log(1e16 * 1e17 / c.ni ** 2), v, 1e-6)


@pytest.mark.parametrize("T", [0.0, -5.0, 1687.0, 2000.0, float("nan")])
def test_temperature_refused(T):
    with pytest.raises(RefusalError):
        get_constants("codata2022", T)


def test_unknown_mode_refused():
    with pytest.raises(RefusalError):
        get_constants("sze")
