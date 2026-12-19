"""Temperature dependence of the intrinsic density and band gap (lead's item 10:21; tcad-plan constants rows
mat.ni.fit.misiakos.eq5.*, mat.Eg.varshni.*). At T != 300 K the codata2022 set now carries n_i(T); devsim_parity keeps
DEVSIM's 1e10 at every T (DEVSIM does the same, so parity fixtures at 350 K stay valid).

Rows: n_i(300 K) exactly 1.0e10 (T1, the lock); n_i(T) against an independent evaluation of the printed form (T6);
parity mode unchanged (T8); Varshni Eg at 0 and 300 K from the printed constants (T6); second-temperature physics at
400 K: the equilibrium potential drop equals U_T ln(N_A N_D / n_i(T)^2) to 1e-6 (independent closed form; the
asinh vs ln difference is ~n_i^2/N^2 = 3e-7), and the SRH-off short-base diode current agrees with the analytic
short-base formula with depletion edges (as tests/test_sproul_diode.py, D3) within 1 % at 300 and 400 K, so the
current scales with n_i(T)^2 U_T as it must.
"""
import math

import numpy as np
import pytest
from tolerance import assert_rel

from drift_diffusion_tcad.constants import Eg_T, get_constants, ni_T
from drift_diffusion_tcad.dd.solve import solve_bias_1d
from drift_diffusion_tcad.errors import RefusalError
from drift_diffusion_tcad.mesh.grid1d import Mesh1D
from drift_diffusion_tcad.physics.models import ModelSet
from drift_diffusion_tcad.poisson.equilibrium1d import solve_equilibrium_1d
from drift_diffusion_tcad.structure import Contact, Device1D


def test_ni_lock_exact_at_300K():
    assert ni_T(300.0) == 1.0e10
    assert get_constants().ni == 1.0e10
    assert get_constants().with_T(300.0).ni == 1.0e10


def test_ni_temperature_law():
    for T in (77.0, 275.0, 350.0, 400.0, 600.0):
        ref = 1.0e10 * (T / 300) ** 2 * math.exp(6880 / 300 - 6880 / T)   # printed shape, independent evaluation
        assert_rel(ni_T(T), ref, 1e-14)
        assert get_constants(T=T).ni == ni_T(T)
        assert get_constants().with_T(T).ni == ni_T(T)
    assert 3e15 < ni_T(600.0) < 5e15          # extrapolation, order of the textbook value
    with pytest.raises(RefusalError):
        ni_T(1700.0)


def test_parity_mode_keeps_devsim_ni():
    assert get_constants("devsim_parity", T=350.0).ni == 1.0e10
    assert get_constants("devsim_parity").with_T(400.0).ni == 1.0e10


def test_varshni_band_gap():
    assert Eg_T(1e-9) == pytest.approx(1.17, abs=1e-12)
    assert_rel(Eg_T(300.0), 1.17 - 4.73e-4 * 300 ** 2 / (300 + 636), 1e-15)
    assert abs(Eg_T(300.0) / 1.1242 - 1) < 5e-4          # Green 1990 300 K value (mat.Eg.si.300K.green1990)
    assert_rel(Eg_T(300.0, "sze"), 1.169 - 4.9e-4 * 300 ** 2 / 955, 1e-15)
    with pytest.raises(RefusalError):
        Eg_T(300.0, "bludau")


def _diode(T, n=801):
    x = np.linspace(-2e-4, 2e-4, n)
    dev = Device1D(Mesh1D(x), Nd=np.where(x >= 0, 1e17, 0.0), Na=np.where(x <= 0, 1e16, 0.0),
                   contacts=[Contact("anode", 0), Contact("cathode", n - 1)])
    return dev, get_constants(T=T)


def test_vbi_at_400K():
    dev, c = _diode(400.0)
    r = solve_equilibrium_1d(dev, c)
    drop = float(r.state.psi[-1] - r.state.psi[0])
    assert_rel(drop, c.Vt * math.log(1e16 * 1e17 / c.ni ** 2), 1e-6)
    dev3, c3 = _diode(300.0)
    drop3 = float(solve_equilibrium_1d(dev3, c3).state.psi[-1] - solve_equilibrium_1d(dev3, c3).state.psi[0])
    assert drop < drop3 - 0.1                 # 400 K: n_i up by ~550x, V_bi down by ~0.2 V


@pytest.mark.parametrize("T", [300.0, 400.0])
def test_short_base_current_scales_with_ni_T(T):
    dev, c = _diode(T)
    mu_n, mu_p = 1000.0, 400.0
    V = 0.25 if T == 400.0 else 0.4
    m = ModelSet(mobility="constant", recombination=(), mu_n=mu_n, mu_p=mu_p)
    r = solve_bias_1d(dev, {"anode": V}, c, models=m)
    J = abs(r.current["anode"])
    Vbi = c.Vt * math.log(1e16 * 1e17 / c.ni ** 2)
    W = math.sqrt(2 * c.eps_si_abs * (Vbi - V - 2 * c.Vt) / c.q * (1e16 + 1e17) / (1e16 * 1e17))
    xp, xn = W * 1e17 / (1e16 + 1e17), W * 1e16 / (1e16 + 1e17)
    J0 = c.q * c.ni ** 2 * c.Vt * (mu_n / (1e16 * (2e-4 - xp)) + mu_p / (1e17 * (2e-4 - xn)))
    assert abs(J / (J0 * math.expm1(V / c.Vt)) - 1) < 0.01
