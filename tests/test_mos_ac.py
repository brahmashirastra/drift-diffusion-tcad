"""D8 cross-check of D5: small-signal AC of the MOS capacitor in quasi-Fermi variables (research/1219/cv-report.md
sec. 2.4 and proposal 2; ``ac.mos_ac``). Classes T6/T7-like numerics limits and T8 direction.

The AC solve and the D5 quasi-static solve are independent codes on the same mesh: the AC one builds the full
linearised drift-diffusion system (Poisson + cumulative electron and hole rows with SRH and j w terms), D5 linearises
Poisson only. Gates:
- f -> 0 (1e-8 Hz): AC C equals D5's quasi-static C_lf within 1e-5 at every V_G, inversion included (measured
  <= 4e-10);
- high f (1 MHz): AC C equals D5's Brews HF within 1e-5 (measured <= 6e-10);
- 10 Hz: within 1e-4 of Brews. cv-report proposal 2 asks 1e-5 at 10 Hz; near the onset of inversion (V_G 1.0-1.1 V
  on the F12 stack) the response is still finishing there (measured 7.4e-5 at 1.0 V, 5e-6 at 0.9 V, 2e-6 at 1.2 V;
  the research table printed 4 digits only), so 1e-5 holds from about 1 kHz;
- the LF -> HF drop happens between 1e-4 and 1e-2 Hz in strong inversion (cv-report finding 6: 0.95 -> 0.22 C_ox);
- passivity: C > 0 and G >= 0; n-type substrate mirrors the p-type limits.
Stack: F12 (p 1e17, 10 nm, 1 um body), codata, tau 1e-5 s, mu 400/200 cm^2/Vs (only the transition depends on them).
"""
import numpy as np
import pytest

from drift_diffusion_tcad.ac.mos_ac import mos_ac
from drift_diffusion_tcad.constants import get_constants
from drift_diffusion_tcad.errors import RefusalError
from drift_diffusion_tcad.mos.analytic import MOSStack
from drift_diffusion_tcad.mos.oxide_charge import dit_const
from drift_diffusion_tcad.mos.quasi_static import MOSCapacitor1D

C = get_constants("codata2022")


@pytest.fixture(scope="module")
def cap_p():
    return MOSCapacitor1D(MOSStack(t_ox=10e-7, N_sub=1e17, sub_type="p", phi_ms=0.0), C)


def _qs(dev, VG):
    dev.solve(VG)
    return dev.capacitance("lf"), dev.capacitance("brews")


@pytest.mark.medium
@pytest.mark.parametrize("VG", [-1.0, 0.0, 0.5, 0.9, 1.0, 1.2, 1.5, 2.5])
def test_mos_ac_limits(cap_p, VG):
    r = mos_ac(cap_p, VG, [1e-8, 10.0, 1e6])
    lf, hf = _qs(cap_p, VG)
    assert abs(r.C[0] / lf - 1) <= 1e-5
    assert abs(r.C[2] / hf - 1) <= 1e-5
    assert abs(r.C[1] / hf - 1) <= 1e-4
    assert np.all(r.C > 0) and np.all(r.G >= 0)


def test_mos_ac_transition_strong_inversion(cap_p):
    """2.5 V: C/C_ox 0.963 (LF) at 1e-8 Hz, still above 0.9 at 1e-4 Hz, down near Brews 0.2186 by 1e-2 Hz."""
    r = mos_ac(cap_p, 2.5, [1e-8, 1e-4, 1e-2, 1.0])
    c = r.C / cap_p.Cox
    assert c[0] > 0.95 and c[1] > 0.9 and c[2] < 0.23 and abs(c[3] - 0.2186) < 5e-4
    assert np.all(np.diff(r.C) < 0)                       # C falls monotonically with frequency


def test_mos_ac_n_type_mirror():
    dev = MOSCapacitor1D(MOSStack(t_ox=10e-7, N_sub=1e17, sub_type="n", phi_ms=0.0), C)
    for VG in (-2.5, -0.5, 1.0):
        r = mos_ac(dev, VG, [1e-8, 1e6])
        lf, hf = _qs(dev, VG)
        assert abs(r.C[0] / lf - 1) <= 1e-5 and abs(r.C[1] / hf - 1) <= 1e-5


def test_mos_ac_refusals(cap_p):
    with pytest.raises(RefusalError):
        mos_ac(cap_p, 1.0, [-1.0])
    with pytest.raises(RefusalError):
        mos_ac(cap_p, 1.0, [1.0], tau_n=0.0)
    st = MOSStack(t_ox=10e-7, N_sub=1e17, sub_type="p", Dit=dit_const(1e11))
    with pytest.raises(RefusalError):
        mos_ac(MOSCapacitor1D(st, C), 1.0, [1.0])
