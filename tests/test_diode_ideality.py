"""D3 diode current and ideality (spec D3; tests/SPEC.md D3 rows, research/1219/guides/D3.md sec. 6-8).

Rows: test_dd_current_regression (D3-10, T9a 1e-9: prototype and DEVSIM 2.13.0 extended precision agree),
test_short_base_srh_off (D3-09, independent analytic short-base formula, 2 %), test_ideality_srh_off (D3-02/04, 2 %),
test_ideality_srh_peak (D3-05/35/36, 1 %), test_ideality_length_matters (D3-35, T8).
Diode: N_A 1e16 (x<0) / N_D 1e17 (x>0), 4 um, mu 400/200, codata2022, n_i 1.0e10, eps_Si 11.7.
"""
import numpy as np
import pytest
from d3_helpers import CODATA, S1, central_slope, iv, models
from tolerance import assert_T9a_current

from drift_diffusion_tcad.dd import plan_diode, sweep

# D3 guide sec. 6: DEVSIM 2.13.0 extended precision (= independent prototype to 3e-15, 1.4e-10 at 0.3/0.4 V);
# 800 sinh nodes, junction at a face midpoint, tau 1e-8, const mu, codata constants in DEVSIM.
REF_D3 = {0.1: 1.3879754395e-06, 0.2: 1.1887093596e-05, 0.3: 1.0470389102e-04, 0.4: 1.3303209014e-03,
          0.5: 3.3303092569e-02, 0.6: 1.2877343974e+00, 0.7: 4.2180188106e+01, 0.8: 4.2541820783e+02}


def test_dd_current_regression():
    dev = plan_diode(800, junction="face")
    V = sorted(REF_D3)
    rs = sweep(dev, "anode", V, CODATA, models=models(1e-8), step=0.025)
    for r, v in zip(rs, V):
        assert_T9a_current(r.current["anode"], REF_D3[v])
        assert r.current["cathode"] == -r.current["anode"]
        assert r.provenance["constants_mode"] == "codata2022"


def test_short_base_srh_off():
    """Analytic short base: J = q n_i^2 (D_n/(N_A W_p) + D_p/(N_D W_n)) (e^{V/U_T} - 1), W from the depletion edges."""
    V, J = iv(None)
    c = CODATA
    NA, ND, vt = 1e16, 1e17, c.Vt
    Vbi = vt * np.log(NA * ND / c.ni**2)
    for v in (0.2, 0.3, 0.4):
        W = np.sqrt(2 * c.eps_si_abs * (Vbi - v) / c.q * (1 / NA + 1 / ND))
        xp, xn = W * ND / (NA + ND), W * NA / (NA + ND)
        Ja = c.q * c.ni**2 * (400 * vt / (NA * (2e-4 - xp)) + 200 * vt / (ND * (2e-4 - xn))) * np.expm1(v / vt)
        ratio = J[int(round(v * 100))] / Ja
        assert abs(ratio - 1) <= 0.02, (v, ratio)   # measured 0.9934, 0.9927, 0.9917 (D3-09)


@pytest.mark.medium
def test_ideality_srh_off():
    V, J = iv(None)
    Vm, sl = central_slope(V, J)
    m = (Vm >= 0.2 - 1e-9) & (Vm <= 0.5 + 1e-9)
    n_loc = sl[m] / S1
    assert np.all(np.abs(n_loc - 1) <= 0.02), n_loc


@pytest.mark.medium
def test_ideality_srh_peak():
    """tau 1e-8, 4 um: peak local slope in the SRH regime 109.1 mV/dec within 1 % (DEVSIM codata 109.11 at 0.18 V)."""
    V, J = iv(1e-8)
    Vm, sl = central_slope(V, J)
    m = Vm >= 0.05
    k = np.argmax(sl[m])
    assert abs(sl[m][k] / 109.1 - 1) <= 0.01, (sl[m][k], Vm[m][k])
    assert 0.12 <= Vm[m][k] <= 0.25
    assert sl[m][k] < 2 * S1   # n = 2 is not reached (referee item 3)


@pytest.mark.medium
def test_ideality_length_matters():
    """Same diode 0.3 um long: peak slope below 100 mV/dec (DEVSIM 77.3 at parity)."""
    V, J = iv(1e-8, length=0.3e-4, n_nodes=301)
    Vm, sl = central_slope(V, J)
    assert sl[Vm >= 0.05].max() < 100.0
