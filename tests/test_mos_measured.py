"""D5 measured gate: Berman & Kerr (1974) HF C-V (tolerance class T11, marker ``measured``; research/1219/cv-report.md
findings 7-8 and sec. 3 item 4; data-report row 5). Reported, not release-blocking, until Ade decides (SPEC T11).

Data: tests/data/measured/berman_kerr_1974_fig4_27.csv (100 kHz, n-type, N_D 4.55e15, gate diameter 521 um; the
digitised points and the printed device values as read by the research runs; this file does not re-read the book).

Model: the package's quasi-static MOS solve (d5 ``mos.quasi_static.mos_cv``) with the HF capacitance by Brews' rule
(the default), eps_Si 11.7, n_i 1e10, T 300 K, body 4 um. Two stated calibrations, none tuned to the gate:
- C_ox x area from the measured accumulation point at +4.046 V (one point, model matched there): t_ox 532.7 A
  (the printed C_ox 6.5e-8 has 2 digits);
- one rigid V_FB shift (the authors aligned the axis to their own unprinted theory curve), fitted by grid search.

Gates (cv-report sec. 3 item 4):
- |C_model - C_meas| <= 3 % of C_ox at every digitised point (research prototype: 0.49 %, V_FB -0.354 V);
- blind N_D from the 1/C^2 slope over 45-95 pF, bias-corrected with the model's own curve, within 2 % of the printed
  4.60e15 (prototype 4.588e15).
"""
import math
from pathlib import Path

import numpy as np
import pytest

from drift_diffusion_tcad.constants import get_constants

mos_cv_mod = pytest.importorskip("drift_diffusion_tcad.mos.quasi_static")  # D5 module (d5-mos)
from drift_diffusion_tcad.mos.analytic import MOSStack  # noqa: E402

pytestmark = pytest.mark.measured

C = get_constants("codata2022")
DATA = Path(__file__).parent / "data" / "measured" / "berman_kerr_1974_fig4_27.csv"
AREA = math.pi * (521e-4 / 2) ** 2          # cm^2
ND_FIT, ND_SLOPE = 4.55e15, 4.60e15


def curve(tox, V, nd=ND_FIT, hf_mode="brews"):
    st = MOSStack(t_ox=tox, N_sub=nd, sub_type="n", phi_ms=0.0, t_body=4e-4)
    r = mos_cv_mod.mos_cv(st, np.atleast_1d(V), C, hf_mode=hf_mode)
    return r.C_hf * AREA


@pytest.fixture(scope="module")
def bk():
    rows = [ln for ln in DATA.read_text().splitlines() if ln and not ln.startswith("#")][1:]
    d = np.array([[float(v) for v in ln.split(",")] for ln in rows])
    Vm, Cm = d[:, 0], d[:, 1] * 1e-12
    tox = C.eps_ox_abs / 6.5e-8
    for _ in range(30):                     # secant on t_ox so the model hits the accumulation point
        f0 = curve(tox, Vm[-1])[0] - Cm[-1]
        f1 = curve(tox * 1.001, Vm[-1])[0] - Cm[-1]
        step = f0 * tox * 0.001 / (f1 - f0)
        tox -= step
        if abs(step) < 1e-15:
            break
    cox_a = C.eps_ox_abs / tox * AREA
    vf = np.linspace(-6, 6, 241)
    cf = curve(tox, vf)
    best = None
    for vfb in np.linspace(-0.8, 0.2, 1001):
        dev = (np.interp(Vm - vfb, vf, cf) - Cm) / cox_a
        e = float(np.max(np.abs(dev)))
        if best is None or e < best[0]:
            best = (e, float(vfb), dev)
    return dict(Vm=Vm, Cm=Cm, tox=tox, cox_a=cox_a, vf=vf, cf=cf, err=best[0], vfb=best[1], dev=best[2])


def test_bk_calibration(bk):
    """t_ox from the accumulation point is 532.7 A (C_ox x area 138.2 pF; printed C_ox gives 531.3 A)."""
    assert abs(bk["tox"] * 1e8 - 532.7) < 0.5
    assert abs(bk["cox_a"] * 1e12 - 138.20) < 0.1


def test_berman_kerr_cv(bk):
    """SPEC D5 row (D5-12, T11): one V_FB shift, then |dC| <= 3 % of C_ox at every point (expected about 0.5 %, a 6x
    margin), and the HF C_min plateau within 3 % of the measured 36.4 pF. Shape check only: N_D was fitted to the
    same curve (the blind-doping test below does not reuse it)."""
    assert bk["err"] <= 0.03
    assert abs(float(np.interp(-4.0, bk["vf"], bk["cf"])) * 1e12 / 36.4 - 1) <= 0.03
    assert -0.45 < bk["vfb"] < -0.25
    assert np.sqrt(np.mean(bk["dev"] ** 2)) <= 0.01


def test_bk_cmin(bk):
    """Deep-inversion HF capacitance vs the measured plateau 36.2-36.6 pF (reading error +-0.3 pF)."""
    cmin = float(np.interp(-4.0, bk["vf"], bk["cf"]) * 1e12)
    assert 35.9 <= cmin <= 36.9


def test_bk_blind_doping(bk):
    """1/C^2 slope over 45-95 pF gives about 5.07e15 on the data; the same method on the model curve is biased about
    +10 %, so the bias-corrected value must sit within 2 % of the printed slope value 4.60e15."""
    Vm, Cm = bk["Vm"], bk["Cm"]
    sel = (Cm > 45e-12) & (Cm < 95e-12)
    assert sel.sum() >= 5

    def nd_from(cvals):
        slope = np.polyfit(Vm[sel], (AREA / cvals) ** 2, 1)[0]
        return 2.0 / (C.q * C.eps_si_abs * abs(slope))

    nd_blind = nd_from(Cm[sel])
    nd_model = nd_from(curve(bk["tox"], Vm[sel] - bk["vfb"]))
    corrected = ND_FIT * nd_blind / nd_model
    assert abs(nd_blind / 5.07e15 - 1) < 0.02
    assert abs(corrected / ND_SLOPE - 1) <= 0.02
