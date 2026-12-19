"""Temperature machinery against Sproul & Green 1991 (all 21 cells, 275-375 K; tolerance class T11, marker
``measured``). Complements tests/test_sproul_diode.py (300 K, measured D_n as input): here nothing measured goes in
except the structure, so the n_i temperature law and Klaassen's minority mobility are both under test.

Data: tests/data/measured/sproul1991_tableI.csv (Sproul & Green, JAP 70, 846 (1991), DOI 10.1063/1.349645, Table I,
PDF p5, page read by the models run): I01, N_A, D_n, n_i with printed sigmas; caption I0e per temperature
(275 K 3.4(15) fA, 300 K 0.28(12) pA, 325 K 12(5) pA, 350 K 0.30(13) nA, 375 K 4.8(20) nA); base widths 278, 284, 284,
280 um (100, 10, 2, 0.5 ohm cm).

1. n_i law: physics.bgn.ni_lock_T(T) (1.0e10 at 300 K, Misiakos shape) vs Sproul's measured n_i(T): every point
   within 2 of its printed sigma.
2. Cell current: the 1D solver with Klaassen mobility (T-dependent), constants_at_T (n_i law), no narrowing
   (data-report F1), structure as test_sproul_diode.py (n+ 1e20 over 1 um, area 4 cm^2 x 1.025, tau 1 s), bias low
   enough for low injection (n/N_A <= 1e-3, at most 0.30 V). Compared with the base current I01 - I0e(T) at T11,
   sigma = Sproul's one-sigma on n_i^2 (2 sigma(n_i)/n_i), the D3 gate convention (verify-report group C).
"""
import csv
import math
from pathlib import Path

import numpy as np
import pytest

from drift_diffusion_tcad.constants import get_constants
from drift_diffusion_tcad.dd.solve import solve_bias_1d
from drift_diffusion_tcad.mesh.grid1d import Mesh1D
from drift_diffusion_tcad.physics.bgn import constants_at_T, ni_lock_T
from drift_diffusion_tcad.physics.models import ModelSet
from drift_diffusion_tcad.structure import Contact, Device1D

pytestmark = pytest.mark.measured
ROWS = [r for r in csv.DictReader(line for line in open(Path(__file__).parent / "data" / "measured" /
                                                        "sproul1991_tableI.csv") if not line.startswith("#"))]
W_UM = {"100": 278.0, "10": 284.0, "2": 284.0, "0.5": 280.0, "2*": 281.0}
I0E = {275: 3.4e-15, 300: 0.28e-12, 325: 12e-12, 350: 0.30e-9, 375: 4.8e-9}
AREA, XJ, ND_E = 4.0 * 1.025, 1e-4, 1e20


def test_ni_law_vs_sproul():
    for r in ROWS:
        T, ni, u = float(r["T_K"]), float(r["ni_cm3"]), float(r["u_ni_cm3"])
        assert abs(ni_lock_T(T) - ni) <= 2 * u, (r["rho_ohmcm"], T, ni_lock_T(T), ni, u)


def _cell(r):
    T, NA = float(r["T_K"]), float(r["NA_cm3"])
    W = W_UM[r["rho_ohmcm"]] * 1e-4
    c = constants_at_T(get_constants("codata2022", T=T))
    V = min(0.30, max(0.03, c.Vt * math.log(1e-3 * NA ** 2 / c.ni ** 2)))
    xe = np.linspace(0.0, XJ, 501)
    xb = [XJ]
    h = 2e-7
    while xb[-1] < W:
        h = min(h * 1.05, 2e-5)
        xb.append(xb[-1] + h)
    xb = np.array(xb)
    xb = XJ + (xb - XJ) * (W - XJ) / (xb[-1] - XJ)
    x = np.r_[xe, xb[1:]]
    dev = Device1D(Mesh1D(x), np.where(x <= XJ, ND_E, 0.0), NA, [Contact("top", 0), Contact("bot", len(x) - 1)])
    res = solve_bias_1d(dev, {"top": -V}, c, models=ModelSet(mobility="klaassen", tau_n=1.0, tau_p=1.0))
    return abs(res.current["bot"]) * AREA / math.expm1(V / c.Vt)


@pytest.fixture(scope="module")
def cells():
    out = [(r, _cell(r)) for r in ROWS]
    print("\nrho  T_K  pred/(I01-I0e)-1  sigma(n_i^2)")
    for r, cur in out:
        meas = float(r["I01_A"]) - I0E[int(float(r["T_K"]))]
        sig = 2 * float(r["u_ni_cm3"]) / float(r["ni_cm3"])
        print(f"{r['rho_ohmcm']:4s} {r['T_K']:4s} {cur / meas - 1:+8.3f}         {sig:.3f}")
    return out


def test_sproul_all_temperatures(cells):
    assert len(cells) == 21
    for r, cur in cells:
        meas = float(r["I01_A"]) - I0E[int(float(r["T_K"]))]
        sigma = 2 * float(r["u_ni_cm3"]) / float(r["ni_cm3"])
        assert abs(cur / meas - 1) <= 2 * sigma, (r["rho_ohmcm"], r["T_K"], cur / meas - 1, sigma)
