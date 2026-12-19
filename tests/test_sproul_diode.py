"""Measured diode gate: Sproul & Green 1991 n+p cells at 300 K (spec D3; data-report F1, verify list group C).

Rows: test_sproul_numerics (the solver vs an independent analytic short-base current with the depletion edge and the
emitter term, within 1 %; measured 0.13-0.35 %), test_sproul_measured (marker measured, class T11: base current
I01 - I0e within 2 combined sigma, where sigma is Sproul's one-sigma on n_i^2 = 2 sigma(n_i)/n_i; data-report F1
finds all five within ONE sigma with DEVSIM, and the solver gives +6.7, +1.6, -7.1, -5.9, -9.0 % against 8.2, 8.0,
11.5, 11.7, 23.3 %, so the one-sigma statement is also asserted).
Structure per cell (as research/1219/data/devsim/sproul_devsim.py): n+ emitter 1e20 over 1 um (mu_p 100), p base N_A
and W from Table I, mu_n = measured D_n / U_T, tau 1 s (W/L -> 0), area 4 cm^2 x 1.025, n_i = 1.0e10 (plan lock),
no band-gap narrowing, codata2022. I01 = I(V) A / (e^{V/U_T} - 1) at V = 0.30 V (low injection).
"""
import csv
import math
from pathlib import Path

import numpy as np
import pytest

from drift_diffusion_tcad.constants import get_constants
from drift_diffusion_tcad.dd import ConstantMobility, Recombination, solve_bias_1d
from drift_diffusion_tcad.mesh.grid1d import Mesh1D
from drift_diffusion_tcad.structure import Contact, Device1D

C = get_constants("codata2022")
AREA = 4.0 * 1.025
XJ = 1e-4
ND_E = 1e20
I0E = 0.28e-12      # A, emitter saturation current at 300 K (Table I caption)
V = 0.30


def _rows():
    lines = [ln for ln in (Path(__file__).parent / "data" / "sproul1991_tableI_300K.csv").read_text().splitlines()
             if not ln.startswith("#")]
    return list(csv.DictReader(lines))


def _cell_current(NA, Dn, W):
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
    r = solve_bias_1d(dev, {"top": -V}, C, models=(Recombination(1.0, 1.0), ConstantMobility(Dn / C.Vt, 100.0)))
    assert r.current["bot"] < 0 < r.current["top"] or r.current["top"] < 0 < r.current["bot"]
    return abs(r.current["bot"]) * AREA / math.expm1(V / C.Vt)


@pytest.fixture(scope="module")
def cells():
    out = []
    for r in _rows():
        NA, Dn, W = float(r["NA_cm3"]), float(r["Dn_cm2s"]), float(r["W_um"]) * 1e-4
        out.append((r, _cell_current(NA, Dn, W)))
    return out


def test_sproul_numerics(cells):
    eps = C.eps_si_abs
    for r, I in cells:
        NA, Dn, W = float(r["NA_cm3"]), float(r["Dn_cm2s"]), float(r["W_um"]) * 1e-4
        Vbi = C.Vt * math.log(ND_E * NA / C.ni**2)
        xd = math.sqrt(2 * eps * (Vbi - V - 2 * C.Vt) / (C.q * NA))
        Ib = C.q * AREA * C.ni**2 * Dn / (NA * (W - xd))
        Ie = C.q * AREA * C.ni**2 * 100.0 * C.Vt / (ND_E * XJ)
        assert abs(I / (Ib + Ie) - 1) <= 0.01, (r["rho_ohmcm"], I / (Ib + Ie) - 1)


@pytest.mark.measured
def test_sproul_measured(cells):
    for r, I in cells:
        meas = float(r["I01_A"]) - I0E
        sigma = 2 * float(r["ni_sig"]) / float(r["ni_cm3"])
        dev = I / meas - 1
        assert abs(dev) <= 2 * sigma, (r["rho_ohmcm"], dev, sigma)
        assert abs(dev) <= sigma, (r["rho_ohmcm"], dev, sigma)
