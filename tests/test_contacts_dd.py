"""Flux contacts in the coupled drift-diffusion solver (spec D3 contacts rows; research/1219/contacts-report.md 3.2, 3.4).

Rows: test_schottky_iv (SPEC: n-Si 1e16, 3 um, phi_B 0.8 V, A** 110, parity constants; Sze-Ng eq. 81-82 quadrature
1.95681e-6, 7.35244e-4, -3.48990e-7 A/cm2 at +0.05, +0.20, -1.0 V within 1 %; |J(0)| < 1e-12), test_schottky_devsim
(same device against DEVSIM 2.13.0 robin-contact run, contacts/schottky_devsim.out, 1e-3), test_surface_recombination
(SPEC: n+p diode, N_A 1e16, 0.4 V, S = 0, 1e3, 1e4, 1e5 cm/s; J(S) - J(ohmic back) = -8.66968e-5, -7.92542e-5,
-4.47103e-5, -8.34362e-6 A/cm2 analytic finite-base formula, 1 %; DEVSIM srv_devsim.out 1e-3), test_srv_limits (T8:
S -> infinity approaches the ohmic contact: 0.103 % at 1e7 cm/s (the report rounds this to "within 0.1 %"; DEVSIM
1.0e-3), about 1e-4 at 1e8; S = 0 gives zero minority flux into the contact).
Note: schottky_devsim.py sets taun = taup = 1e-6 at device level, but the run's numbers are those of DEVSIM's region
default 1e-5 (with 1e-5 the solver matches it to 7e-6 forward and 6e-5 reverse; with 1e-6 the reverse current is
4 % higher from depletion-region generation). Both tests here use 1e-5.
"""
import numpy as np
import pytest

from drift_diffusion_tcad.constants import get_constants
from drift_diffusion_tcad.dd import constant_models, solve_bias_1d, sweep
from drift_diffusion_tcad.mesh.grid1d import Mesh1D
from drift_diffusion_tcad.physics.recombination import srh
from drift_diffusion_tcad.structure import Contact, Device1D

PAR = get_constants("devsim_parity")
L_SCH = 3e-4
X_SCH = np.unique(np.r_[np.geomspace(1e-8, 1e-4, 300) - 1e-8, np.linspace(1e-4, L_SCH, 200)])


def _schottky_device():
    return Device1D(Mesh1D(X_SCH), 1e16, 0.0, [Contact("sch", 0, kind="schottky", barrier=0.8),
                                                Contact("ohm", len(X_SCH) - 1)])


@pytest.fixture(scope="module")
def schottky_iv():
    dev = _schottky_device()
    fwd = sweep(dev, "sch", [0.0, 0.05, 0.1, 0.15, 0.2, 0.25], PAR, models=constant_models(1e-5), step=0.05)
    rev = sweep(dev, "sch", [-0.5, -1.0], PAR, models=constant_models(1e-5), step=0.05)
    return {r.bias["sch"]: r for r in fwd + rev}


def test_schottky_iv(schottky_iv):
    ted = {0.05: 1.95681e-6, 0.20: 7.35244e-4, -1.0: -3.48990e-7}
    for v, J in ted.items():
        assert abs(schottky_iv[v].current["sch"] / J - 1) <= 0.01
    assert abs(schottky_iv[0.0].current["sch"]) < 1e-12
    for r in schottky_iv.values():
        assert r.current["sch"] == -r.current["ohm"]
        assert r.provenance["stop_continuity_over_J0"] <= 1e-12


def test_schottky_devsim(schottky_iv):
    dv = {0.05: 1.951468e-06, 0.1: 1.531321e-05, 0.15: 1.067571e-04, 0.2: 7.316143e-04, 0.25: 4.991196e-03,
          -0.5: -3.445463e-07, -1.0: -3.504892e-07}
    for v, J in dv.items():
        assert abs(schottky_iv[v].current["sch"] / J - 1) <= 1e-3, v


NA, ND, XJ, L_SRV = 1e16, 1e19, 0.5e-4, 10.5e-4


def _srv_mesh():
    x = np.r_[np.linspace(0, XJ - 2e-6, 60), XJ - np.geomspace(1e-8, 2e-6, 80)[::-1], XJ + np.geomspace(1e-8, 2e-6, 80),
              np.linspace(XJ + 2e-6, L_SRV, 800), XJ]
    return np.unique(np.round(x, 15))


def _srv_current(S):
    x = _srv_mesh()
    dev = Device1D(Mesh1D(x), np.where(x < XJ, ND, 0.0), np.where(x < XJ, 0.0, NA),
                   [Contact("top", 0), Contact("bot", len(x) - 1, surface_recomb=S)])
    return solve_bias_1d(dev, {"top": -0.4}, PAR, models=constant_models(1e-5))


@pytest.fixture(scope="module")
def srv():
    return {S: _srv_current(S) for S in (None, 0.0, 1e3, 1e4, 1e5, 1e7, 1e8)}


def test_surface_recombination(srv):
    J_ohm = srv[None].current["top"]
    ana = {0.0: -8.66968e-5, 1e3: -7.92542e-5, 1e4: -4.47103e-5, 1e5: -8.34362e-6}
    dv = {0.0: -8.641976e-05, 1e3: -7.897683e-05, 1e4: -4.449774e-05, 1e5: -8.295586e-06}
    for S, expected in ana.items():
        dJ = abs(srv[S].current["top"]) - abs(J_ohm)
        assert abs(dJ / expected - 1) <= 0.01, (S, dJ)
        assert abs(dJ / dv[S] - 1) <= 1e-3, (S, dJ)


def test_srv_limits(srv):
    J_ohm = srv[None].current["top"]
    assert abs(srv[1e7].current["top"] / J_ohm - 1) <= 2e-3   # 1.03e-3 here, DEVSIM 1.0e-3 (srv_devsim.out)
    assert abs(srv[1e8].current["top"] / J_ohm - 1) <= 2e-4
    r0 = srv[0.0]
    # S = 0: no electron flux through the back contact, so the electron current on the last edge is exactly the
    # recombination in the contact node's half cell: Jn[-1] = -q R V_last
    x = _srv_mesh()
    R = srh(r0.state.n[-1:], r0.state.p[-1:], PAR, 1e-5, 1e-5)[0][0]
    assert abs(r0.Jn[-1] / (-PAR.q * R * 0.5 * (x[-1] - x[-2])) - 1) <= 1e-6   # face-flux rounding: 3.5e-8
