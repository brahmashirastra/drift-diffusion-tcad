"""D5 MOS quasi-static C-V (spec: specs/D5_mos.md; research/1219/tests/SPEC.md sec. D5; guides/D5.md).

Stack: p 1e17, t_ox 10 nm, phi_ms 0, Q_f 0, eps 11.7/3.9, codata2022 unless a test says parity. Gate condition
psi_gate = V_G - phi_ms + psi_bulk (referee fix 1). First silicon cell <= 0.1 nm (D5-16).

Rows and classes: test_mos_closed_forms (T2), test_mos_closed_forms_parity (T2), test_flatband (T6, 1e-12 V),
test_lf_curve (5e-4 abs), test_lf_minimum (5e-4, 5 mV), test_hf_cmin (frozen: 2 % at V_T, 0.5 % at 3 V; Brews per
verify list D1: 0.2270 within 1 % at psi_s = 2 phi_F, 0.2186 within 0.5 % deep inversion), test_vt_numeric (2 mV),
test_qf_shift (T2), test_mos_devsim_lf_parity (1e-4 rel on DEVSIM's own 455-node set), plus extra rows: numerical LF vs
the exact charge integral at the solver's own psi_s (2e-4, D5 guide sec. 6), golden extrapolated curve (T10), limits,
Gauss balance, mesh refusal. Expected values: guides/D5.md sec. 4 (own calc, two codes), golden/out/g5_* (DEVSIM).
"""
import json
from pathlib import Path

import numpy as np
import pytest
from tolerance import assert_abs, assert_rel, assert_T2, assert_T10

from drift_diffusion_tcad.constants import check_mode, get_constants
from drift_diffusion_tcad.errors import ModeMismatchError, RefusalError
from drift_diffusion_tcad.mesh.grid1d import Mesh1D
from drift_diffusion_tcad.mos.analytic import MOSStack, closed_forms, lf_capacitance, lf_minimum, psi_s_of_vg
from drift_diffusion_tcad.mos.quasi_static import (
    MOSCapacitor1D,
    lf_minimum_numeric,
    mos_cv,
    mos_mesh,
    threshold_voltage,
)

DATA = Path(__file__).parent / "data" / "devsim" / "g5_mos_lf.json"
CODATA = get_constants("codata2022")
PARITY = get_constants("devsim_parity")
STACK = MOSStack()


@pytest.fixture(scope="module")
def g5():
    return json.loads(DATA.read_text())


def _devsim_mesh(g5):
    x = np.array(g5["mesh"]["x_cm"])
    i0 = g5["mesh"]["iif"]
    mat = np.array(["SiO2"] * i0 + ["Si"] * (len(x) - 1 - i0), dtype=object)
    return Mesh1D(x, mat), i0


def test_mos_closed_forms():
    cf = closed_forms(STACK, CODATA)
    assert_T2(cf["phi_F"], "0.41669")
    assert_T2(cf["W_max"] * 1e7, "103.81")
    assert_T2(cf["C_ox"] * 1e6, "0.34531")
    assert_T2(cf["C_min_over_Cox"], "0.2242")
    assert_T2(cf["L_D"] * 1e7, "12.929")
    assert_T2(cf["C_FB_over_Cox"], "0.6988")
    assert_T2(cf["V_T"], "1.3150")


def test_mos_closed_forms_parity():
    cf = closed_forms(STACK, PARITY)
    assert_T2(cf["V_T"], "1.3038")
    assert_T2(cf["C_min_over_Cox"], "0.2195")
    assert_T2(cf["W_max"] * 1e7, "101.23")


@pytest.mark.parametrize("phi_ms", [0.0, -0.927, 0.3])
def test_flatband(phi_ms):
    st = MOSStack(phi_ms=phi_ms)
    dev = MOSCapacitor1D(st, CODATA)
    dev.solve(phi_ms)
    assert abs(dev.psi_s) <= 1e-12
    # the plan's old gate condition (psi = V_G - phi_ms) would leave psi_s = -psi_bulk = +0.417 V here
    assert abs(dev.psi[0] - (phi_ms - st.phi_ms + dev.psib)) == 0.0


def test_lf_curve():
    V = [-1.0, 0.0, 0.3, 0.6, 0.9, 1.3150, 1.5, 2.0, 3.0]
    exp = [0.94660, 0.69884, 0.44823, 0.32881, 0.27157, 0.36624, 0.79279, 0.93948, 0.97315]
    r = mos_cv(STACK, V, CODATA)
    assert_abs(r.C_lf / r.C_ox, exp, 5e-4, "LF curve")


def test_lf_minimum():
    c, v, _ = lf_minimum(STACK, CODATA)          # exact charge integral
    assert abs(c - 0.2424) <= 5e-4 and abs(v - 1.1741) <= 5e-3
    cn, vn = lf_minimum_numeric(STACK, CODATA)   # numerical solver
    assert abs(cn - 0.2424) <= 5e-4 and abs(vn - 1.1741) <= 5e-3


def test_hf_cmin():
    cf = closed_forms(STACK, CODATA)
    vt = cf["V_T"]
    r = mos_cv(STACK, [vt, 3.0], CODATA)
    frozen = r.extra["C_hf_frozen"] / r.C_ox
    brews = r.extra["C_hf_brews"] / r.C_ox
    # frozen-minority regression rows (D5-04, D5-06)
    assert abs(frozen[0] / 0.2242 - 1) <= 0.02 and abs(frozen[0] - 0.22700) <= 5e-4
    assert_rel(frozen[1], 0.21558, 0.005, "frozen 3 V")
    # Brews (default HF, verify list D1; cv-report finding 5)
    assert_rel(brews[0], 0.2270, 0.01, "Brews at 2 phi_F")
    assert_rel(brews[1], 0.2186, 0.005, "Brews deep inversion")
    assert np.array_equal(r.C_hf, r.extra["C_hf_brews"])  # default HF definition is Brews
    # delta depletion stays above Brews in strong inversion (2.5 %, cv-report finding 5)
    assert cf["C_min_over_Cox"] > brews[1] * 1.02


def test_vt_numeric():
    vt = threshold_voltage(STACK, CODATA)
    assert abs(vt - 1.3150) <= 2e-3
    assert abs(vt - closed_forms(STACK, CODATA)["V_T"]) <= 1e-4   # measured 2e-5 V on the default mesh


def test_qf_shift():
    st = MOSStack(Qf=1e11)
    cf0, cf1 = closed_forms(STACK, CODATA), closed_forms(st, CODATA)
    assert_T2(cf1["V_FB"] - cf0["V_FB"], "-4.640e-2")
    dev = MOSCapacitor1D(st, CODATA)
    dev.solve(cf1["V_FB"])
    assert abs(dev.psi_s) <= 1e-12


def test_mos_devsim_lf_parity(g5):
    """SPEC row: parity constants on DEVSIM's own node set (455 nodes; SPEC says 456, the golden base set has 455)."""
    mesh, i0 = _devsim_mesh(g5)
    r = mos_cv(STACK, [-2.0, -1.0, 0.5, 1.5, 3.0], PARITY, {"mesh": mesh, "iif": i0})
    assert_rel(r.C_lf / r.C_ox, [0.97296, 0.94638, 0.34949, 0.80224, 0.97317], 1e-4, "DEVSIM LF parity")


@pytest.mark.parametrize("mode", ["codata2022", "devsim_parity"])
def test_mos_devsim_lf_parity_full_curve(g5, mode):
    """All 101 gate voltages, same mesh, same constants: exact linear-response C vs DEVSIM's 1 mV symmetric
    difference (measured: median 5e-8, max 1.8e-5 near V_T, the finite-difference error)."""
    fx = g5["modes"][mode]
    consts = get_constants(mode)
    check_mode(fx["constants_mode"], consts)
    mesh, i0 = _devsim_mesh(g5)
    r = mos_cv(STACK, fx["VG_ideal"], consts, {"mesh": mesh, "iif": i0})
    assert_rel(r.C_lf / r.C_ox, fx["C_m1"], 1e-4, f"{mode} full curve")
    assert np.median(np.abs(r.C_lf / r.C_ox / np.array(fx["C_m1"]) - 1)) < 1e-6


def test_mode_mismatch_refused_mos(g5):
    with pytest.raises(ModeMismatchError):
        check_mode(g5["modes"]["devsim_parity"]["constants_mode"], CODATA)


def test_lf_vs_analytic_own_psi():
    V = np.linspace(-2.0, 3.0, 51)
    r = mos_cv(STACK, V, CODATA)
    ref = lf_capacitance(r.psi_s, STACK, CODATA)
    assert_rel(r.C_lf, ref, 2e-4, "LF vs exact charge integral")


@pytest.mark.medium
def test_lf_vs_golden_extrapolated(g5):
    """T10: finer own mesh vs DEVSIM's mesh-extrapolated curve (4 meshes, order 2.0), every point -2..3 V."""
    fx = g5["modes"]["codata2022"]
    r = mos_cv(STACK, fx["VG_ideal"], CODATA, {"n_si": 800, "n_ox": 80, "h_si0": 5e-10})
    assert_T10(r.C_lf / r.C_ox, fx["C_extrap"])
    assert_abs(r.psi_s, fx["psi_s_finest"], 1e-5, "psi_s vs DEVSIM finest")


def test_limits():
    r = mos_cv(STACK, [-3.0, 3.0], CODATA)
    assert np.all(r.C_lf / r.C_ox >= 0.97)
    assert np.all(r.C_lf < r.C_ox)


def test_gauss_balance():
    dev = MOSCapacitor1D(MOSStack(Qf=3e11), CODATA)
    for v in np.linspace(0.0, 2.0, 21):
        dev.solve(v)
        assert abs(dev.gauss_residual()) <= 1e-12 * abs(dev.Q_gate) + 1e-20


def test_analytic_inverse():
    for v in (-1.0, 0.0, 0.7, 1.3150, 2.5):
        ps = psi_s_of_vg(v, STACK, CODATA)
        dev = MOSCapacitor1D(STACK, CODATA)
        for vv in np.linspace(0.0, v, 15):
            dev.solve(vv)
        assert abs(dev.psi_s - ps) <= 5e-5   # mesh-limited (D5 guide: 1e-5 V at V_T)


def test_n_type_mirror():
    """An n-type stack is the p-type stack mirrored: C(V) = C_p(-V) with the same magnitudes."""
    stn = MOSStack(sub_type="n")
    rp = mos_cv(STACK, [0.6, 1.3150, 3.0], CODATA)
    rn = mos_cv(stn, [-0.6, -1.3150, -3.0], CODATA)
    assert_rel(rn.C_lf, rp.C_lf, 1e-10, "n mirror LF")
    assert_rel(rn.C_hf, rp.C_hf, 1e-10, "n mirror HF")
    assert abs(closed_forms(stn, CODATA)["V_T"] + closed_forms(STACK, CODATA)["V_T"]) < 1e-15


def test_mesh_refuses_coarse_interface_cell():
    with pytest.raises(RefusalError):
        mos_mesh(STACK, h_si0=2e-8)
    with pytest.raises(RefusalError):
        mos_cv(STACK, [0.0], CODATA, {"hf_mode": "delta"})
    with pytest.raises(RefusalError):
        MOSStack(t_ox=-1e-7)
    with pytest.raises(RefusalError):
        MOSStack(N_sub=0.0)


@pytest.mark.parametrize("mode", ["codata2022", "devsim_parity"])
def test_mos_closed_forms_vs_derivation(mode):
    """Package closed forms vs the independent 50-digit derivation (tests/derivations/device.py) at 1e-12."""
    from derivations import device as dv
    ref = dv.mos_closed_forms(mode=mode)
    cf = closed_forms(STACK, get_constants(mode))
    for k_pkg, k_ref in (("phi_F", "phi_F"), ("W_max", "W_max"), ("C_ox", "C_ox"), ("C_min_over_Cox", "Cmin_over_Cox"),
                         ("L_D", "L_D"), ("C_FB_over_Cox", "CFB_over_Cox"), ("V_T", "V_T")):
        assert_rel(cf[k_pkg], ref[k_ref], 1e-12, k_pkg)
    assert_rel(closed_forms(MOSStack(Qf=1e11), get_constants(mode))["V_FB"], dv.qf_shift(mode=mode), 1e-12, "Q_f")
    assert_rel(closed_forms(MOSStack(N_m=2e10, x_m=4e-7), get_constants(mode))["V_FB"],
               dv.mobile_ion_shift(2e10, 4e-7, mode=mode), 1e-12, "N_m")


def test_top_level_api_keywords():
    import drift_diffusion_tcad as ddt
    r = ddt.mos_cv(STACK, [0.0], CODATA, hf_mode="frozen")
    assert r.hf_mode == "frozen" and abs(r.C_lf[0] / r.C_ox - 0.69884) <= 5e-5


def test_mos_mesh_convergence_order():
    """T7: C_LF, Brews C_HF and psi_s converge at order 2 under uniform subdivision (ratio 2) of a graded mesh, as
    DEVSIM's g5 run does (golden MANIFEST: order 2.0); measured 1.99-2.00 at -1, 0.6, 1.1741, 1.3150, 2 V."""
    from tolerance import assert_T7

    V = [-1.0, 0.6, 1.1741, 1.3150, 2.0]
    base, iif, _ = mos_mesh(STACK, n_ox=10, h_si0=4e-9, n_si=100)
    out = []
    for m in (1, 2, 4, 8):
        x = np.concatenate([[base.x[0]]] + [np.linspace(a, b, m + 1)[1:] for a, b in zip(base.x[:-1], base.x[1:])])
        r = mos_cv(STACK, V, CODATA, mesh=Mesh1D(x, np.repeat(base.material, m)), iif=iif * m)
        out.append(np.r_[r.C_lf / r.C_ox, r.extra["C_hf_brews"] / r.C_ox, r.psi_s])
    d = np.abs(np.diff(np.array(out), axis=0))
    assert_T7(np.log2(d[:-1] / d[1:]).ravel(), 2.0)
