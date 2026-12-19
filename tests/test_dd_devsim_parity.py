"""D4 DEVSIM parity, phases B0-B3 (specs/D4_devsim_parity.md; tests/SPEC.md sec. D4; research/1219/guides/D4.md).

Same equations, same constants (devsim_parity mode), same nodes as DEVSIM 2.13.0's diode_1d.py and cap1d.py, so
any difference is numerical. Fixtures: tests/data/devsim/b1_diode_f128.json (extended precision), b1_diode_f64.json
(DEVSIM's shipped float64 settings), b3_cap1d.json, all written by scripts/make_devsim_fixtures.py; golden tables
tests/data/golden/g3_b1_const*.csv, g4_cap1d.csv, g0_constants_B0.csv (research/1219/golden).

Every B1/B2 test runs twice: on ``reference`` (tests/reference/dd1d_indep.py, an independent implementation of
DEVSIM's equations) and on ``package`` (drift_diffusion_tcad.dd, the D3 solver), with the same tolerances.

Rows and tolerance classes:
  test_b0_parameters                T1 (V_t to 1e-15)
  test_parity_fixture_mode_refused  T8
  test_b1_mesh_is_devsim_node_list  T1 (bitwise node list, junction node net doping exactly 0)
  test_b1_equilibrium_potential     T9a potential (1e-12 V node by node; contact values -/+0.4768597199126637 V)
  test_b1_current_float128          T9a current (1e-9) vs 1.2059244520e-07 ... 1.8155154839e-02 A/cm^2
  test_b1_zero_bias                 |J(0)| <= 1e-20 A/cm^2
  test_b1_current_float64_shipped   T9b at 0.4, 0.5 V; sign at 0.1-0.3 V
  test_b1_second_length_1um         T9a, informative (guide Q5): 1 um diode on DEVSIM's 4651 nodes
  test_b1_needs_identical_mesh      T8 (junction ps 10 nm moves J(0.5 V) by about 7.5e-5: a mesh change fails T9a)
  test_b2_vbi                       V_bi to 1e-9 V (D4-12)
  test_b2_decomposition             T2 on quoted digits (D4-13, D4-14), T6 sum, analytic 1e-3
  test_b2_no_ideality_gate          T2 slopes (D4-15), T8 (no slope gate)
  test_b3_cap_charge                T6 at 1e-12 (D4-16)
  test_devsim_fixtures_regenerate   10 digits (devsim marker, medium)
"""
from __future__ import annotations

import functools
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from golden import compare, isclose_digits, load_fixture, load_golden
from reference.dd1d_indep import Diode1D, sweep
from tolerance import assert_T1, assert_T2, assert_T9a_current, assert_T9a_potential, assert_T9b

from drift_diffusion_tcad.constants import contact_densities, contact_potential, get_constants
from drift_diffusion_tcad.devsim_mesh import devsim_diode_device, devsim_diode_mesh
from drift_diffusion_tcad.errors import ModeMismatchError

ROOT = Path(__file__).resolve().parent.parent
MODE = "devsim_parity"
F128 = load_fixture("b1_diode_f128", MODE)
F64 = load_fixture("b1_diode_f64", MODE)
CAP = load_fixture("b3_cap1d", MODE)
VOLTS = F128["bias"]  # 0.0 ... 0.5 V on "top" (p side)
TAU = 1e-8            # diode_1d.py l.24-25 (not simple_physics' 1e-5 default)

# SPEC D4 rows (harvest D4-02, D4-07, D4-13, D4-14, D4-15): quoted strings, compared at T2 or T9a.
J_F128 = {0.1: "1.2059244520e-07", 0.2: "1.1410028471e-06", 0.3: "1.5927517197e-05", 0.4: "4.4875411900e-04",
          0.5: "1.8155154839e-02"}
PSI_CONTACT = 0.4768597199126637
DIFF_PART = {0.1: "4.164027e-09", 0.2: "1.925015e-07", 0.3: "8.710579e-06", 0.4: "3.933316e-04", 0.5: "1.771634e-02"}
REC_PART = {0.1: "1.1643e-07", 0.2: "9.4850e-07", 0.3: "7.2169e-06", 0.4: "5.5423e-05", 0.5: "4.3881e-04"}
SLOPES = ("102.46", "87.35", "68.97", "62.23")  # mV/dec, secants 0.1-0.2 ... 0.4-0.5 V


# ---------------------------------------------------------------------------------------------- backends
def _reference_run(variant="diode_1d"):
    c = get_constants(MODE)
    dev = devsim_diode_device(variant)
    d = Diode1D(dev.mesh.x, dev.Nd, dev.Na, q=c.q, k=c.k, eps0=c.eps0, eps_r=c.eps_si, ni=c.ni, mun=c.mu_n,
                mup=c.mu_p, taun=TAU, taup=TAU, T=c.T)
    return sweep(d, VOLTS)


def _package_run(variant="diode_1d"):
    """Run the package's D3 solver (dd.solve_bias_1d, constant mobility, SRH tau 1e-8) on the DEVSIM device."""
    from drift_diffusion_tcad import dd
    from drift_diffusion_tcad.physics.models import ModelSet

    solve = dd.solve_bias_1d
    models = ModelSet(mobility="constant", recombination=("srh",), tau_n=TAU, tau_p=TAU)
    c = get_constants(MODE)
    dev = devsim_diode_device(variant)
    out, guess = [], None
    for V in VOLTS:
        r = solve(dev, {"top": V, "bot": 0.0}, c, models=models, guess=guess)
        guess = r
        J = r.current["top"]
        diff = float(r.Jn[0] + r.Jp[-1])
        out.append({"V": V, "psi": r.state.psi, "n": r.state.n, "p": r.state.p, "J": J, "diff": diff,
                    "rec": J - diff, "result": r})
    return out


BACKENDS = {"reference": _reference_run, "package": _package_run}


@functools.cache
def _cached(backend, variant):
    return BACKENDS[backend](variant)


@pytest.fixture(scope="module", params=list(BACKENDS))
def b1(request):
    """Sweep 0 ... 0.5 V on DEVSIM's 465-node list, per backend."""
    return _cached(request.param, "diode_1d")


def _rec(run, V):
    return next(r for r in run if abs(r["V"] - V) < 1e-12)


# ---------------------------------------------------------------------------------------------- B0
def test_b0_parameters():
    c = get_constants(MODE)
    par = F128["parameters"]  # DEVSIM's region parameters as stored in the run
    assert_T1(c.q, par["ElectronCharge"])
    assert_T1(c.eps_si * c.eps0, par["Permittivity"])
    assert_T1(c.ni, par["n_i"])
    assert_T1(c.T, par["T"])
    assert_T1(c.mu_n, par["mu_n"])
    assert_T1(c.mu_p, par["mu_p"])
    assert_T1(c.ni, par["n1"])
    assert_T1(c.ni, par["p1"])
    assert_T1(c.Vt, par["V_t"])  # k T / q evaluated the same way as DEVSIM's kT/ElectronCharge
    assert abs(c.Vt - 0.025887193125) <= 1e-15
    assert (c.q, c.k, c.eps0, c.eps_si, c.eps_ox, c.ni) == (1.6e-19, 1.3806503e-23, 8.85e-14, 11.1, 3.9, 1.0e10)
    assert (c.tau_n, c.tau_p) == (1e-5, 1e-5)  # simple_physics default; diode_1d overrides to 1e-8 (TAU)
    # The golden B0 table (13 printed digits) agrees too, through the harness.
    g0 = load_golden("g0_constants_B0")
    for quantity, value in (("q_C", c.q), ("k_J_per_K", c.k), ("eps_0_F_per_cm", c.eps0), ("eps_si_rel", c.eps_si),
                            ("eps_ox_rel", c.eps_ox), ("n_i_cm-3", c.ni), ("region V_t at 300 K (V)", c.Vt)):
        row = g0.row(quantity=quantity)
        compare(g0, "devsim_value", [value], unit=g0.unit("devsim_value", row), mode=MODE, tol="T2",
                where={"quantity": quantity}).check()


def test_parity_fixture_mode_refused():
    with pytest.raises(ModeMismatchError):
        load_fixture("b1_diode_f128", "codata2022")
    with pytest.raises(ModeMismatchError):
        compare("g3_b1_const", "I_top_mesh1", [1.0], unit="A/cm^2", mode="codata2022", key="V", at=[0.1])


# ---------------------------------------------------------------------------------------------- B1
def test_b1_mesh_is_devsim_node_list():
    x = devsim_diode_mesh().x
    ref = np.array(F128["mesh"]["x_cm"])
    assert x.size == F128["mesh"]["n_nodes"] == 465
    assert np.array_equal(x, ref)  # bit for bit (guide P5)
    dev = devsim_diode_device()
    j = int(np.nonzero(x == 0.5e-5)[0][0])
    assert dev.net[j] == 0.0 and dev.total[j] == 2e18  # DEVSIM step(0) = 1 (guide P4)
    assert np.all(dev.net[:j] == -1e18) and np.all(dev.net[j + 1:] == 1e18)


def test_b1_equilibrium_potential(b1):
    c = get_constants(MODE)
    psi_dev = np.array(F128["psi"][0])
    assert_T9a_potential(psi_dev[[0, -1]], [-PSI_CONTACT, PSI_CONTACT])
    # the package's contact formulas give DEVSIM's contact values
    assert_T9a_potential(contact_potential(np.array([-1e18, 1e18]), c), [-PSI_CONTACT, PSI_CONTACT])
    # Contact densities: class T9a current (1e-9), because the minority contact value sets the minority flux
    # linearly. (The package adds DEVSIM's 1e-10 cm^-3 to the minority value too, 100 + 1e-10 instead of
    # n_i^2/(1e18 + 1e-10); a 1e-12 relative offset, noted in NOTES-d4-parity.md, no effect on any result.)
    n_c, p_c = contact_densities(np.array([-1e18, 1e18]), c)
    assert_T9a_current(n_c, [F128["n"][0][0], F128["n"][0][-1]])
    assert_T9a_current(p_c, [F128["p"][0][0], F128["p"][0][-1]])
    run0 = _rec(b1, 0.0)
    assert_T9a_potential(run0["psi"], psi_dev)


def test_b1_current_float128(b1):
    J = np.array([_rec(b1, V)["J"] for V in VOLTS[1:]])
    for V, Jv in zip(VOLTS[1:], J):
        assert_T9a_current(Jv, float(J_F128[V]))
    assert_T9a_current(J, [c["top"] for c in F128["current"][1:]])
    # the same check through the reusable harness against the golden table (DEVSIM's nodes = mesh1 column)
    compare("g3_b1_const", "I_top_mesh1", J, unit="A/cm^2", mode=MODE, tol="T9a_current", key="V",
            at=VOLTS[1:]).check()
    # and node by node at every bias
    for k, V in enumerate(VOLTS):
        assert_T9a_potential(_rec(b1, V)["psi"], F128["psi"][k])


def test_b1_zero_bias(b1):
    assert abs(_rec(b1, 0.0)["J"]) <= 1e-20
    assert abs(F128["current"][0]["top"]) <= 1e-20  # float128 fixture -6.9e-27


def test_b1_current_float64_shipped(b1):
    top = np.array([c["top"] for c in F64["current"]])
    bot = np.array([c["bot"] for c in F64["current"]])
    spread = np.abs(top + bot)
    # DEVSIM's own float64 output as printed (D4-03) and its two-terminal mismatch (D4-04: 2.4 %, 3.3 %, 0.35 %)
    assert isclose_digits(top[4], 4.4875293238e-04, 11) and isclose_digits(top[5], 1.8155155173e-02, 11)
    for k, quoted in ((1, "2.45e-2"), (2, "3.26e-2"), (3, "3.54e-3"), (4, "1.51e-4"), (5, "4.16e-6")):
        assert_T2(spread[k] / abs(top[k]), quoted)
    # our minority-flux current vs DEVSIM float64: T9b where DEVSIM's own gap is below 1e-3, sign elsewhere
    J = np.array([_rec(b1, V)["J"] for V in VOLTS])
    ok = spread / np.abs(top) < 1e-3
    assert list(np.nonzero(ok[1:])[0] + 1) == [4, 5]  # only 0.4 and 0.5 V qualify
    assert_T9b(J[ok], top[ok], spread[ok])
    assert np.all(np.sign(J[1:4]) == np.sign(top[1:4]))
    # and DEVSIM float64 vs DEVSIM float128: printed value is 3.9 % low at 0.1 V (guide P2)
    assert_T2((top[1] - F128["current"][1]["top"]) / F128["current"][1]["top"], "-3.9e-2")


def test_b1_needs_identical_mesh(b1):
    backend = "package" if "result" in b1[0] else "reference"
    other = _package_run("ssac") if backend == "package" else _cached("reference", "ssac")
    assert devsim_diode_mesh("ssac").x.size == 257  # D4-10: 257 vs 465 nodes
    J_other, J_ref = _rec(other, 0.5)["J"], float(J_F128[0.5])
    move = (J_other - J_ref) / J_ref
    assert -1e-4 < move < -5e-5  # D4-10: 1.815516e-2 -> 1.815380e-2 (-7.5e-5)
    assert abs(move) > 1e4 * 1e-9  # four decades outside T9a: the node list is part of the fixture


@pytest.mark.medium
def test_b1_second_length_1um():
    """Informative second length (guide D4 sec. 9 Q5 default): the same diode at 1 um on DEVSIM's 4651 nodes vs
    DEVSIM float128 (fixture b1_diode_1um_f128; harvest D4-05 1.1666520427e-07 ... 1.7046247774e-03), T9a."""
    from drift_diffusion_tcad import dd
    from drift_diffusion_tcad.devsim_mesh import devsim_step_doping, mesh_points
    from drift_diffusion_tcad.mesh.grid1d import Mesh1D
    from drift_diffusion_tcad.physics.models import ModelSet
    from drift_diffusion_tcad.structure import Contact, Device1D

    fx = load_fixture("b1_diode_1um_f128", MODE)
    L = 1e-4
    x = mesh_points([ln for ln in fx["mesh"]["lines"]])
    assert x.size == fx["mesh"]["n_nodes"] == 4651 and fx["mesh"]["lines"][1][0] == L / 2
    Nd, Na = devsim_step_doping(x, xj=L / 2)
    dev = Device1D(Mesh1D(x), Nd, Na, contacts=[Contact("top", 0), Contact("bot", x.size - 1)])
    c = get_constants(MODE)
    models = ModelSet(mobility="constant", recombination=("srh",), tau_n=TAU, tau_p=TAU)
    quoted = ["1.1666520427e-07", "9.6029145659e-07", "7.7791451179e-06", "8.2111823697e-05", "1.7046247774e-03"]
    guess = None
    for k, V in enumerate(fx["bias"]):
        r = dd.solve_bias_1d(dev, {"top": V}, c, models=models, guess=guess)
        guess = r
        J = r.current["top"]
        if V == 0.0:
            assert abs(J) <= 1e-20
            continue
        assert_T9a_current(J, fx["current"][k]["top"])
        assert_T2(fx["current"][k]["top"], quoted[k - 1])


# ---------------------------------------------------------------------------------------------- B2
def test_b2_vbi(b1):
    c = get_constants(MODE)
    vbi = c.Vt * math.log(1e18 * 1e18 / c.ni ** 2)
    assert abs(vbi - 0.9537194398) <= 0.5e-10  # D4-12, T2
    psi = _rec(b1, 0.0)["psi"]
    assert abs((psi[-1] - psi[0]) - vbi) <= 1e-9


def _short_diode_tail(V):
    """Short-base diffusion current with Sze-Ng's tail-corrected depletion width (V_bi - V - 2kT/q, eq. 25), own
    calc from the D4 guide B2: J = q n_i^2 (D_n/(N_A W'_p) + D_p/(N_D W'_n)) (exp(V/V_t) - 1), W' = 0.05 um - W/2."""
    c = get_constants(MODE)
    N, Vt, q, eps = 1e18, c.Vt, c.q, c.eps_si * c.eps0
    vbi = Vt * math.log(N * N / c.ni ** 2)
    W = math.sqrt(2 * eps * (vbi - V - 2 * Vt) / q * (2 / N))
    Wq = 0.5e-5 - W / 2
    return q * c.ni ** 2 * (c.mu_n * Vt / (N * Wq) + c.mu_p * Vt / (N * Wq)) * math.expm1(V / Vt)


def test_b2_decomposition(b1):
    for k, V in enumerate(VOLTS[1:], start=1):
        r = _rec(b1, V)
        assert_T2(r["diff"], DIFF_PART[V])
        assert_T2(r["rec"], REC_PART[V])
        assert abs(r["diff"] + r["rec"] - r["J"]) <= 1e-10 * abs(r["J"])  # T6: the parts sum to the B1 current
        assert_T9a_current(r["rec"], F128["q_int_usrh"][k])  # q int R against DEVSIM's own integral
        assert abs(r["diff"] / _short_diode_tail(V) - 1) <= 1e-3  # analytic, tail-corrected width


def test_b2_no_ideality_gate():
    J = [c["top"] for c in F128["current"][1:]]
    slopes = [100.0 / math.log10(J[i + 1] / J[i]) for i in range(4)]  # mV/dec over 0.1 V secants
    for s, quoted in zip(slopes, SLOPES):
        assert_T2(s, quoted)
    c = get_constants(MODE)
    ideal1, ideal2 = 1e3 * c.Vt * math.log(10), 2e3 * c.Vt * math.log(10)
    assert_T2(ideal1, "59.607") and assert_T2(ideal2, "119.215")
    # this diode never shows n = 1 or n = 2: no slope gate may be applied to B1 (that is D3's ideality test)
    assert all(abs(s / ideal1 - 1) > 0.02 and abs(s / ideal2 - 1) > 0.02 for s in slopes)


# ---------------------------------------------------------------------------------------------- B3
def test_b3_cap_charge():
    c = get_constants(MODE)
    analytic = c.eps_ox * c.eps0 * 1.0 / 1.0  # eps V / L, C/cm^2
    assert_T2(analytic, "3.4515e-13")
    q1, q2 = CAP["charge"]["contact1"], CAP["charge"]["contact2"]
    assert abs(q1 - analytic) <= 1e-12 * analytic and abs(q2 + analytic) <= 1e-12 * analytic
    from drift_diffusion_tcad.devsim_mesh import devsim_cap_mesh
    m = devsim_cap_mesh()
    assert np.array_equal(m.x, np.array(CAP["mesh"]["x_cm"])) and m.n_nodes == 11
    # box-method Laplace on DEVSIM's nodes (linear: exact on any mesh); contact charge = eps (psi_0 - psi_1)/h_0
    psi = 1.0 - (m.x - m.x[0]) / (m.x[-1] - m.x[0])
    assert_T9a_potential(psi, CAP["psi"])
    q_box = c.eps_ox_abs * (psi[0] - psi[1]) / m.h[0]
    assert abs(q_box - q1) <= 1e-12 * analytic
    compare("g4_cap1d", "Q_exact", [analytic], unit="C/cm^2", mode=MODE, tol="T2",
            where={"contact": "contact1"}).check()


# ---------------------------------------------------------------------------------------------- regenerate
@pytest.mark.devsim
@pytest.mark.medium
def test_devsim_fixtures_regenerate(tmp_path):
    subprocess.run([sys.executable, str(ROOT / "scripts" / "make_devsim_fixtures.py"), str(tmp_path)], check=True,
                   capture_output=True)
    for name in ("b1_diode_f128", "b1_diode_f64", "b1_diode_1um_f128", "b3_cap1d"):
        new = json.loads((tmp_path / f"{name}.json").read_text())
        old = load_fixture(name, MODE)
        assert new["devsim_info"]["version"] == old["devsim_info"]["version"] == "2.13.0"
        if "current" in old:
            for a, b in zip(new["current"], old["current"]):
                for key in ("top", "bot"):
                    if abs(b[key]) > 1e-20:
                        assert isclose_digits(a[key], b[key], 10), (name, key, a[key], b[key])
            if old.get("psi"):
                assert np.max(np.abs(np.array(new["psi"]) - np.array(old["psi"]))) <= 1e-12
        else:
            for key in ("contact1", "contact2"):
                assert isclose_digits(new["charge"][key], old["charge"][key], 10)
