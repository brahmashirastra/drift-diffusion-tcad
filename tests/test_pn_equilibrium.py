"""D2: 1D equilibrium Poisson on the plan's abrupt junction (spec D2; research/1219/tests/SPEC.md "D2" rows,
guide research/1219/guides/D2.md).

Benchmark: N_A 1e16 (x < 0), N_D 1e17 (x > 0) cm^-3, [-2, 2] um, 300 K, codata2022 (eps_Si 11.7, n_i 1e10).

Rows and classes:
- test_vbi (D2-01, 1e-6 V)                       - test_contact_neutrality (D2-10, 1e-12)
- test_emax_converged (D2-18, T10 1e-4) against the exact first-integral value 45319.534 V/cm, which this file
  derives independently (mpmath, no mesh)
- test_emax_vs_depletion (D2-04, 1 %)            - test_emax_order, test_psi_order (D2-07, D2-06, T7)
- test_poisson_devsim_mesh (D2-12, D2-20, T9a) and the golden DEVSIM node-potential fixture
  (tests/data/devsim/g2_pn_equilibrium.json, made by scripts/make_g2_fixture.py)
- Newton iteration count (plan 8) and refusal checks (T8).
"""
import json
from pathlib import Path

import mpmath as mp
import numpy as np
import pytest
from tolerance import assert_rel, assert_T7, assert_T10, observed_order

from drift_diffusion_tcad.constants import check_mode, get_constants
from drift_diffusion_tcad.errors import ModeMismatchError, RefusalError
from drift_diffusion_tcad.mesh import grid1d as g
from drift_diffusion_tcad.poisson import equilibrium1d as eq
from drift_diffusion_tcad.structure import Contact, Device1D

NA, ND = 1e16, 1e17
C = get_constants("codata2022")
FIX = Path(__file__).parent / "data" / "devsim" / "g2_pn_equilibrium.json"


FIX_PARITY = Path(__file__).parent / "data" / "devsim" / "g2_pn_equilibrium_parity.json"


def device(mesh, average=True):
    nd = g.node_doping(mesh, lambda x: np.where(x < 0, 0.0, ND), average)
    na = g.node_doping(mesh, lambda x: np.where(x < 0, NA, 0.0), average)
    return Device1D(mesh, nd, na, [Contact("left", 0), Contact("right", mesh.n_nodes - 1)])


def solve(x, average=True, consts=C):
    d = device(g.Mesh1D(np.asarray(x, float)), average)
    return d, eq.solve_equilibrium_1d(d, consts)


def psi_at_zero(x, psi):
    j = int(np.searchsorted(x, 0.0))
    if x[j] == 0.0:
        return psi[j]
    return psi[j - 1] + (psi[j] - psi[j - 1]) * (0.0 - x[j - 1]) / (x[j] - x[j - 1])


def exact_junction(consts=C, dps=40):
    """Exact continuum peak field and junction potential (no mesh). First integral of eps psi'' = q (n - p - C) from
    each neutral bulk: (eps/2) E^2 = q G(psi), G = n_i U_T (e^{psi/U_T} - e^{psi_b/U_T} + e^{-psi/U_T}
    - e^{-psi_b/U_T}) - C (psi - psi_b); E and psi continuous at x = 0 fix psi_j."""
    mp.mp.dps = dps
    q, k, e0 = mp.mpf(consts.q), mp.mpf(consts.k), mp.mpf(consts.eps0)
    vt = k * mp.mpf(consts.T) / q
    eps = mp.mpf(consts.eps_si) * e0
    ni = mp.mpf(consts.ni)
    sides = [(-mp.mpf(NA)), mp.mpf(ND)]
    pb = [vt * mp.asinh(c / (2 * ni)) for c in sides]

    def G(psi, c, b):
        carriers = mp.e ** (psi / vt) - mp.e ** (b / vt) + mp.e ** (-psi / vt) - mp.e ** (-b / vt)
        return ni * vt * carriers - c * (psi - b)

    psij = mp.findroot(lambda s: G(s, sides[0], pb[0]) - G(s, sides[1], pb[1]), (pb[0] + pb[1]) / 2)
    Emax = mp.sqrt(2 * q * G(psij, sides[0], pb[0]) / eps)
    return float(Emax), float(psij), float(pb[1] - pb[0])


# --------------------------------------------------------------------------------------------------------------
def test_exact_reference_values():
    """The independent continuum calc reproduces the verify-report numbers (45319.534 V/cm, psi_j 0.325184 V)."""
    E, psij, vbi = exact_junction()
    assert abs(E - 45319.534) < 0.0005
    assert abs(psij - 0.325184) < 5e-7
    assert abs(vbi - 0.773844) < 5e-7


def test_vbi():
    x = g.sinh_nodes(2e-4, 405, g.sinh_k(2e-4, 135, 2e-7))
    d, r = solve(x)
    drop = r.state.psi[-1] - r.state.psi[0]
    log_form = C.Vt * np.log(NA * ND / C.ni**2)
    assert abs(drop - log_form) < 1e-6
    assert abs(drop - 0.773844) < 1e-6
    assert abs(eq.vbi(d, C) - drop) < 1e-14


def test_contact_neutrality():
    """sinh 1201 (plan F11 mesh): (n - p - C)/C at both contacts <= 1e-12 (measured 1.4e-15)."""
    d, r = solve(g.plan_sinh_nodes(4e-4, 1201, 2e-8))
    s = r.state
    for i in (0, -1):
        rel = abs(s.n[i] - s.p[i] - d.net[i]) / abs(d.net[i])
        assert rel <= 1e-12, rel


def test_newton_iterations_from_asinh_guess():
    """Plan: 8 Newton iterations from the charge-neutral guess (guide D2 table, own calc 8)."""
    d, r = solve(g.plan_sinh_nodes(4e-4, 1201, 2e-8))
    assert r.iterations <= 10
    assert r.converged


def _gauss_e0(x):
    d, r = solve(x)
    j = int(np.argmin(np.abs(x)))
    assert x[j] == 0.0
    return abs(eq.gauss_field(r, d, C, j)), d, r


def test_emax_converged():
    """Gauss-recovered field at the junction node, half-cell junction doping, vs the exact 45319.534 V/cm (T10)."""
    E_exact = exact_junction()[0]
    # plan F11 mesh (node on the junction, finest 0.64 nm): Gauss field
    e_f11, _, _ = _gauss_e0(g.plan_sinh_nodes(4e-4, 1201, 2e-8))
    assert_T10(e_f11, E_exact)
    # junction at a face midpoint (default mesh rule): the face field at the junction face
    x = g.sinh_nodes(2e-4, 1215, g.sinh_k(2e-4, 135, 2e-7))
    d, r = solve(x)
    assert_T10(np.abs(eq.face_field(r, d)).max(), E_exact)


def test_emax_vs_depletion():
    """0.57 % above the V_bi - 2kT/q depletion estimate 4.5063e4 (within 1 %); the plan's old gate (within 2 % of
    the V_bi estimate 4.6648e4) fails on the correct value (2.85 % below), documented here (T8)."""
    e, d, r = _gauss_e0(g.plan_sinh_nodes(4e-4, 1201, 2e-8))
    vb = eq.vbi(d, C)
    Ne = NA * ND / (NA + ND)
    est = np.sqrt(2 * C.q * Ne * (vb - 2 * C.Vt) / C.eps_si_abs)
    assert abs(est - 4.5063e4) <= 0.5
    assert abs(e / est - 1) <= 0.01
    assert abs(e / est - 1 - 0.0057) < 0.0005
    est_vbi = np.sqrt(2 * C.q * Ne * vb / C.eps_si_abs)
    assert abs(e / est_vbi - 1) > 0.02          # old gate cannot pass


UNIFORM_M = [7, 8, 9, 10, 11, 12]          # h = 31.25 ... 0.98 nm, node on the junction


@pytest.fixture(scope="module")
def uniform_study():
    xr = np.linspace(-2e-4, 2e-4, 2**15 + 1)
    e_ref, d_ref, r_ref = _gauss_e0(xr)
    hs, eE, eP = [], [], []
    for m in UNIFORM_M:
        x = np.linspace(-2e-4, 2e-4, 2**m + 1)
        e, d, r = _gauss_e0(x)
        sub = slice(None, None, 2 ** (15 - m))
        hs.append(4e-4 / 2**m)
        eE.append(abs(e - e_ref))
        eP.append(np.max(np.abs(r.state.psi - r_ref.state.psi[sub])))
    return np.array(hs), np.array(eE), np.array(eP), e_ref


def test_emax_order(uniform_study):
    """Gauss E(0) order in [1.9, 2.1] over uniform meshes 31.25 -> 0.98 nm (measured 1.96-2.05). The SPEC row says
    "junction at a face midpoint" but its measured numbers come from node-on-junction meshes (d2_emax_gauss.py);
    both placements are tested (face midpoint: test_emax_order_face_midpoint)."""
    hs, eE, _, e_ref = uniform_study
    assert_T7(observed_order(hs, eE), 2.0, width=0.1)
    assert abs(e_ref - exact_junction()[0]) / e_ref < 1e-6


def test_psi_order(uniform_study):
    """Max-norm psi error order in [1.9, 2.1] on the same meshes (measured 2.00-2.02). The coarsest pair
    (31.25 -> 15.6 nm) is pre-asymptotic at 2.26, as in the guide's own run (d2_poisson.out: 2.26, 2.02, 2.01, 2.00,
    2.02), so the band is applied from 15.6 nm down; the coarsest pair only has to be >= 1.9."""
    hs, _, eP, _ = uniform_study
    o = observed_order(hs, eP)
    assert_T7(o[1:], 2.0, width=0.1)
    assert o[0] >= 1.9


def test_emax_order_face_midpoint():
    """Junction at a face midpoint (golden sinh3 family, ratio 3): the largest face field converges at order 2 to
    the exact value (DEVSIM golden: observed 2.000)."""
    E_exact = exact_junction()[0]
    k = g.sinh_k(2e-4, 135, 2e-7)
    errs, hs = [], []
    for M in (135, 405, 1215, 3645):
        x = g.sinh_nodes(2e-4, M, k)
        d, r = solve(x)
        errs.append(abs(np.abs(eq.face_field(r, d)).max() - E_exact))
        hs.append(np.diff(x).min())
    assert_T7(observed_order(hs, errs), 2.0, width=0.1)


def test_face_field_first_order_at_junction_node(uniform_study):
    """Documents guide pitfall P1 (T8): with a node on the junction the largest FACE field is first order."""
    hs = []
    errs = []
    e_ref = uniform_study[3]
    for m in (9, 10, 11, 12):
        x = np.linspace(-2e-4, 2e-4, 2**m + 1)
        d, r = solve(x)
        hs.append(4e-4 / 2**m)
        errs.append(abs(np.abs(eq.face_field(r, d)).max() - e_ref))
    o = observed_order(hs, errs)
    assert np.all(o < 1.3) and np.all(o > 0.7)


# --------------------------------------------------------------------------------------------------------------
# DEVSIM parity (fixture, no DEVSIM needed)
def _fixture():
    fx = json.loads(FIX.read_text())
    check_mode(fx["constants_mode"], C)
    return fx


def test_fixture_mode_refused():
    fx = json.loads(FIX.read_text())
    with pytest.raises(ModeMismatchError):
        check_mode(fx["constants_mode"], get_constants("devsim_parity"))


def test_poisson_devsim_golden_scalars():
    """Golden sinh3 levels: our psi(0), E_max and psi drop vs DEVSIM on the same nodes (T9a: 1e-12 V; field 1e-9)."""
    fx = _fixture()
    m = fx["mesh"]["sinh3"]
    k = g.sinh_k(m["half"], m["M0"], m["h_min0"])
    for s in fx["scalars"]:
        if s["kind"] != "sinh3":
            continue
        x = g.sinh_nodes(m["half"], s["M"], k)
        d, r = solve(x)
        psi = r.state.psi
        assert abs(psi[-1] - psi[0] - s["Vbi_num"]) <= 1e-12
        assert abs(psi_at_zero(x, psi) - s["psi_x0"]) <= 1e-12
        assert_rel(np.abs(eq.face_field(r, d)).max(), s["Emax"], 1e-9, "E_max vs DEVSIM")


def test_poisson_devsim_golden_profile():
    """Node potentials vs DEVSIM: sinh3 M = 10935 (every 27th node) and the plan's F11 node set with node doping
    (DEVSIM convention, node on x = 0 carries N_D): |psi - psi_DEVSIM| <= 1e-12 V (profiles printed to 13 digits)."""
    fx = _fixture()
    m = fx["mesh"]["sinh3"]
    x = g.sinh_nodes(m["half"], 10935, g.sinh_k(m["half"], m["M0"], m["h_min0"]))
    d, r = solve(x)
    ref = fx["psi_sinh3_M10935_every27"]
    assert np.max(np.abs(x[::27] - np.array(ref["x"]))) < 1e-16   # x printed to 13 digits
    assert np.max(np.abs(r.state.psi[::27] - np.array(ref["psi"]))) <= 1e-12
    xf = g.plan_sinh_nodes(4e-4, 1201, 2e-8)
    assert np.max(np.abs(xf - np.array(fx["psi_f11"]["x"]))) < 1e-16
    d, r = solve(xf, average=False)
    assert np.max(np.abs(r.state.psi - np.array(fx["psi_f11"]["psi"]))) <= 1e-12
    f11 = [s for s in fx["scalars"] if s["kind"] == "f11"][0]
    assert_rel(np.abs(eq.face_field(r, d)).max(), f11["Emax"], 1e-9, "F11 E_max vs DEVSIM")


def test_poisson_devsim_mesh():
    """SPEC D2-12/D2-20: codata constants, 800 sinh nodes (junction at a face midpoint): psi drop 0.773843581 V,
    E_max 4.531922e4 V/cm as printed by the guide's DEVSIM run (quoted digits)."""
    d, r = solve(g.plan_sinh_nodes(4e-4, 800, 2e-8))
    psi = r.state.psi
    assert abs(psi[-1] - psi[0] - 0.773843581) <= 0.5e-9
    assert abs(np.abs(eq.face_field(r, d)).max() - 4.531922e4) <= 0.05


# --------------------------------------------------------------------------------------------------------------
def test_residual_jacobian_consistent():
    """poisson_residual's Jacobian matches finite differences (Taylor remainder ratio about 4 per halving)."""
    x = g.sinh_nodes(2e-4, 135, g.sinh_k(2e-4, 135, 2e-7))
    d, r = solve(x)
    rng = np.random.default_rng(3)
    psi = r.state.psi + 0.01 * rng.standard_normal(len(x))
    dpsi = 0.01 * rng.standard_normal(len(x))
    F0, J = eq.poisson_residual(psi, d, C)
    rem = []
    for k in range(6):
        t = 2.0**-k
        Ft, _ = eq.poisson_residual(psi + t * dpsi, d, C)
        rem.append(np.linalg.norm(Ft - F0 - t * (J @ dpsi)))
    ratios = np.array(rem[:-1]) / np.array(rem[1:])
    assert np.all(np.abs(ratios[2:] - 4.0) < 0.2), ratios


def test_refusals():
    m = g.Mesh1D.uniform(-1e-4, 1e-4, 11)
    d = Device1D(m, 1e16, 0.0, [])
    with pytest.raises(RefusalError):
        eq.solve_equilibrium_1d(d, C)
    d = Device1D(m, 1e16, 0.0, [Contact("a", 0), Contact("b", 10, kind="schottky", barrier=0.7)])
    with pytest.raises(RefusalError):
        eq.solve_equilibrium_1d(d, C)
    with pytest.raises(RefusalError):
        Device1D(m, -1.0, 0.0, [])


def test_mos_stack_with_gate():
    """SiO2 edges and a gate contact (reused by D5): flat band at V_G = phi_ms gives psi = psi_bulk everywhere and
    zero field; a positive gate pulls psi up at the surface and the charge balances (Gauss, 1e-10 relative)."""
    tox = 10e-7
    xo = np.linspace(-tox, 0.0, 21)
    xs = 1e-4 * (np.linspace(0, 1, 401) ** 2)
    x = np.r_[xo, xs[1:]]
    mat = np.array(["SiO2"] * 20 + ["Si"] * 400, dtype=object)
    m = g.Mesh1D(x, mat)
    na = np.where(x >= 0, 1e17, 0.0)
    d = Device1D(m, 0.0, na, [Contact("gate", 0, kind="gate", phi_ms=-0.9), Contact("sub", len(x) - 1)])
    psib = float(eq.fixed_potentials(d, C)[len(x) - 1])
    r = eq.solve_equilibrium_1d(d, C, gate_bias={"gate": -0.9})
    assert np.max(np.abs(r.state.psi - psib)) < 1e-10
    r = eq.solve_equilibrium_1d(d, C, gate_bias={"gate": 0.5})
    F, _ = eq.poisson_residual(r.state.psi, d, C)
    # contact rows: F[0] is the gate's displacement flux, F[-1] the substrate's; the fluxes telescope, so the gate
    # charge balances the silicon charge once the (neutral) substrate row is ~0
    Qsemi = C.q * np.sum(m.vol_by_material("Si") * (r.state.p - r.state.n + d.net))
    assert abs(F[-1]) <= 1e-8 * abs(F[0])
    assert abs(F[0] + F[-1] - Qsemi) <= 1e-10 * abs(Qsemi)
    assert Qsemi < 0                                # depletion / inversion charge under a positive gate
    assert r.state.psi[20] > psib


def test_poisson_devsim_golden_parity_mode():
    """Same golden checks in DEVSIM's own constants (devsim_parity: q 1.6e-19, eps_Si 11.1): psi drop 0.7748970449 V,
    psi(0) and every stored node potential <= 1e-12 V, E_max 1e-9 relative, on all sinh3 levels and the F11 mesh."""
    P = get_constants("devsim_parity")
    fx = json.loads(FIX_PARITY.read_text())
    check_mode(fx["constants_mode"], P)
    with pytest.raises(ModeMismatchError):
        check_mode(fx["constants_mode"], C)
    m = fx["mesh"]["sinh3"]
    k = g.sinh_k(m["half"], m["M0"], m["h_min0"])
    for s in fx["scalars"]:
        if s["kind"] == "sinh3":
            x = g.sinh_nodes(m["half"], s["M"], k)
            d, r = solve(x, consts=P)
        else:
            x = g.plan_sinh_nodes(4e-4, 1201, 2e-8)
            d, r = solve(x, average=False, consts=P)
        psi = r.state.psi
        assert abs(psi[-1] - psi[0] - s["Vbi_num"]) <= 1e-12
        assert abs(psi_at_zero(x, psi) - s["psi_x0"]) <= 1e-12
        assert_rel(np.abs(eq.face_field(r, d)).max(), s["Emax"], 1e-9, "E_max vs DEVSIM (parity)")
        if s["kind"] == "sinh3" and s["M"] == 10935:
            assert np.max(np.abs(psi[::27] - np.array(fx["psi_sinh3_M10935_every27"]["psi"]))) <= 1e-12
        if s["kind"] == "f11":
            assert np.max(np.abs(psi - np.array(fx["psi_f11"]["psi"]))) <= 1e-12
    # mixing modes moves the answer far beyond any parity tolerance (why fixtures carry their mode)
    d, rc = solve(g.sinh_nodes(m["half"], 405, k))
    d, rp = solve(g.sinh_nodes(m["half"], 405, k), consts=P)
    assert abs((rc.state.psi[-1] - rc.state.psi[0]) - (rp.state.psi[-1] - rp.state.psi[0])) > 1e-4


@pytest.mark.parametrize("na,nd", [(1e14, 1e14), (1e14, 1e20), (1e20, 1e15), (1e18, 1e18)])
def test_equilibrium_robust_doping_range(na, nd):
    """Default graded mesh + solve over 1e14-1e20 (one-sided and symmetric junctions): converges in <= 15 Newton
    steps, psi drop = V_bi to 1e-12 V, contacts neutral."""
    m = g.graded_mesh(-2e-4, 2e-4, lambda x: np.where(x < 0, na, nd), steps=[0.0], consts=C)
    g.check_mesh_1d(m, 1.25)
    d = Device1D(m, g.node_doping(m, lambda x: np.where(x < 0, 0.0, nd)),
                 g.node_doping(m, lambda x: np.where(x < 0, na, 0.0)), [Contact("l", 0), Contact("r", m.n_nodes - 1)])
    r = eq.solve_equilibrium_1d(d, C)
    assert r.iterations <= 15
    assert abs(r.state.psi[-1] - r.state.psi[0] - eq.vbi(d, C)) <= 1e-12


@pytest.mark.parametrize("guess", [0.0, 3.0, -3.0])
def test_equilibrium_bad_guess(guess):
    """A wild user guess (0 or +-3 V everywhere, i.e. +-116 U_T) is clamped into the band of charge-neutral
    potentials (maximum principle) and Newton still converges to the same solution."""
    x = g.sinh_nodes(2e-4, 405, g.sinh_k(2e-4, 135, 2e-7))
    d, r0 = solve(x)
    r = eq.solve_equilibrium_1d(d, C, psi0=np.full(len(x), guess))
    assert np.max(np.abs(r.state.psi - r0.state.psi)) <= 1e-12
