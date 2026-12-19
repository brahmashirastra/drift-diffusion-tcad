"""D3 stopping gates and current definition (spec D3; tests/SPEC.md D3 rows; research/1219/guides/D3.md P2-P4).

Rows: test_stopping_residual (D3-31/32: continuity residual / J0 <= 1e-12), test_zero_bias_current (D3-12:
minority-flux |J(0 V)| <= 1e-18 A/cm^2), test_current_conservation (D3-13, see note), test_newton_tolerance_reachable
(D3-37, T8), test_gummel_then_newton (D3 guide sec. 8, counts +-2), test_newton_damping_counts (d13_numerics.out).
Note on test_current_conservation: SPEC asks face currents equal to 1e-10 relative at 0.5 V. Each face current is a
difference of terms of size J0 = 1.6e6 A/cm^2, so they scatter by about 9e-9 A/cm^2 (2.7e-7 of J at 0.5 V; D3-31
measures 2.6e-7 to 3.9e-7). The row is tested in the passable form the guide gives: face spread / J0 <= 100 eps, and
the minority-flux current equal to the face currents to 1e-6 relative where they are above the floor.
"""
import numpy as np
import pytest
from d3_helpers import CODATA, models

from drift_diffusion_tcad.dd import DDOptions, plan_diode, solve_bias_1d, sweep
from drift_diffusion_tcad.dd.newton import NewtonInfo
from drift_diffusion_tcad.dd.solve import _solve_at, build_system, equilibrium_state

EPS = np.finfo(float).eps


@pytest.fixture(scope="module")
def d3_runs():
    dev = plan_diode(801, junction="node")
    out = {}
    for lab, tau in (("off", None), ("1e-8", 1e-8)):
        rs = sweep(dev, "anode", [0.0, 0.1, 0.3, 0.5], CODATA, models=models(tau), step=0.05,
                   options=DDOptions(tol_update=1e-12))
        out[lab] = rs
    return dev, out


def test_stopping_residual(d3_runs):
    _dev, runs = d3_runs
    for rs in runs.values():
        for r in rs:
            assert r.provenance["stop_continuity_over_J0"] <= 1e-12
            assert r.provenance["stop_poisson_rel"] <= 1e-12


def test_zero_bias_current(d3_runs):
    _, runs = d3_runs
    for rs in runs.values():
        assert abs(rs[0].current["anode"]) <= 1e-18


def test_current_conservation(d3_runs):
    _dev, runs = d3_runs
    r = runs["1e-8"][3]   # 0.5 V
    Jt = r.Jn + r.Jp
    J0 = r.provenance["J0"]
    assert np.ptp(Jt) / J0 <= 100 * EPS
    assert np.max(np.abs(Jt / r.current["anode"] - 1)) <= 1e-6
    # same identity with SRH off: electron and hole face currents each conserved node by node
    r0 = runs["off"][3]
    assert np.ptp(r0.Jn) / r0.provenance["J0"] <= 100 * EPS
    assert np.ptp(r0.Jp) / r0.provenance["J0"] <= 100 * EPS


def test_newton_tolerance_reachable():
    """1 um, 1e18/1e18 diode (B1-type), tau 1e-8: scaled update reaches 1e-10 (per-node density column scaling)."""
    dev = plan_diode(400, NA=1e18, ND=1e18, length=1e-4, k=np.arcsinh(0.5e-4 / (1e-8 * 200)))
    rs = sweep(dev, "anode", [0.0, 0.1, 0.2, 0.3, 0.4, 0.5], CODATA,
               models=models(1e-8), step=0.05)
    for r in rs:
        assert r.converged
        assert r.provenance["stop_continuity_over_J0"] <= 1e-12


@pytest.fixture(scope="module")
def eq401():
    dev = plan_diode(401, junction="node", k=np.arcsinh(2e-4 / (2e-8 * 200)))
    s, _ = build_system(dev, CODATA, models(1e-8))
    u, n, p = equilibrium_state(s)
    z = s.pack(u, n, p)
    z, _ = _solve_at(s, z, {}, DDOptions(), NewtonInfo())
    return s, z


@pytest.mark.parametrize("V, sweeps, newton", [(0.3, 3, 1), (0.6, 5, 1)])
def test_gummel_then_newton(eq401, V, sweeps, newton):
    s, z0 = eq401
    info = NewtonInfo()
    _solve_at(s, z0, {"anode": V}, DDOptions(gummel=True), info)
    assert abs(info.gummel_sweeps - sweeps) <= 2
    assert abs(info.iterations - newton) <= 2


@pytest.mark.parametrize("V, its", [(0.3, 6), (0.6, 7), (0.8, 9)])
def test_newton_damping_counts(eq401, V, its):
    """One bias jump from equilibrium, armijo + positivity cap: 6, 7, 9 Newton iterations (d13_numerics.out)."""
    s, z0 = eq401
    info = NewtonInfo()
    _solve_at(s, z0, {"anode": V}, DDOptions(), info)
    assert abs(info.iterations - its) <= 2


def test_solve_bias_matches_sweep():
    dev = plan_diode(800, junction="face")
    r = solve_bias_1d(dev, {"anode": 0.5}, CODATA, models=models(1e-8))
    assert abs(r.current["anode"] / 3.3303092569e-02 - 1) <= 1e-9
    rep_keys = {"constants_mode", "T", "ni", "eps_si", "mobility_model", "recombination", "dopant_n", "dopant_p",
                "package_version", "git_hash", "structure_schema"}
    assert rep_keys <= set(r.provenance)


def test_reverse_sweep_robust():
    """Reverse bias to -10 V converges at every step with few iterations (log-space density update when the
    positivity cap would cut the step below 0.5), and the current is SRH generation of the right size:
    0.5-1.0 x q n_i W / (2 tau), W the depletion width (generation is at most n_i/(2 tau) per volume)."""
    dev = plan_diode(800)
    V = [-0.5, -1.0, -2.0, -5.0, -10.0]
    rs = sweep(dev, "anode", V, CODATA, models=models(1e-5), step=0.1)
    J = np.array([r.current["anode"] for r in rs])
    assert np.all(J < 0) and np.all(np.diff(J) < 0)
    assert sum(r.iterations for r in rs) <= 300
    for r in rs:
        assert r.provenance["stop_continuity_over_J0"] <= 1e-12
    c = CODATA
    Vbi = c.Vt * np.log(1e16 * 1e17 / c.ni**2)
    W = np.sqrt(2 * c.eps_si_abs * (Vbi + 10.0) / c.q * (1 / 1e16 + 1 / 1e17))
    ratio = -J[-1] / (c.q * c.ni * W / (2 * 1e-5))
    assert 0.5 <= ratio <= 1.0, ratio


def test_high_injection_converges():
    """Forward 1.2 V on the plan diode (deep high injection) converges with the residual gate."""
    rs = sweep(plan_diode(800), "anode", [0.8, 1.0, 1.2], CODATA, models=models(1e-8), step=0.1)
    J = [r.current["anode"] for r in rs]
    assert np.all(np.diff(J) > 0)
    assert all(r.provenance["stop_continuity_over_J0"] <= 1e-12 for r in rs)
