"""D2: 1D mesh constructors, doping-driven line placement and the junction rule (spec D2; guide
research/1219/guides/D2.md P2, P4; mesh-report sec. 3 and 7: h = min(h_max, beta N/|N'|), cap 0.25 L_D(N_min),
growth <= r_max, forced lines on nodes, refusal checks). Classes: T6 (identities), T8 (refusals, direction).
"""
import math

import numpy as np
import pytest

from drift_diffusion_tcad.constants import get_constants
from drift_diffusion_tcad.errors import RefusalError
from drift_diffusion_tcad.mesh import grid1d as g

C = get_constants("codata2022")


def test_debye_length_cap():
    """L_D = sqrt(eps U_T/(q N)) = 41 nm at 1e16 (mesh-report sec. 3), so the cap is about 10 nm."""
    ld = g.debye_length(1e16, C.eps_si, C.Vt, C.q, C.eps0)
    assert abs(ld * 1e7 - 41.0) < 0.5
    m = g.graded_mesh(-2e-4, 2e-4, lambda x: np.where(x < 0, 1e16, 1e17), steps=[0.0], consts=C)
    assert m.h.max() <= 0.25 * ld * (1 + 1e-12)


def test_graded_mesh_junction_between_nodes():
    """Default rule (P4): an abrupt step sits at a face midpoint, never on a node; growth <= 1.25; volumes sum."""
    m = g.graded_mesh(-2e-4, 2e-4, lambda x: np.where(x < 0, 1e16, 1e17), steps=[0.0], consts=C)
    info = g.check_mesh_1d(m, 1.25)
    j = int(np.searchsorted(m.x, 0.0))
    assert abs(m.x[j] + m.x[j - 1]) <= 1e-15 * m.h.max()
    g.check_steps_off_nodes(m.x, [0.0])
    assert info["volume_sum_rel_err"] <= 1e-12
    # the cell at the step is set by 0.25 L_D of the heavier side (13 nm at 1e17 -> 3.3 nm)
    assert m.h[j - 1] <= 0.25 * g.debye_length(1e17, C.eps_si, C.Vt, C.q, C.eps0) * (1 + 1e-9)


def test_node_on_step_refused():
    x = np.linspace(-2e-4, 2e-4, 101)
    with pytest.raises(RefusalError):
        g.check_steps_off_nodes(x, [0.0])
    g.check_steps_off_nodes(x, [0.0], allow_node_on_step=True)


def test_rule_follows_profile():
    """Gaussian tail: spacing beta N/|N'| = beta sigma^2/|x - R_p| shrinks away from the peak, so cells in the tail
    are smaller than the cap and the peak region takes the cap."""
    rp, sg = 1e-5, 3e-6
    N = lambda x: 1e19 * np.exp(-(x - rp) ** 2 / (2 * sg**2)) + 1e16  # noqa: E731
    m = g.graded_mesh(0.0, 1e-4, N, forced=[0.0], consts=C)
    g.check_mesh_1d(m, 1.25, forced=[0.0, 1e-4])
    hx = lambda xx: m.h[int(np.searchsorted(m.x, xx)) - 1]  # noqa: E731
    assert hx(rp + 3.2 * sg) < hx(rp)


def test_forced_lines_on_nodes():
    m = g.graded_mesh(0.0, 1e-4, lambda x: np.full_like(x, 1e17), forced=[1.234e-5, 5e-5], consts=C)
    g.check_mesh_1d(m, 1.25, forced=[1.234e-5, 5e-5])


def test_sinh_mesh_matches_golden_family():
    """sinh_mesh with beta = sinh_k reproduces the golden DEVSIM node family (odd M: centre is a face midpoint)."""
    k = g.sinh_k(2e-4, 135, 2e-7)
    m = g.sinh_mesh(-2e-4, 2e-4, 136, beta=k)
    assert np.max(np.abs(m.x - g.sinh_nodes(2e-4, 135, k))) <= 1e-18
    assert abs(np.diff(m.x).min() - 2e-7) / 2e-7 < 1e-3
    g.check_steps_off_nodes(m.x, [0.0])


def test_plan_mesh_does_not_refine_junction():
    """P2: the plan's sinh family fixes the finest spacing near h0 for every n, so 401..1601 nodes keep 0.92-0.64 nm
    at the junction (not a refinement study)."""
    hmin = [np.diff(g.plan_sinh_nodes(4e-4, n, 2e-8)).min() * 1e7 for n in (401, 801, 1201, 1601)]
    assert 0.6 < min(hmin) and max(hmin) < 1.0


def test_junction_mesh():
    m = g.junction_mesh(-2e-4, 2e-4, 0.0, 2e-7, 1.1, 2e-6)
    g.check_mesh_1d(m, 1.1)
    j = int(np.searchsorted(m.x, 0.0))
    assert abs(m.h[j - 1] - 2e-7) < 1e-18 and abs(m.x[j] + m.x[j - 1]) < 1e-18
    assert m.h.max() <= 2e-6 * (1 + 1e-12)


def test_refine_nested():
    m = g.junction_mesh(-1e-4, 1e-4, 0.0, 2e-7, 1.2, 4e-6)
    r = g.refine(m, 3)
    assert r.n_nodes == 3 * (m.n_nodes - 1) + 1
    assert np.array_equal(r.x[::3], m.x)
    assert abs(r.vol.sum() - m.vol.sum()) <= 1e-15 * m.vol.sum()


def test_jitter_keeps_order_and_interfaces():
    x = np.linspace(-1e-5, 1e-4, 111)
    mat = np.array(["SiO2"] * 10 + ["Si"] * 100, dtype=object)
    m = g.Mesh1D(x, mat)
    jm = g.jitter(m, 0.2, seed=1000)
    assert np.all(np.diff(jm.x) > 0)
    assert jm.x[10] == x[10] and jm.x[0] == x[0] and jm.x[-1] == x[-1]
    with pytest.raises(RefusalError):
        g.jitter(m, 0.5)


def test_check_mesh_refuses():
    x = np.r_[np.linspace(0, 1e-5, 11), 3e-5]          # growth ratio 20
    with pytest.raises(RefusalError):
        g.check_mesh_1d(g.Mesh1D(x), 1.25)
    m = g.Mesh1D(np.linspace(0, 1e-5, 11))
    with pytest.raises(RefusalError):
        g.check_mesh_1d(m, 1.25, forced=[0.123e-5])


def test_node_doping_half_cell():
    """Half-cell average: a node on a step carries half of each side's doping weighted by its half volumes; every
    other node is the exact node value (lumped, same quadrature as the carriers)."""
    x = np.array([-3e-7, -1e-7, 0.0, 2e-7, 5e-7])
    m = g.Mesh1D(x)
    f = lambda xx: np.where(xx < 0, -1e16, 1e17)  # noqa: E731
    c = g.node_doping(m, f)
    assert c[2] == pytest.approx((0.5e-7 * -1e16 + 1e-7 * 1e17) / 1.5e-7, rel=1e-15)
    assert c[1] == -1e16 and c[3] == 1e17
    assert np.array_equal(g.node_doping(m, f, average=False), f(x))


def test_node_doping_smooth_is_lumped():
    m = g.Mesh1D(np.sort(np.random.default_rng(2).random(30)))
    f = lambda xx: 1e17 * np.exp(-xx)  # noqa: E731
    assert np.array_equal(g.node_doping(m, f), f(m.x))


def test_sinh_mesh_refusals():
    with pytest.raises(RefusalError):
        g.sinh_mesh(0.0, 1.0, 2)
    with pytest.raises(RefusalError):
        g.sinh_mesh(0.0, 1.0, 11, x0=2.0)
    assert math.isclose(g.sinh_mesh(0.0, 1.0, 11, x0=0.3, beta=2.0).x[0], 0.0)
