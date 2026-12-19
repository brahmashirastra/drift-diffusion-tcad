"""DEVSIM node sets reproduced bit for bit (D4 support; specs/D4_devsim_parity.md; research/1219/guides/D4.md P4, P5).

drift_diffusion_tcad.devsim_mesh re-implements DEVSIM 2.13.0 MeshUtil.cc getPoints/equidistance/variable and
Mesh1d.cc SetLocationsAndTags. Rows (class): diode node list equals DEVSIM's stored list (T1, bitwise); cap1d node
list (T1); ssac mesh node count 257 (T1, D4-10); the mesher's rules on hand-checkable cases (T6 / T1); refusals (T8);
random line sets against DEVSIM itself (devsim marker).
"""
import sys
from pathlib import Path

import numpy as np
import pytest
from golden import load_fixture

from drift_diffusion_tcad.devsim_mesh import (
    TOLERANCE,
    devsim_cap_mesh,
    devsim_diode_device,
    devsim_diode_mesh,
    devsim_step_doping,
    equidistance,
    get_points,
    mesh_points,
    variable,
)
from drift_diffusion_tcad.errors import RefusalError

ROOT = Path(__file__).resolve().parent.parent


def test_diode_mesh_bitwise():
    ref = np.array(load_fixture("b1_diode_f128")["mesh"]["x_cm"])
    x = devsim_diode_mesh().x
    assert x.size == 465 and np.array_equal(x, ref)


def test_cap_mesh_bitwise():
    m = devsim_cap_mesh()
    assert np.array_equal(m.x, np.array(load_fixture("b3_cap1d")["mesh"]["x_cm"]))
    assert m.n_nodes == 11 and set(m.material) == {"SiO2"}
    assert m.x[3] == 0.30000000000000004  # DEVSIM accumulates x += 0.1, it does not use linspace


def test_ssac_mesh_count():
    assert devsim_diode_mesh("ssac").n_nodes == 257  # D4-10 (junction spacing 10 nm)


def test_geometric_ratio_and_snap():
    # r = (L - sl)/(L - sh): 0.1 -> 1 over 10 gives r = 1.1 exactly as DEVSIM computes it
    pts = np.array(variable(0.0, 10.0, 0.1, 1.0))
    h = np.diff(pts)
    assert h[0] == 0.1 and abs(h[1] / h[0] - 1.1) < 1e-14
    assert pts[-1] == 10.0 and h[-1] < h[-2]  # leftover cell at the right end
    # a point within 1e-10 of the line snaps to it (uniform spacing, leftover 1e-11 is merged)
    ps = 1.0 / (10 + 1e-10)
    assert len(equidistance(0.0, 1.0, ps)) == 11
    ps = 1.0 / (10 + 1e-9)  # leftover 1e-10 > tolerance: kept as a tiny last cell
    assert len(equidistance(0.0, 1.0, ps)) == 12
    assert TOLERANCE == 1e-10


def test_variable_inserts_min_spacing_point():
    # MeshUtil.cc l.55-60: when the series ends within 1e-10 of the line, one point at x_h - s_h is inserted
    lines = [(0.0, 8.973685474192103e-08), (2.0244483025351352e-06, 2.1645563817823814e-08),
             (2.304881623299193e-06, 2.1490260103965856e-08)]
    x = mesh_points(lines)
    assert x.size == 58 and abs((x[-1] - x[-2]) - 2.1490260103965856e-08) < 1e-20
    assert x[-2] - x[-3] < 1e-10  # the tiny cell sits before the last full one (DEVSIM's own output)


def test_lines_sorted_and_ns():
    a = mesh_points([(1e-5, 1e-7), (0.0, 1e-7), (0.5e-5, 1e-9)])
    assert np.array_equal(a, devsim_diode_mesh().x)
    # ns (negative spacing) of a line is used on the interval to its left
    b = mesh_points([(0.0, 1e-7), (1e-5, 1e-6, 1e-8)])
    assert np.array_equal(b, mesh_points([(0.0, 1e-7), (1e-5, 1e-8)]))
    assert not np.array_equal(b, mesh_points([(0.0, 1e-7), (1e-5, 1e-6)]))


def test_bad_input_single_cell():
    # s_l + s_h longer than the interval: one cell (MeshUtil.cc l.87-91)
    assert get_points(0.0, 1.0, 0.7, 0.6) == [0.0, 1.0]


def test_refusals():
    with pytest.raises(RefusalError):
        mesh_points([(0.0, 0.1)])
    with pytest.raises(RefusalError):
        mesh_points([(0.0, 0.1), (1.0, -0.1)])
    with pytest.raises(RefusalError):
        get_points(1.0, 1.0, 0.1, 0.1)
    with pytest.raises(RefusalError):
        devsim_diode_mesh("1um")
    with pytest.raises(RefusalError):
        devsim_step_doping([0.0], NA=-1.0)


def test_step_doping_junction_node():
    Nd, Na = devsim_step_doping(np.array([0.0, 0.5e-5, 1e-5]))
    assert list(Nd) == [0.0, 1e18, 1e18] and list(Na) == [1e18, 1e18, 0.0]
    dev = devsim_diode_device()
    assert [c.name for c in dev.contacts] == ["top", "bot"] and dev.contacts[1].node == 464


@pytest.mark.devsim
@pytest.mark.medium
def test_mesher_matches_devsim_random():
    sys.path.insert(0, str(ROOT / "scripts"))
    import check_devsim_mesh

    assert check_devsim_mesh.main(80, 3) == 0
