"""D4 parity beyond DEVSIM's own grid (specs/D4_devsim_parity.md; verify list C2; golden finding 2).

DEVSIM's B1 grid is not mesh-converged (its current is 3.8e-5 to 7.0e-5 from the converged value), so parity at
1e-9 holds only on the same nodes. These rows extend D4 with the golden run's nested refinements and its
extrapolated value (tests/data/golden/g3_b1_const.csv, g3_b1_auger.csv; research/1219/golden/g3_dd1d.py):

  test_b1_refined_meshes_parity   package on DEVSIM's nodes split m = 2, 4, 8, 16 times vs I_top_mesh<m>, T9a (1e-9)
  test_b1_observed_order          order 2 at 0.1-0.2 V (T7); finest-triple order = golden's column at every bias;
                                  Richardson value vs golden extrapolated (T10)
  test_b1_own_mesh_vs_extrapolated  package on its own junction mesh vs I_extrapolated, T10 (1e-4); the same run
                                  fails T9a against DEVSIM's own-grid numbers (documents why C2 needs two classes)
  test_b1_auger_parity            Dziewior-Schmid Auger on DEVSIM's nodes vs g3_b1_auger I_top_mesh1, T9a
"""
import itertools

import numpy as np
import pytest
from golden import compare, load_golden
from tolerance import assert_T7, assert_T10

from drift_diffusion_tcad.constants import get_constants
from drift_diffusion_tcad.devsim_mesh import devsim_diode_mesh, devsim_step_doping
from drift_diffusion_tcad.mesh.grid1d import Mesh1D
from drift_diffusion_tcad.structure import Contact, Device1D

MODE = "devsim_parity"
VOLTS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
TAU = 1e-8
B1 = load_golden("g3_b1_const")


def subdivide(xs, m):
    """golden_common.subdivide: split every interval into m equal parts, keep every original node."""
    out = []
    for a, b in itertools.pairwise(xs):
        for j in range(m):
            out.append(a + (b - a) * j / m)
    out.append(xs[-1])
    return np.array(out)


def _device(x):
    Nd, Na = devsim_step_doping(x)
    return Device1D(Mesh1D(x), Nd, Na, contacts=[Contact("top", 0), Contact("bot", len(x) - 1)])


def _models(**kw):
    from drift_diffusion_tcad.physics.models import ModelSet
    return ModelSet(mobility="constant", recombination=("srh",), tau_n=TAU, tau_p=TAU, **kw)


def _currents(device, models=None):
    from drift_diffusion_tcad import dd
    c = get_constants(MODE)
    out, guess = [], None
    for V in VOLTS:
        r = dd.solve_bias_1d(device, {"top": V, "bot": 0.0}, c, models=models or _models(), guess=guess)
        guess = r
        out.append(r.current["top"])
    return np.array(out)


_CACHE = {}


def _mesh_run(m):
    if m not in _CACHE:
        _CACHE[m] = _currents(_device(subdivide(devsim_diode_mesh().x.tolist(), m)))
    return _CACHE[m]


@pytest.mark.medium
@pytest.mark.parametrize("m", [1, 2, 4, 8, 16])
def test_b1_refined_meshes_parity(m):
    J = _mesh_run(m)
    assert abs(J[0]) <= 1e-20
    compare(B1, f"I_top_mesh{m}", J[1:], unit="A/cm^2", mode=MODE, tol="T9a_current", key="V", at=VOLTS[1:]).check()


@pytest.mark.medium
def test_b1_observed_order():
    ms = [1, 2, 4, 8, 16]
    J = np.array([_mesh_run(m)[1:] for m in ms])  # rows: mesh, cols: bias 0.1 ... 0.5 V
    d = np.abs(np.diff(J, axis=0))
    orders = np.log2(d[:-1] / d[1:])  # pairwise observed orders, coarse to fine
    # asymptotic at 0.1 and 0.2 V: order 2 on every pair (T7)
    assert_T7(orders[:, :2], 2.0, width=0.3)
    # at every bias our finest-triple order equals the golden run's own observed_order column (same nodes, same
    # discretisation): at 0.3-0.5 V both are pre-asymptotic (4.68, undefined, -0.89), so no order gate is possible
    # there with m <= 16, only parity of the behaviour
    gold = B1.column("observed_order")[1:]
    ok = np.isfinite(gold)
    assert np.max(np.abs(orders[-1, ok] - gold[ok])) < 1e-6
    # our own Richardson value (order 2, m = 8, 16) agrees with the golden extrapolated column within T10
    # (measured 1e-8 at 0.1-0.3 V, 1.7e-6 at 0.5 V where the golden run used its observed order, not 2)
    ext = B1.column("I_extrapolated")[1:]
    rich = J[-1] + (J[-1] - J[-2]) / 3.0
    assert_T10(rich, ext)


@pytest.mark.medium
def test_b1_own_mesh_vs_extrapolated():
    from drift_diffusion_tcad.mesh.grid1d import junction_mesh, node_doping

    mesh = junction_mesh(0.0, 1e-5, 0.5e-5, h_min=2e-10, ratio=1.05, h_max=2e-8)
    Nd = node_doping(mesh, lambda x: np.where(x > 0.5e-5, 1e18, 0.0))
    Na = node_doping(mesh, lambda x: np.where(x < 0.5e-5, 1e18, 0.0))
    dev = Device1D(mesh, Nd, Na, contacts=[Contact("top", 0), Contact("bot", mesh.n_nodes - 1)])
    J = _currents(dev)[1:]
    compare(B1, "I_extrapolated", J, unit="A/cm^2", mode=MODE, tol="T10", key="V", at=VOLTS[1:]).check()
    # ...and the same run is far outside T9a against DEVSIM's own-grid column: parity needs the same nodes
    r = compare(B1, "I_top_mesh1", J, unit="A/cm^2", mode=MODE, tol="T9a_current", key="V", at=VOLTS[1:])
    assert not r.ok.any()


def test_b1_auger_parity():
    from drift_diffusion_tcad.physics.recombination import AUGER_DZIEWIOR

    assert (AUGER_DZIEWIOR["Cn"], AUGER_DZIEWIOR["Cp"]) == (2.8e-31, 9.9e-32)  # golden g3_dd1d.py auger 1
    try:
        models = _models(auger=True)
    except TypeError:
        pytest.fail("ModelSet must accept auger=True (INTERFACE sec. 3)")
    J = _currents(_device(devsim_diode_mesh().x), models)
    t = load_golden("g3_b1_auger")
    compare(t, "I_top_mesh1", J[1:], unit="A/cm^2", mode=MODE, tol="T9a_current", key="V", at=VOLTS[1:]).check()
    # Auger moves J(0.5 V) by +9.3e-8 relative at this low injection (MANIFEST D7 row): resolved, not noise
    J0 = B1.row(V=0.5)["I_top_mesh1"]
    assert 5e-8 < J[-1] / J0 - 1 < 2e-7
