"""SPEC D3c `test_symmetry_edge` (contacts-report sec. 3.5; class T6): a device mirrored about its symmetry plane gives
the same potential and carriers at every node as the half device whose symmetry plane is an insulating edge (zero
normal flux needs no code in the box method: the missing face contributes nothing). Checked in the three solvers:
1D equilibrium Poisson (D2), 2D equilibrium Poisson (D6) and 2D drift-diffusion at forward bias (D6), where the full
device's terminal currents are also exactly twice the half device's. Measured: psi 1.1e-16 V, n 7.8e-16
relative, currents equal to the last digit (2D DD at 0.5 V).
"""
import numpy as np
import pytest
from scipy.special import erfc

from drift_diffusion_tcad.constants import get_constants
from drift_diffusion_tcad.dd import constant_models
from drift_diffusion_tcad.dd.solve2d import solve_bias_2d
from drift_diffusion_tcad.mesh import grid1d as g
from drift_diffusion_tcad.mesh.grid2d import Mesh2D
from drift_diffusion_tcad.poisson import equilibrium1d as eq
from drift_diffusion_tcad.poisson.equilibrium2d import solve_equilibrium_2d
from drift_diffusion_tcad.structure import Contact, Device1D
from drift_diffusion_tcad.structure2d import Contact2D, Device2D

C = get_constants("codata2022")
UM = 1e-4


def test_symmetry_edge_1d_poisson():
    """p 1e16 | n 1e17 (|x| < 0.3 um, floating) | p 1e16 with ohmic contacts at both ends vs the half device on
    [0, 2] um with an insulating edge at x = 0: |dpsi| <= 1e-12 V at every shared node."""
    half = g.graded_mesh(0.0, 2 * UM, lambda x: np.where(x < 0.3 * UM, 1e17, 1e16), steps=[0.3 * UM], consts=C)
    xh = half.x
    xf = np.r_[-xh[::-1], xh[1:]]

    def dev(x, contacts):
        m = g.Mesh1D(x)
        nd = g.node_doping(m, lambda s: np.where(np.abs(s) < 0.3 * UM, 1e17, 0.0))
        na = g.node_doping(m, lambda s: np.where(np.abs(s) < 0.3 * UM, 0.0, 1e16))
        return Device1D(m, nd, na, contacts(m))

    full = dev(xf, lambda m: [Contact("l", 0), Contact("r", m.n_nodes - 1)])
    hdev = dev(xh, lambda m: [Contact("r", m.n_nodes - 1)])
    rf = eq.solve_equilibrium_1d(full, C)
    rh = eq.solve_equilibrium_1d(hdev, C)
    k = len(xh) - 1
    assert np.max(np.abs(rf.state.psi[k:] - rh.state.psi)) <= 1e-12
    assert np.max(np.abs(rf.state.psi[k::-1] - rh.state.psi)) <= 1e-12      # and the left half mirrors it


def _devices_2d():
    xs = np.r_[np.linspace(0, 0.4, 21)[:-1], np.linspace(0.4, 1.0, 16)] * UM
    ys = np.r_[np.linspace(0, 0.2, 21)[:-1], np.linspace(0.2, 1.0, 21)] * UM

    def build(x):
        m = Mesh2D(x, ys)
        X, Y = np.meshgrid(x, ys, indexing="ij")
        s = np.sqrt(2) * 0.03 * UM
        nd = 1e19 * np.exp(-(Y / (0.08 * UM)) ** 2) * 0.5 * (erfc((np.abs(X) - 0.3 * UM) / s))
        na = np.full_like(nd, 1e16)
        cts = [Contact2D("top", m.nodes_where(y=0.0, xlo=-0.1 * UM - 1e-12, xhi=0.1 * UM + 1e-12)),
               Contact2D("sub", m.nodes_where(y=ys[-1]))]
        return Device2D(m, nd, na, cts)

    full = build(np.r_[-xs[::-1], xs[1:]])
    half = build(xs)
    return full, half, len(xs) - 1


def _halves(full_arr, half_arr, k):
    """Right half of a full-device node array [x, y] and its mirror, against the half device."""
    return full_arr[k:, :] - half_arr, full_arr[k::-1, :] - half_arr


def test_symmetry_edge_2d_poisson():
    full, half, k = _devices_2d()
    rf = solve_equilibrium_2d(full, C)
    rh = solve_equilibrium_2d(half, C)
    for d in _halves(rf.psi, rh.psi, k):
        assert np.max(np.abs(d)) <= 1e-12


@pytest.mark.medium
def test_symmetry_edge_2d_drift_diffusion():
    """Forward bias 0.5 V on the substrate: psi to 1e-12 V, n and p to 1e-10 relative, currents full = 2 x half."""
    full, half, k = _devices_2d()
    models = constant_models(1e-8)
    rf = solve_bias_2d(full, {"sub": 0.5}, C, models=models)
    rh = solve_bias_2d(half, {"sub": 0.5}, C, models=models)
    for d in _halves(rf.psi, rh.psi, k):
        assert np.max(np.abs(d)) <= 1e-12
    for name in ("n", "p"):
        a, b = getattr(rf, name), getattr(rh, name)
        assert np.max(np.abs(a[k:, :] / b - 1)) <= 1e-10
        assert np.max(np.abs(a[k::-1, :] / b - 1)) <= 1e-10
    for ct in ("top", "sub"):
        assert abs(rf.current[ct] / (2 * rh.current[ct]) - 1) <= 1e-10
