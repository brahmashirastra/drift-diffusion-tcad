"""Contact options on top of the coupled solver (dd/boundary.py): Schottky image-force lowering and circuit drives
(contacts-report.md sec. 3.2, 3.6). The SPEC rows test_schottky_iv / test_surface_recombination are d3-diode's
(tests/test_contacts_dd.py, main assembly).

Rows and classes:
- test_schottky_image_force: Genius form (both barriers, holes mirrored), bias-only depletion field as in the contacts
  run: -1.0 V -1.13635e-6, +0.2 V 1.69018e-3 A/cm^2 (TED with the lowered barrier, own calc of the contacts run;
  DEVSIM 0.02 % and 1.0 %), 1 %; zero bias < 1e-12; image force raises the current at every bias.
- test_current_drive_inverse: drive the current found at -0.5 V and recover -0.5 V to 1e-9 V (contacts sec. 3.6;
  DEVSIM could not run this); series resistor V_c + I R = V_source (1e-12 V) and V_c = -0.5175753 V (DEVSIM, 2e-6 V);
  floating contact V = 0 (1e-12 V).
- test_boundary_solver_matches_ohmic: the stateful driver equals dd.solve_bias_1d (T6).
"""
import itertools

import numpy as np
import pytest

from drift_diffusion_tcad.constants import get_constants
from drift_diffusion_tcad.dd.boundary import BoundarySolver, solve_circuit, solve_current_drive
from drift_diffusion_tcad.dd.solve import solve_bias_1d
from drift_diffusion_tcad.errors import RefusalError
from drift_diffusion_tcad.mesh.grid1d import Mesh1D
from drift_diffusion_tcad.physics.contacts import CircuitDrive
from drift_diffusion_tcad.physics.models import ModelSet
from drift_diffusion_tcad.structure import Contact, Device1D

P = get_constants("devsim_parity")
MS = ModelSet(mobility="constant", tau_n=1e-5, tau_p=1e-5)


def line_mesh(pts):
    """DEVSIM-style mesh lines [(x, spacing), ...]: geometric spacing from line to line (cm)."""
    x = [pts[0][0]]
    for (x0, h0), (x1, h1) in itertools.pairwise(pts):
        L = x1 - x0
        if h1 != h0:
            r = (L - h0) / (L - h1)
            n = round(np.log(h1 / h0) / np.log(r)) + 1
        else:
            r, n = 1.0, round(L / h0)
        hs = h0 * r ** np.arange(n)
        hs *= L / hs.sum()
        x += list(x0 + np.cumsum(hs))
    x = np.array(x)
    x[-1] = pts[-1][0]
    return x


@pytest.fixture(scope="module")
def schottky_device():
    x = line_mesh([(0.0, 1e-8), (1e-4, 5e-7), (3e-4, 5e-6)])
    N = len(x)
    return Device1D(Mesh1D(x), 1e16, 0.0, [Contact("sch", 0, "schottky", barrier=0.8), Contact("ohm", N - 1)])


@pytest.fixture(scope="module")
def diode():
    xj, L = 0.5e-4, 10.5e-4
    x = line_mesh([(0.0, 1e-6), (xj, 1e-7), (L, 1e-6)])
    return x, np.where(x < xj, 1e19, 0.0), np.where(x < xj, 0.0, 1e16)


@pytest.mark.medium
def test_schottky_image_force(schottky_device):
    s = BoundarySolver(schottky_device, P, MS, image_force=True)
    s0 = BoundarySolver(schottky_device, P, MS)
    assert abs(s.result().current["sch"]) < 1e-12
    for V, e in ((-1.0, -1.13635e-6), (0.2, 1.69018e-3)):
        J = s.solve({"sch": V}).current["sch"]
        assert abs(J / e - 1) <= 0.01, (V, J)
        assert abs(J) > abs(s0.solve({"sch": V}).current["sch"])
    with pytest.raises(RefusalError):   # Schottky barrier is a required input
        BoundarySolver(Device1D(Mesh1D(np.linspace(0, 1e-4, 50)), 1e16, 0.0,
                                [Contact("s", 0, "schottky"), Contact("o", 49)]), P, MS)


@pytest.mark.medium
def test_current_drive_inverse(diode):
    x, Nd, Na = diode
    N = len(x)
    dev = Device1D(Mesh1D(x), Nd, Na, [Contact("top", 0), Contact("bot", N - 1)])
    s = BoundarySolver(dev, P, MS)
    I5 = s.solve({"top": -0.5}).current["top"]
    V, r = solve_current_drive(s, "top", I5, V0=-0.45)
    assert abs(V + 0.5) <= 1e-9
    V, r = solve_circuit(s, "top", CircuitDrive("resistor", -0.6, R=10.0), V0=-0.5)
    assert abs(V + r.current["top"] * 10.0 + 0.6) <= 1e-12
    assert abs(V + 0.5175753) <= 2e-6          # DEVSIM -0.5175753 on its own (finer) mesh
    V, r = solve_circuit(s, "top", CircuitDrive("floating"), V0=-0.2)
    assert abs(V) <= 1e-12


def test_boundary_solver_matches_ohmic():
    x = np.linspace(0.0, 2e-4, 401)
    Nd = np.where(x < 1e-4, 1e17, 0.0)
    Na = np.where(x < 1e-4, 0.0, 1e16)
    dev = Device1D(Mesh1D(x), Nd, Na, [Contact("a", 0), Contact("b", 400)])
    ref = solve_bias_1d(dev, {"a": -0.3}, P, MS)
    got = BoundarySolver(dev, P, MS).solve({"a": -0.3})
    assert abs(got.current["a"] / ref.current["a"] - 1) <= 1e-9
    assert np.max(np.abs(got.state.psi - ref.state.psi)) <= 1e-10


