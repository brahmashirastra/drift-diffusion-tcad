"""D8 cross-check: the package's AC solver against an independent AC implementation (tests/reference/ac1d_indep.py)
and that reference against DEVSIM (specs/D8_ac.md; research/1219/guides/D8.md; golden g8_ssac_C.csv).

Two codes written separately (d8-cv's ac/small_signal.py builds its own linearisation; the reference linearises
through the D3 assembly's analytic Jacobian) must give the same admittance. Rows (class):
  test_reference_vs_devsim_ssac   reference C vs DEVSIM ssac_diode.py at 0-0.5 V, T9a (1e-9); row sums <= 1e-10 |Y11|
  test_package_vs_reference       package Y vs reference Y, 1 Hz to 1e11 Hz, relative 1e-7 in C and |dG|/|Y|
                                  (measured <= 1e-8 on every case below); covers both terminal-current forms
                                  (p-type and n-type first contact), both constants modes, parity and Masetti models
  test_package_models_none        ac_solve(models=None) resolves models like dd.solve_bias_1d (INTERFACE sec. 5)
The package rows skip only while ac.small_signal.ac_solve is not on the branch.
"""
import numpy as np
import pytest
from golden import compare, load_golden
from reference import ac1d_indep as ref

from drift_diffusion_tcad import dd
from drift_diffusion_tcad.constants import get_constants
from drift_diffusion_tcad.devsim_mesh import devsim_diode_device, mesh_points
from drift_diffusion_tcad.mesh.grid1d import Mesh1D
from drift_diffusion_tcad.structure import Contact, Device1D

FREQS = [1.0, 1e3, 1e6, 1e9, 1e10, 1e11]


def _package():
    try:
        from drift_diffusion_tcad.ac.small_signal import ac_solve
    except (ImportError, AttributeError):
        pytest.skip("package AC solver (ac.small_signal.ac_solve) not on this branch yet")
    return ac_solve


def _plan_diode(mirror=False):
    """4 um abrupt 1e16 (p) / 1e17 (n) diode, junction node half and half (control-volume average)."""
    x = mesh_points([(-2e-4, 5e-7), (0.0, 1e-8), (2e-4, 5e-7)])
    Na = np.where(x < 0, 1e16, 0.0)
    Nd = np.where(x < 0, 0.0, 1e17)
    j = x == 0.0
    Na[j], Nd[j] = 0.5e16, 0.5e17
    if mirror:
        x, Na, Nd = -x[::-1], Na[::-1].copy(), Nd[::-1].copy()
    return Device1D(Mesh1D(x), Nd, Na, contacts=[Contact("first", 0), Contact("last", x.size - 1)])


def _c16_device():
    x = mesh_points([(0.0, 1e-6), (1e-3, 1e-7), (2e-3, 1e-6)])
    Na = np.where(x <= 1e-3, 1e18, 0.0)
    Nd = np.where(x <= 1e-3, 0.0, 1e18)
    return Device1D(Mesh1D(x), Nd, Na, contacts=[Contact("top", 0), Contact("bot", x.size - 1)])


def test_reference_vs_devsim_ssac():
    c, dev = get_constants("devsim_parity"), devsim_diode_device("ssac")
    volts = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
    C, guess = [], None
    for V in volts:
        r = dd.solve_bias_1d(dev, {"top": V}, c, guess=guess)
        guess = r
        ac = ref.ac_solve(r, dev, c, freqs=[1.0])
        C.append(ac.C[("top", "top")][0])
        Y11 = abs(ac.Y[("top", "top")][0])
        assert abs(ac.row_sum("top")[0]) <= 1e-10 * Y11 and abs(ac.col_sum("top")[0]) <= 1e-10 * Y11
    compare(load_golden("g8_ssac_C"), "C_top_m1", C, unit="F/cm^2", mode="devsim_parity", tol="T9a_current",
            key="V", at=volts).check()


CASES = [
    ("ssac parity", lambda: devsim_diode_device("ssac"), "devsim_parity", None, (0.0, 0.3, 0.5)),
    ("B1 nodes parity", lambda: devsim_diode_device(), "devsim_parity", None, (-1.0, 0.4)),
    ("20 um C-16 parity", _c16_device, "devsim_parity", None, (-1.0, 0.0, 0.3)),
    ("4 um codata Masetti", _plan_diode, "codata2022", "masetti", (-2.0, 0.0, 0.6)),
    ("4 um mirrored (n first)", lambda: _plan_diode(True), "codata2022", "masetti", (-0.4, 0.0, 2.0)),
]


@pytest.mark.medium
@pytest.mark.parametrize("name,make,mode,mob,volts", CASES, ids=[c[0] for c in CASES])
def test_package_vs_reference(name, make, mode, mob, volts):
    ac_solve = _package()
    from drift_diffusion_tcad.physics.models import ModelSet

    c, dev = get_constants(mode), make()
    models = ModelSet(mobility=mob) if mob else None
    first = dev.contacts[0].name
    for V in volts:
        r = dd.solve_bias_1d(dev, {first: V}, c, models=models)
        a = ac_solve(r, dev, c, models=models if models is not None else ModelSet(mobility="constant"), freqs=FREQS)
        b = ref.ac_solve(r, dev, c, models=models, freqs=FREQS)
        for key in b.Y:
            ya, yb = a.Y[key], b.Y[key]
            assert np.max(np.abs(ya.imag / yb.imag - 1)) <= 1e-7, (name, V, key, "C")
            assert np.max(np.abs(ya.real - yb.real) / np.abs(yb)) <= 1e-7, (name, V, key, "G")


def test_package_models_none():
    """dd.solve_bias_1d(models=None) picks ModelSet() (codata) or DEVSIM simple physics (parity); ac_solve must too."""
    ac_solve = _package()
    for mode, make in (("devsim_parity", lambda: devsim_diode_device("ssac")), ("codata2022", _plan_diode)):
        c, dev = get_constants(mode), make()
        r = dd.solve_bias_1d(dev, {dev.contacts[0].name: 0.0}, c)
        a = ac_solve(r, dev, c, freqs=[1.0])
        b = ref.ac_solve(r, dev, c, freqs=[1.0])
        k = (dev.contacts[0].name, dev.contacts[0].name)
        assert abs(a.C[k][0] / b.C[k][0] - 1) <= 1e-7, mode
