"""D5 on a Device1D (any doping profile), including the process-to-device chain (D6 integration, handoff run).

Rows and classes:
- test_device_path_equals_stack: uniform Device1D on the stack's own mesh gives the stack results (T6, 1e-12).
- test_device_vs_poisson_equilibrium1d: non-uniform boron profile with Q_f; the D5 solver and d2's independent
  equilibrium Poisson (poisson.equilibrium1d, Armijo Newton) agree on psi at every node (1e-9 V).
- test_device_lf_vs_finite_difference: exact linear-response C_LF vs a centred difference of the gate charge (5e-7).
- test_process_file_vt_vs_devsim: implant-repo file chan_B (47.4 nm oxide, B 2e12 channel implant, 1e15 background)
  read by io.structure_reader, V_T at psi_s = 2 phi_F(bulk), parity constants, phi_ms = 0, Q_f = 0, against the
  handoff run's DEVSIM 2.13.0 MOS built from the same file (handoff/devsim_mos_results.json, 2.5475166 V); 1e-4 V
  (measured 1.2e-5 V on the file's own nodes, 1.2e-5 V on a DEVSIM-like 3 um mesh; remap and mesh differ).
- refusals (T8).
"""
from pathlib import Path

import numpy as np
import pytest

from drift_diffusion_tcad.constants import get_constants
from drift_diffusion_tcad.errors import RefusalError
from drift_diffusion_tcad.mesh.grid1d import Mesh1D
from drift_diffusion_tcad.mos.analytic import MOSStack
from drift_diffusion_tcad.mos.quasi_static import (
    capacitor_from_device,
    mos_cv,
    mos_cv_device,
    mos_mesh,
    threshold_voltage,
    threshold_voltage_device,
)
from drift_diffusion_tcad.poisson.equilibrium1d import solve_equilibrium_1d
from drift_diffusion_tcad.structure import Contact, Device1D

C = get_constants("codata2022")
P = get_constants("devsim_parity")
HANDOFF = Path(__file__).parent / "data" / "handoff"


def _device(Na_fn, Qf=0.0, phi_ms=0.0, stack=None):
    mesh, _iif, _ = mos_mesh(stack or MOSStack())
    x = mesh.x
    Na = np.where(x >= 0, Na_fn(np.maximum(x, 0.0)), 0.0)
    return Device1D(mesh, 0.0, Na, [Contact("gate", 0, kind="gate", phi_ms=phi_ms), Contact("body", len(x) - 1)],
                    Qf=Qf)


def _gauss(x):
    return 1e17 + 4e17 * np.exp(-0.5 * ((x - 30e-7) / 15e-7) ** 2)


def test_device_path_equals_stack():
    st = MOSStack(Qf=3e11, phi_ms=-0.2)
    dev = _device(lambda x: np.full_like(x, 1e17), Qf=3e11, phi_ms=-0.2)
    V = [-1.0, 0.0, 0.6, 1.3, 2.5]
    a = mos_cv(st, V, C)
    b = mos_cv_device(dev, V, C)
    for k in ("C_lf", "C_hf", "Q", "psi_s"):
        assert np.allclose(getattr(a, k), getattr(b, k), rtol=1e-12, atol=1e-15), k
    assert abs(threshold_voltage(st, C) - threshold_voltage_device(dev, C)) < 1e-12


def test_device_vs_poisson_equilibrium1d():
    dev = _device(_gauss, Qf=1e11, phi_ms=0.1)
    cap = capacitor_from_device(dev, C)
    for vg in (-1.0, 0.0, 0.8, 1.6, 2.5):
        for vv in np.linspace(cap.VG if cap.VG is not None else 0.0, vg, 12):
            cap.solve(vv)
        ref = solve_equilibrium_1d(dev, C, gate_bias={"gate": vg}, psi0=cap.psi)
        assert np.max(np.abs(ref.state.psi - cap.psi)) <= 1e-9, vg
        assert abs(cap.gauss_residual()) <= 1e-12 * max(abs(cap.Q_gate), 1e-9)


def test_device_lf_vs_finite_difference():
    dev = _device(_gauss, Qf=1e11)
    cap = capacitor_from_device(dev, C)
    for vg in (-0.8, 0.4, 1.2, 2.0):
        for vv in np.linspace(cap.VG if cap.VG is not None else 0.0, vg, 12):
            cap.solve(vv)
        c_lin = cap.capacitance("lf")
        h = 1e-4
        cap.solve(vg + h)
        qp = cap.Q_gate
        cap.solve(vg - h)
        qm = cap.Q_gate
        cap.solve(vg)
        assert abs((qp - qm) / (2 * h) / c_lin - 1) <= 5e-7, vg
        assert cap.capacitance("brews") <= c_lin * (1 + 1e-12)


@pytest.mark.medium
def test_process_file_vt_vs_devsim():
    from drift_diffusion_tcad import read_structure

    s = read_structure(HANDOFF / "chan_B.h5")
    dev = s.to_device1d(Qf=0.0)                      # the file's own nodes (1 um), oxide graded to 0.1 nm
    assert abs(threshold_voltage_device(dev, P) - 2.5475166483316585) <= 1e-4
    tox = s.t_ox                                     # DEVSIM-like mesh: oxide 20 cells, Si 1e-8 cm graded to 3 um
    xo = np.linspace(-tox, 0.0, 21)
    xs = np.concatenate([[0.0], np.geomspace(1e-8, 3e-4, 500)])
    mesh = Mesh1D(np.concatenate([xo[:-1], xs]), np.array(["SiO2"] * 20 + ["Si"] * 500, dtype=object))
    dev3 = s.to_device1d(mesh, Qf=0.0)
    assert abs(threshold_voltage_device(dev3, P) - 2.5475166483316585) <= 1e-4
    r = mos_cv_device(dev3, [0.0, 2.5475166483316585], P)
    assert r.provenance["structure"]["Qf_cm2"] == 0.0 and r.C_hf[1] < r.C_lf[1]


def test_device_refusals():
    mesh, _iif, _ = mos_mesh(MOSStack())
    n = mesh.n_nodes
    with pytest.raises(RefusalError):        # no gate
        capacitor_from_device(Device1D(mesh, 0.0, 1e17, [Contact("a", 0), Contact("b", n - 1)]), C)
    with pytest.raises(RefusalError):        # gate without phi_ms
        capacitor_from_device(Device1D(mesh, 0.0, 1e17, [Contact("g", 0, kind="gate"), Contact("b", n - 1)]), C)
    with pytest.raises(RefusalError):        # intrinsic body
        capacitor_from_device(Device1D(mesh, 0.0, 0.0, [Contact("g", 0, kind="gate", phi_ms=0.0),
                                                        Contact("b", n - 1)]), C)
