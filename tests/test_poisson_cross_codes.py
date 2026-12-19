"""Cross-code consistency of the three equilibrium Poisson solvers in the package (D2 hardening; class T6).

The 1D box-method Poisson exists three times, written independently: poisson.equilibrium1d (D2), the MOS solver in
mos.quasi_static (D5, logarithmic damping, its own gate boundary) and the zero-bias start of dd.solve (D3) plus the
full drift-diffusion solve at zero bias. On the same mesh and doping they must give the same potential to round-off.
A disagreement would point at a convention slip (gate boundary, sheet charge, contact value, doping lumping).
"""
import numpy as np
import pytest

from drift_diffusion_tcad.constants import get_constants
from drift_diffusion_tcad.mesh import grid1d as g
from drift_diffusion_tcad.mos.analytic import MOSStack
from drift_diffusion_tcad.mos.quasi_static import MOSCapacitor1D, mos_mesh
from drift_diffusion_tcad.poisson import equilibrium1d as eq
from drift_diffusion_tcad.structure import Contact, Device1D

C = get_constants("codata2022")


@pytest.mark.parametrize("sub_type,Qf,phi_ms", [("p", 0.0, 0.0), ("p", 3e11, -0.9), ("n", 1e10, 0.2)])
@pytest.mark.parametrize("VG", [-1.5, 0.0, 0.8, 1.6, 3.0])
def test_mos_d2_vs_d5(sub_type, Qf, phi_ms, VG):
    """D2 solve_equilibrium_1d with a gate contact vs D5 MOSCapacitor1D on D5's own mesh: |dpsi| <= 1e-10 V
    (both stop near 1e-13 V on the update; inversion layers make the last digits mesh-sensitive, not code-sensitive)."""
    st = MOSStack(t_ox=10e-7, N_sub=1e17, sub_type=sub_type, phi_ms=phi_ms, Qf=Qf)
    cap = MOSCapacitor1D(st, C)
    psi5 = cap.solve(VG).copy()
    mesh, iif, _ = mos_mesh(st)
    si = mesh.x >= 0
    nd = np.where(si, st.N_sub if sub_type == "n" else 0.0, 0.0)
    na = np.where(si, st.N_sub if sub_type == "p" else 0.0, 0.0)
    dev = Device1D(mesh, nd, na, [Contact("gate", 0, kind="gate", phi_ms=phi_ms), Contact("body", mesh.n_nodes - 1)],
                   Qf=Qf)
    r = eq.solve_equilibrium_1d(dev, C, gate_bias={"gate": VG})
    assert np.max(np.abs(r.state.psi - psi5)) <= 1e-10
    # gate charge: minus D2's gate-row residual vs D5's eps_ox (psi_0 - psi_1)/h_0
    F, _ = eq.poisson_residual(r.state.psi, dev, C)
    assert abs(-F[0] - cap.Q_gate) <= 1e-9 * max(abs(cap.Q_gate), 1e-12)   # contact row = minus its charge


def test_diode_d2_vs_d3_zero_bias():
    """D2 equilibrium vs D3's zero-bias Poisson start and the full drift-diffusion solve at 0 V on the golden sinh3
    mesh (junction at a face midpoint): |dpsi| <= 1e-12 V; D3's carriers stay at equilibrium (n p = n_i^2)."""
    from drift_diffusion_tcad.dd import constant_models
    from drift_diffusion_tcad.dd.solve import build_system, equilibrium_state, solve_bias_1d

    x = g.sinh_nodes(2e-4, 405, g.sinh_k(2e-4, 135, 2e-7))
    m = g.Mesh1D(x)
    dev = Device1D(m, g.node_doping(m, lambda s: np.where(s < 0, 0.0, 1e17)),
                   g.node_doping(m, lambda s: np.where(s < 0, 1e16, 0.0)), [Contact("p", 0), Contact("n", len(x) - 1)])
    r2 = eq.solve_equilibrium_1d(dev, C)
    models = constant_models(1e-8)
    u, n, p = equilibrium_state(build_system(dev, C, models)[0])
    assert np.max(np.abs(u * C.Vt - r2.state.psi)) <= 1e-12
    r3 = solve_bias_1d(dev, {"p": 0.0, "n": 0.0}, C, models=models)
    assert np.max(np.abs(r3.state.psi - r2.state.psi)) <= 1e-12
    assert np.max(np.abs(r3.state.n * r3.state.p / C.ni**2 - 1)) <= 1e-10
