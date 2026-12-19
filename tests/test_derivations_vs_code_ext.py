"""Package code vs the independent derivations in tests/derivations/device.py, for the rows that had no code-side
check yet (BOARD item "test_derivations_vs_code.py extensions"; the reviewer's own file is left untouched).

The derivations are written separately (mpmath, parameter tables transcribed from the guides), so agreement checks
both the formulas and the parameter transcription in the package. Classes: T6 (identity, 1e-12 relative unless the
row says), T10 (mesh-converged vs exact, 1e-4).

Rows:
- D2 junction: V_bi and the exact psi drop (vbi, psi_drop_exact) vs ``poisson.equilibrium1d``; the exact peak field
  (junction_peak_field, no mesh) vs the solver's field on a fine face-midpoint mesh, both constants modes; the
  depletion estimates (depletion_emax) vs the solved field (+0.57 % / -2.85 %, guide D2).
- D3/D7 mobility: Masetti (P, As, B), Caughey-Thomas (n, p), Canali eq. 2 parameters and velocity.
- Lifetimes: Scharfetter set 3 tau(N); Auger lifetime 1/(C N^2) from the package's Auger rate at low injection.
"""
import numpy as np
import pytest
from derivations import device as dv
from tolerance import assert_rel, assert_T10

from drift_diffusion_tcad.constants import get_constants
from drift_diffusion_tcad.mesh import grid1d as g
from drift_diffusion_tcad.physics import mobility as mob
from drift_diffusion_tcad.physics import recombination as rec
from drift_diffusion_tcad.poisson import equilibrium1d as eq
from drift_diffusion_tcad.structure import Contact, Device1D

NA, ND = 1e16, 1e17
N_GRID = np.logspace(14, 21, 29)


def _junction(mode, M=3645):
    c = get_constants(mode)
    m = g.Mesh1D(g.sinh_nodes(2e-4, M, g.sinh_k(2e-4, 135, 2e-7)))
    d = Device1D(m, g.node_doping(m, lambda x: np.where(x < 0, 0.0, ND)),
                 g.node_doping(m, lambda x: np.where(x < 0, NA, 0.0)), [Contact("l", 0), Contact("r", m.n_nodes - 1)])
    return c, d, eq.solve_equilibrium_1d(d, c)


@pytest.mark.parametrize("mode", ["codata2022", "devsim_parity"])
def test_junction_vs_derivation(mode):
    c, d, r = _junction(mode)
    drop = r.state.psi[-1] - r.state.psi[0]
    assert abs(drop - dv.psi_drop_exact(NA, ND, mode)) <= 1e-12
    assert abs(eq.vbi(d, c) - dv.psi_drop_exact(NA, ND, mode)) <= 1e-14
    assert abs(drop - dv.vbi(NA, ND, mode)) <= 1e-12
    E_exact, psij = dv.junction_peak_field(NA, ND, mode)
    assert_T10(np.abs(eq.face_field(r, d)).max(), E_exact)
    x = d.mesh.x
    j = int(np.searchsorted(x, 0.0))
    psi0 = r.state.psi[j - 1] + (r.state.psi[j] - r.state.psi[j - 1]) * (0 - x[j - 1]) / (x[j] - x[j - 1])
    assert abs(psi0 - psij) <= 1e-6


def test_junction_vs_depletion_derivation():
    c, d, r = _junction("codata2022")
    E = np.abs(eq.face_field(r, d)).max()
    assert abs(E / dv.depletion_emax(NA, ND, tail=True) - 1 - 0.0057) < 0.0005
    assert abs(E / dv.depletion_emax(NA, ND, tail=False) - 1 + 0.0285) < 0.0005


@pytest.mark.parametrize("dopant", ["phosphorus", "arsenic"])
def test_masetti_electrons_vs_derivation(dopant):
    code = mob.masetti(N_GRID, "n", dopant)
    ref = np.array([dv.masetti(N, dopant) for N in N_GRID])
    assert_rel(code, ref, 1e-12, f"Masetti n {dopant}")


def test_masetti_holes_vs_derivation():
    code = mob.masetti(N_GRID, "p", "boron")
    ref = np.array([dv.masetti(N, "boron") for N in N_GRID])
    assert_rel(code, ref, 1e-12, "Masetti p boron")


@pytest.mark.parametrize("carrier", ["n", "p"])
def test_caughey_thomas_vs_derivation(carrier):
    code = mob.caughey_thomas(N_GRID, carrier)
    ref = np.array([dv.caughey_thomas(N, carrier) for N in N_GRID])
    assert_rel(code, ref, 1e-12, f"Caughey-Thomas {carrier}")


@pytest.mark.parametrize("carrier", ["n", "p"])
@pytest.mark.parametrize("T", [250.0, 300.0, 370.0, 430.0])
def test_canali_parameters_vs_derivation(carrier, T):
    beta, vs = mob.canali_parameters(carrier, T, "eq2")
    b_ref, vs_ref = dv.canali_eq2(carrier, T)
    assert_rel(beta, b_ref, 1e-12, "Canali beta")
    assert_rel(vs, vs_ref, 1e-12, "Canali v_s")


@pytest.mark.parametrize("carrier,mu_low", [("n", 1350.0), ("p", 480.0)])
def test_canali_velocity_vs_derivation(carrier, mu_low):
    """Above 1e3 V/cm the package's 1 V/cm regulariser E0 moves the velocity by < 1e-6 relative (F = sqrt(E^2+E0^2)
    differs from E by E0^2/2E^2), so the derivation (no regulariser) is matched to 1e-6."""
    beta, vs = dv.canali_eq2(carrier, 300)
    E = np.logspace(3, 6, 13)
    code = mob.drift_velocity(mu_low, E, carrier, 300.0, "eq2")
    ref = np.array([dv.canali_velocity(mu_low, e, beta, vs) for e in E])
    assert_rel(code, ref, 1e-6, f"Canali velocity {carrier}")


@pytest.mark.parametrize("carrier", ["n", "p"])
def test_lifetime_doping_vs_derivation(carrier):
    code = rec.lifetime_doping(N_GRID, carrier, "selberherr3")
    ref = np.array([dv.srh_lifetime_doping(N, carrier) for N in N_GRID])
    assert_rel(code, ref, 1e-12, f"tau(N) {carrier}")
    # verify list E: tau_n 2.785e-6 s and tau_p 2.482e-7 s at 1e18 (quoted 4 digits)
    if carrier == "n":
        assert abs(rec.lifetime_doping(1e18, "n") - 2.785e-6) <= 0.5e-9
    else:
        assert abs(rec.lifetime_doping(1e18, "p") - 2.482e-7) <= 0.5e-10


@pytest.mark.parametrize("N", [1e17, 1e18, 1e19])
def test_auger_lifetime_vs_derivation(N):
    """n-type N, small hole excess dp: R = (C_n n + C_p p)(n p - n_i^2) -> C_n N^2 dp, so dp/R = 1/(C_n N^2)."""
    c = get_constants("codata2022")
    Cn = rec.AUGER_DZIEWIOR["Cn"]
    p0 = c.ni**2 / N
    dp = 1e-6 * p0 + 1.0
    R = rec.auger(N, p0 + dp, c)[0]
    assert_rel(dp / R, dv.auger_lifetime(N, Cn), 1e-6, "Auger lifetime")
