"""Contact building blocks (SPEC.md "Added from the contacts ... runs"; research/1219/contacts-report.md sec. 2-3).

Rows and classes: test_ohmic_contact_values (T2; parity constants, DEVSIM agrees to 10 digits), test_contact_minority_stable
(T6 1e-14), gate boundary (T6), Schottky equilibrium quantities (T2 against hand values: v_R 2.16e6 cm/s, own calc in
contacts sec. 3.2), image-force lowering (T2: 0.0111 / 0.0351 / 0.1109 V at 1e4 / 1e5 / 1e6 V/cm, Si 11.7; Sze-Ng p300
"0.035 V at 1e5 with eps 12" as T3), Robin flux limits (T8), surface SRH derivatives (T6 against centred differences)
and zero at equilibrium, circuit rows (T6). End-to-end rows (test_schottky_iv, test_surface_recombination,
current-driven inverse) need the drift-diffusion solver and live in test_contacts_dd.py once D3 lands.
"""
import math

import numpy as np
import pytest
from tolerance import assert_rel, assert_T2

from drift_diffusion_tcad.constants import get_constants
from drift_diffusion_tcad.errors import RefusalError
from drift_diffusion_tcad.physics.contacts import (
    NC_300,
    CircuitDrive,
    damp_contact_voltage,
    gate_potential,
    image_force_lowering,
    ohmic_values,
    phi_ms_from_workfunction,
    robin_flux,
    schottky_equilibrium,
    schottky_fluxes,
    surface_srh,
)

C = get_constants("codata2022")
P = get_constants("devsim_parity")


def test_ohmic_contact_values():
    psi, n, p = ohmic_values([1e20, -1e18, 0.0], 0.0, P)
    assert_T2(psi[0], "0.596074650")
    assert_T2(psi[1], "-0.476859720")
    assert psi[2] == 0.0
    assert_rel(n[0], 1e20, 1e-15)
    assert_T2(p[0], "1.0")
    assert_T2(n[1], "100")
    assert_rel(p[1], 1e18, 1e-15)
    assert_rel([n[2], p[2]], [1e10, 1e10], 1e-15)


def test_ohmic_contact_equilibrium():
    """Contact node neutral and n p = n_i^2 to 1e-6 of |C| (both identities hold to rounding here)."""
    for mode in (C, P):
        Cn = np.array([-1e20, -1e18, -1e15, 0.0, 1e15, 1e18, 1e20])
        psi, n, p = ohmic_values(Cn, 0.37, mode)
        n -= mode.contact_eps_density
        p -= mode.contact_eps_density
        assert np.all(np.abs(Cn + p - n) <= 1e-12 * np.maximum(np.abs(Cn), 1.0) + 1e-6)
        assert_rel(n * p, mode.ni**2, 1e-14, "mass action")
        assert_rel(n, mode.ni * np.exp((psi - 0.37) / mode.Vt), 1e-12, "n from psi and phi_n = V")


def test_ohmic_minority_stable_exact():
    """Against the exact minority n_i^2/majority in 50-digit arithmetic (T6 1e-14); SPEC's quoted 100, 1e4, 1e5 are
    n_i^2/|N| and differ from the exact value by n_i^2/N^2 (1e-10 at -1e15), so they are checked at 2e-10."""
    mpmath = pytest.importorskip("mpmath")
    mpmath.mp.dps = 50
    Ns = [-1e18, -1e16, -1e15]
    _, n, _ = ohmic_values(Ns, 0.0, C)
    exact = [float(mpmath.mpf(C.ni) ** 2 / ((abs(mpmath.mpf(N)) + mpmath.sqrt(mpmath.mpf(N) ** 2 + 4 * mpmath.mpf(C.ni) ** 2)) / 2))
             for N in Ns]
    assert_rel(n, exact, 1e-14, "stable minority vs exact")
    assert_rel(n, [100.0, 1e4, 1e5], 2e-10, "stable minority vs SPEC")
    _, n20, p20 = ohmic_values(-1e20, 0.0, C)
    assert np.isfinite(n20) and n20 > 0 and np.isfinite(p20)


def test_gate_boundary():
    psib = -C.Vt * math.asinh(1e17 / 2e10)
    assert gate_potential(0.0, 0.0, psib) == psib            # flat band at V_G = phi_ms
    assert gate_potential(1.0, 0.2, psib) == pytest.approx(0.8 + psib, abs=1e-15)
    assert_T2(phi_ms_from_workfunction(4.10, 4.05, 1.12, psib), "-0.927")


def test_schottky_equilibrium():
    bc = schottky_equilibrium(0.8, C)
    assert_T2(bc.vR_n, "2.16e6")                              # A** 110, Nc 2.86e19, 300 K
    assert bc.n0 == pytest.approx(NC_300 * math.exp(-0.8 / C.Vt), rel=1e-13)
    assert bc.n0 * bc.p0 == pytest.approx(C.ni**2, rel=1e-13)
    assert C.ni * math.exp(bc.psi_offset / C.Vt) == pytest.approx(bc.n0, rel=1e-13)
    # Genius form: lowering the electron barrier raises the hole barrier by the same amount
    lo = schottky_equilibrium(0.8, C, dphi=0.03)
    assert lo.n0 / bc.n0 == pytest.approx(math.exp(0.03 / C.Vt), rel=1e-12)
    assert lo.p0 / bc.p0 == pytest.approx(math.exp(-0.03 / C.Vt), rel=1e-12)
    # zero flux at equilibrium densities
    Jn, dJn, Jp, _dJp = schottky_fluxes(bc.n0, bc.p0, bc, C.q)
    assert Jn == 0.0 and Jp == 0.0 and dJn == C.q * bc.vR_n
    with pytest.raises(RefusalError):
        schottky_equilibrium(None, C)
    with pytest.raises(RefusalError):
        schottky_equilibrium(0.8, C, A_n=-1.0)
    # very high barrier at low T does not underflow to a zero ratio
    cold = schottky_equilibrium(1.9, C.with_T(50.0))
    assert cold.n0 >= 0.0 and math.isfinite(cold.psi_offset)


def test_image_force_lowering():
    eps = 11.7 * C.eps0
    d = image_force_lowering([1e4, 1e5, 1e6, -1e5], eps, C.q)
    assert_T2(d[0], "0.0111")
    assert_T2(d[1], "0.0351")
    assert_T2(d[2], "0.1109")
    assert d[3] == 0.0                                        # field reversed: clamped
    assert abs(image_force_lowering(1e5, 12 * C.eps0, C.q) / 0.035 - 1) <= 0.025   # Sze-Ng p300, T3


def test_robin_flux_limits():
    J, _dJ = robin_flux(1e15, 1e15, 1e7, C.q)
    assert J == 0.0
    J0, dJ0 = robin_flux(2e15, 1e15, 0.0, C.q)
    assert J0 == 0.0 and dJ0 == 0.0                           # S = 0: exact Neumann
    J1, _ = robin_flux(2e15, 1e15, 1e3, C.q)
    assert J1 > 0                                             # carriers above c0 leave the device
    with pytest.raises(RefusalError):
        robin_flux(1e15, 1e14, -1.0, C.q)


def test_surface_srh():
    ni = C.ni
    U, dn, dp = surface_srh(1e15, ni**2 / 1e15, ni, 1e3, 1e3)
    assert abs(U) <= 1e-12 * 1e3 * 1e15                       # zero at equilibrium (n p = n_i^2)
    n, p = 3e14, 2e16
    U, dn, dp = surface_srh(n, p, ni, 1e3, 5e2)
    h = 1e-6
    fn = (surface_srh(n * (1 + h), p, ni, 1e3, 5e2)[0] - surface_srh(n * (1 - h), p, ni, 1e3, 5e2)[0]) / (2 * h * n)
    fp = (surface_srh(n, p * (1 + h), ni, 1e3, 5e2)[0] - surface_srh(n, p * (1 - h), ni, 1e3, 5e2)[0]) / (2 * h * p)
    assert dn == pytest.approx(fn, rel=1e-8) and dp == pytest.approx(fp, rel=1e-8)
    # low injection in p-type: U -> S_n (n - n0) when n << p (Sze-Ng p176 eq. 166 form)
    n0 = ni**2 / 1e16
    U, _, _ = surface_srh(1e10, 1e16, ni, 1e4, 1e4)
    assert U == pytest.approx(1e4 * (1e10 - n0), rel=1e-5)
    assert surface_srh(1e10, 1e16, ni, 0.0, 1e4)[0] == 0.0


def test_circuit_drive_rows():
    v = CircuitDrive("voltage", -0.5)
    assert v.residual(-0.5, 123.0) == (0.0, 1.0, 0.0)
    i = CircuitDrive("current", 4.1852678e-3)
    assert i.residual(-0.5, 4.1852678e-3)[0] == 0.0
    r = CircuitDrive("resistor", -0.6, R=10.0)
    # DEVSIM series-R case (contacts sec. 3.6): V_c = -0.5175753 with I such that V_c + I R = -0.6
    I = (-0.6 - (-0.5175753)) / 10.0
    assert abs(r.residual(-0.5175753, I)[0]) <= 1e-12
    assert CircuitDrive("floating").residual(0.3, 0.0)[0] == 0.0
    with pytest.raises(RefusalError):
        CircuitDrive("resistor", 1.0, R=0.0)
    with pytest.raises(RefusalError):
        CircuitDrive("magic")
    d = damp_contact_voltage([1e-6, -2.0], C.Vt)
    assert d[0] == pytest.approx(1e-6, rel=1e-4) and -2.0 < d[1] < 0


def test_symmetry_edge():
    """Insulating / symmetry edge needs no code in the box method (contacts sec. 3.5): an n+ p n+ device mirrored about
    its mid-plane gives, on each half, the potential of the half device whose mid-plane end carries no contact (zero
    flux), to rounding (T6; measured 0 V difference), and the full solution is mirror-symmetric."""
    from drift_diffusion_tcad.mesh.grid1d import Mesh1D
    from drift_diffusion_tcad.poisson.equilibrium1d import solve_equilibrium_1d
    from drift_diffusion_tcad.structure import Contact, Device1D

    xh = np.linspace(0.0, 1e-4, 201)
    xf = np.r_[xh, 2e-4 - xh[::-1][1:]]

    def dop(x):
        near = np.minimum(x, 2e-4 - x) < 0.3e-4
        return np.where(near, 1e18, 0.0), np.where(near, 0.0, 1e16)

    full = Device1D(Mesh1D(xf), *dop(xf), [Contact("a", 0), Contact("b", len(xf) - 1)])
    half = Device1D(Mesh1D(xh), *dop(xh), [Contact("a", 0)])
    rf, rh = solve_equilibrium_1d(full, C), solve_equilibrium_1d(half, C)
    assert np.max(np.abs(rf.state.psi[: xh.size] - rh.state.psi)) <= 1e-12
    assert np.max(np.abs(rf.state.psi - rf.state.psi[::-1])) <= 1e-12
    assert np.allclose(rf.state.n[: xh.size], rh.state.n, rtol=1e-12, atol=0)
