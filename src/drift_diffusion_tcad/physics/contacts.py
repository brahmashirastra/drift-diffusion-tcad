"""Contact and surface boundary conditions as three building blocks (research/1219/contacts-report.md sec. 2-3).

Block A, fixed value (Dirichlet): ohmic psi, n, p (stable majority-first form) and the MOS gate psi.
Block B, surface flux (Robin): J = q S (c - c0) per unit area, used for Schottky thermionic emission (S = v_R), surface
recombination velocity, and selective contacts. S = 0 is exact zero flux; S -> infinity tends to block A.
Block C, circuit equation: one extra unknown V_c and one extra row per driven contact (voltage, current, series
resistor, floating).

These are pure functions with their derivatives; ``dd`` assembles them into the coupled Newton system.
Sign convention (INTERFACE.md sec. 2): contact current = conventional current from the contact into the device.
For a flux term returned here, ``J`` is the particle-flux density OUT of the device through the surface times q
(A/cm^2, positive when carriers leave), so a solver adds  +J * area  to the carrier's outflow balance.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..constants import Constants, contact_densities, contact_potential
from ..errors import RefusalError

# Richardson constants A** (A/cm^2 K^2) including phonon scattering and quantum reflection, Si at 1e16 and
# 1e4-2e5 V/cm: n-Si 110, p-Si 30 (Sze-Ng p317, read by the contacts run; library copy is the 4th edition 2021).
# Same defaults as Genius (Si_band_default.cc L934-935). DEVICE-START-HERE sec. 4 default.
RICHARDSON_N = 110.0
RICHARDSON_P = 30.0
# Effective densities of states at 300 K (registry mat.Nc.300K.green1990, mat.Nv.300K.green1990, VERIFIED there).
NC_300 = 2.86e19
NV_300 = 3.10e19


# ---------------- Block A ----------------
def ohmic_values(C, V, consts: Constants):
    """Ideal ohmic contact at applied voltage V (V) on net doping C (cm^-3): (psi, n, p).

    Boltzmann, no BGN: psi = V + U_T asinh(C/2n_i); majority = (|C| + sqrt(C^2 + 4 n_i^2))/2, minority = n_i^2/majority
    (stable form, contacts finding 1: the electrons-first textbook form gives 128 instead of 100 cm^-3 at -1e18),
    n = n_i exp((psi - V)/U_T) consistent with phi_n = phi_p = V."""
    psi = np.asarray(V, float) + contact_potential(C, consts)
    n, p = contact_densities(C, consts)
    return psi, n, p


def gate_potential(V_G, phi_ms: float, psi_bulk: float):
    """MOS gate boundary value psi = V_G - phi_ms + psi_bulk (V), psi from the intrinsic level (referee fix 1;
    equivalently V_G - (Phi_m - chi - E_g/2)/q). The plan's psi = V_G - phi_ms puts V_T at 0.898 V, not 1.3150 V."""
    return np.asarray(V_G, float) - phi_ms + psi_bulk


def phi_ms_from_workfunction(phi_m: float, chi: float, Eg: float, psi_bulk: float) -> float:
    """phi_ms = Phi_m - Phi_s (V) with Phi_s = chi + E_g/2 - psi_bulk (eV/q). For Phi_m 4.10, chi 4.05, E_g 1.12 on
    p 1e17 (psi_bulk -0.4167) this is -0.927 V (ch04 text-only number)."""
    return phi_m - (chi + 0.5 * Eg - psi_bulk)


# ---------------- Schottky (block A for psi + block B fluxes) ----------------
@dataclass(frozen=True)
class SchottkyBC:
    """Equilibrium quantities of a Schottky contact (electron barrier ``barrier`` eV, Sze-Ng p311 eq. 58-60, p316
    eq. 81-83): n0 = N_c exp(-phi_B/U_T), p0 = n_i^2/n0, v_R = A** T^2/(q N_c), v_Rp = A**_p T^2/(q N_v);
    psi = V + U_T ln(n0/n_i) (metal Fermi level phi_B below E_c at the interface)."""
    barrier: float
    n0: float
    p0: float
    vR_n: float
    vR_p: float
    psi_offset: float  # U_T ln(n0/n_i): psi at the contact is V + psi_offset (+ image-force correction)


def schottky_equilibrium(barrier: float, consts: Constants, A_n: float = RICHARDSON_N, A_p: float = RICHARDSON_P,
                         Nc: float = NC_300, Nv: float = NV_300, dphi: float = 0.0) -> SchottkyBC:
    """Schottky contact quantities for an electron barrier ``barrier`` (eV; required, no default per metal).
    ``dphi`` (V) lowers the electron barrier and raises the hole barrier by the same amount (Genius form,
    contacts finding 2: mirroring the holes avoids a false 1.9e-10 A/cm^2 hole current at 0 V)."""
    if barrier is None or not (0.0 < barrier < 2.0):
        raise RefusalError("Schottky barrier height (eV) is a required input in (0, 2) eV")
    if A_n <= 0 or A_p <= 0 or Nc <= 0 or Nv <= 0:
        raise RefusalError("Richardson constants and effective densities must be positive")
    Vt, T, q, ni = consts.Vt, consts.T, consts.q, consts.ni
    pb = barrier - dphi
    # log form so very high barriers or low T do not underflow before the ratio is taken
    ln_n0 = math.log(Nc) - pb / Vt
    n0 = math.exp(ln_n0)
    p0 = math.exp(2 * math.log(ni) - ln_n0)
    return SchottkyBC(barrier=barrier, n0=n0, p0=p0, vR_n=A_n * T * T / (q * Nc), vR_p=A_p * T * T / (q * Nv),
                      psi_offset=Vt * (ln_n0 - math.log(ni)))


def image_force_lowering(E_normal, eps_abs: float, q: float):
    """Image-force barrier lowering dphi = sqrt(q E/(4 pi eps_s)) (V), Sze-Ng p300 eq. 33-36 (read by the contacts run).
    E_normal: field magnitude pointing the reverse-bias way at the contact (V/cm); clamped at 0 when the field
    reverses (forward bias past flat band). Si 11.7: 0.0111 / 0.0351 / 0.1109 V at 1e4 / 1e5 / 1e6 V/cm."""
    E = np.maximum(np.asarray(E_normal, float), 0.0)
    return np.sqrt(q * E / (4.0 * math.pi * eps_abs))


# ---------------- Block B ----------------
def robin_flux(c, c0, S, q: float):
    """Surface flux J = q S (c - c0) (A/cm^2, carriers leaving when c > c0) and dJ/dc = q S.
    S in cm/s (S = 0 gives exact zero flux), c, c0 in cm^-3."""
    if np.any(np.asarray(S) < 0):
        raise RefusalError("surface velocity must be >= 0 (cm/s)")
    c = np.asarray(c, float)
    return q * S * (c - c0), q * S * np.ones_like(c)


def schottky_fluxes(n, p, bc: SchottkyBC, q: float):
    """Thermionic-emission fluxes at a Schottky contact: (Jn, dJn/dn, Jp, dJp/dp), each q v_R (c - c0).
    Must be used with the drift-diffusion bulk (thermionic-emission-diffusion, Sze-Ng eq. 81-82), never tested
    against plain eq. 59 (12-15 % higher, contacts finding 3); a pinned n = n0 contact is 7-13x too high."""
    Jn, dJn = robin_flux(n, bc.n0, bc.vR_n, q)
    Jp, dJp = robin_flux(p, bc.p0, bc.vR_p, q)
    return Jn, dJn, Jp, dJp


def surface_srh(n, p, ni: float, S_n: float, S_p: float, n1: float | None = None, p1: float | None = None):
    """General SRH surface recombination per area U_s = (n p - n_i^2) / ((n + n1)/S_p + (p + p1)/S_n) (cm^-2 s^-1)
    and its derivatives (dU/dn, dU/dp). Added (times q and area) to both continuity rows of the surface node.
    n1 = p1 = n_i (midgap level) by default. S_n, S_p in cm/s; either zero switches the term off (U_s = 0)."""
    if S_n < 0 or S_p < 0:
        raise RefusalError("surface recombination velocities must be >= 0 (cm/s)")
    n = np.asarray(n, float)
    p = np.asarray(p, float)
    if S_n == 0 or S_p == 0:
        z = np.zeros(np.broadcast(n, p).shape)
        return z, z.copy(), z.copy()
    n1 = ni if n1 is None else n1
    p1 = ni if p1 is None else p1
    num = n * p - ni * ni
    den = (n + n1) / S_p + (p + p1) / S_n
    U = num / den
    dUdn = p / den - num / den**2 / S_p
    dUdp = n / den - num / den**2 / S_n
    return U, dUdn, dUdp


# ---------------- Block C ----------------
@dataclass(frozen=True)
class CircuitDrive:
    """Extra circuit row for a driven contact; unknowns V_c (V) and the integrated contact current I_c (A/cm^2,
    conventional current from the contact into the device, INTERFACE.md sec. 2).

    kind "voltage":  V_c - value = 0
         "current":  I_c - value = 0       (start from a voltage-driven solution; damp V_c, contacts finding 4)
         "resistor": value - V_c - R I_c = 0  (value = source voltage, R in ohm cm^2: the source pushes I_c into the
                     device through R, so V_c = value - R I_c)
         "floating": I_c = 0
    """
    kind: str
    value: float = 0.0
    R: float = 0.0

    def __post_init__(self):
        if self.kind not in ("voltage", "current", "resistor", "floating"):
            raise RefusalError(f"unknown drive kind {self.kind!r}")
        if self.kind == "resistor" and not (self.R > 0):
            raise RefusalError("series resistance must be > 0 (ohm cm^2)")
        if not math.isfinite(self.value):
            raise RefusalError("drive value must be finite")

    def residual(self, Vc: float, Ic: float):
        """(r, dr/dV_c, dr/dI_c). The solver chains dr/dI_c with dI_c/d(contact-node unknowns)."""
        if self.kind == "voltage":
            return Vc - self.value, 1.0, 0.0
        if self.kind == "current":
            return Ic - self.value, 0.0, 1.0
        if self.kind == "resistor":
            return self.value - Vc - self.R * Ic, -1.0, -self.R
        return Ic, 0.0, 1.0


def damp_contact_voltage(dV, Vt: float):
    """Logarithmic damping of a contact-voltage Newton update (same rule as psi; contacts proposal P4):
    sign(dV) U_T ln(1 + |dV|/U_T). Convergence on circuit nodes uses an absolute test in volts."""
    dV = np.asarray(dV, float)
    return np.sign(dV) * Vt * np.log1p(np.abs(dV) / Vt)
