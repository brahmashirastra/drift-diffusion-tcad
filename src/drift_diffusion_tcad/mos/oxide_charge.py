"""Oxide charges and interface traps (D5 non-ideal stacks; research/1219/traps-report.md sec. 2-4).

Charge classes (Deal 1980 names): fixed charge Q_f (sheet at the Si/SiO2 node), interface traps Q_it (sheet at the
node, occupancy follows the surface Fermi level at equilibrium), mobile ions N_m (sheet at distance x_m from the
gate), oxide trapped charge (inputs only). All stored as number densities: cm^-2 (sheets) and cm^-2 eV^-1 (D_it).

Trap convention (traps-report F2: fixed charge and the neutral level cannot be told apart from a C-V curve, so the
code fixes one): neutral level at the intrinsic level E_i. Donor-like below E_i (charge +q N (1 - f), neutral when
filled), acceptor-like above E_i (charge -q N f). Equilibrium occupancy f = 1/(1 + exp((E_k - (E_F - E_i))/kT)),
with E_F - E_i = q psi at the interface node (psi from the intrinsic level, Fermi level 0 at equilibrium).

Quadrature: midpoint rule, >= 20 levels over the band (DEVSIM run: 20 levels within 0.06 mV of the analytic shift,
4 levels off by 23 mV; traps-report F5). Band gap for the full-gap span: 1.12 eV, registry mat.Eg.si.300K.textbook
(unverified; pairs with the n_i lock, not with Green's 1.1242).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..constants import Constants
from ..errors import RefusalError

EG_SI_TEXTBOOK = 1.12  # eV, registry mat.Eg.si.300K.textbook (unverified, see module docstring)

# Defaults (DEVICE-START-HERE sec. 4; DD-17, maintainer decision 2026-12-18): Q_f 1e10 cm^-2 default, 3e11 high case;
# D_it midgap 1e10 after a hydrogen anneal, 3e11 cm^-2 eV^-1 without one, (100). traps-report sec. 3.
QF_DEFAULT = 1e10
QF_HIGH = 3e11
DIT_AFTER_H2_ANNEAL = 1e10
DIT_NO_H2_ANNEAL = 3e11

_SHEET_UNITS = {"cm^-2": 1.0, "cm-2": 1.0, "1/cm^2": 1.0, "#/cm^2": 1.0, "m^-2": 1e-4, "1/m^2": 1e-4}
_DIT_UNITS = {"cm^-2 eV^-1": 1.0, "cm-2 eV-1": 1.0, "1/(cm^2 eV)": 1.0, "#/cm^2/eV": 1.0}


def sheet_density(value, units: str | None = None) -> float:
    """Convert a sheet number density to cm^-2. Refuses (T7 traps / suite units rule) a bare number, a charge
    density (C/cm^2, C/m^2) where a number density is expected, or unknown units. Accepts a pint Quantity too."""
    if hasattr(value, "units") and hasattr(value, "magnitude") and units is None:
        try:
            return float(value.to("1/cm**2").magnitude)
        except Exception as exc:  # pint DimensionalityError and friends
            raise RefusalError(f"sheet density needs number per area, got {value.units}") from exc
    if units is None:
        raise RefusalError("sheet density given without units; pass units='cm^-2'")
    u = units.replace(" ", "")
    if "C" in u:
        raise RefusalError(f"{units!r} is a charge density; give a number density in cm^-2 (divide by q)")
    key = {k.replace(" ", ""): v for k, v in _SHEET_UNITS.items()}.get(u)
    if key is None:
        raise RefusalError(f"unknown sheet-density units {units!r}")
    v = float(value) * key
    if not math.isfinite(v):
        raise RefusalError("sheet density must be finite")
    return v


def dit_density(value, units: str | None = None) -> float:
    """Convert an interface-trap density to cm^-2 eV^-1 (refuses a bare number or unknown units)."""
    if units is None:
        raise RefusalError("D_it given without units; pass units='cm^-2 eV^-1'")
    key = {k.replace(" ", ""): v for k, v in _DIT_UNITS.items()}.get(units.replace(" ", ""))
    if key is None:
        raise RefusalError(f"unknown D_it units {units!r}")
    v = float(value) * key
    if v < 0 or not math.isfinite(v):
        raise RefusalError("D_it must be finite and >= 0")
    return v


@dataclass(frozen=True)
class TrapSpectrum:
    """Discrete trap levels: energies E (eV from E_i), sheet densities N (cm^-2), kind +1 donor / -1 acceptor."""

    E: np.ndarray
    N: np.ndarray
    kind: np.ndarray
    label: str = ""

    def __post_init__(self):
        E, N, k = (np.atleast_1d(np.asarray(a, float)) for a in (self.E, self.N, self.kind))
        if not (E.shape == N.shape == k.shape):
            raise RefusalError("trap arrays must have the same length")
        if np.any(N < 0) or not np.all(np.isfinite(N)):
            raise RefusalError("trap densities must be finite and >= 0")
        if not np.all(np.isin(k, (-1.0, 1.0))):
            raise RefusalError("kind must be +1 (donor) or -1 (acceptor)")
        object.__setattr__(self, "E", E)
        object.__setattr__(self, "N", N)
        object.__setattr__(self, "kind", k)

    @property
    def total(self) -> float:
        return float(np.sum(self.N))

    def __add__(self, other: TrapSpectrum) -> TrapSpectrum:
        return TrapSpectrum(np.concatenate([self.E, other.E]), np.concatenate([self.N, other.N]),
                            np.concatenate([self.kind, other.kind]), f"{self.label}+{other.label}")


def _split_kind(E):
    """Neutral level at E_i: donor (+1) below, acceptor (-1) above."""
    return np.where(E < 0.0, 1.0, -1.0)


def _band_levels(n_levels: int, Eg: float):
    if n_levels < 1:
        raise RefusalError("need at least one level")
    edges = np.linspace(-Eg / 2, Eg / 2, int(n_levels) + 1)
    return 0.5 * (edges[1:] + edges[:-1]), np.diff(edges)


def dit_const(D0: float, n_levels: int = 20, Eg: float = EG_SI_TEXTBOOK) -> TrapSpectrum:
    """Uniform D_it = D0 (cm^-2 eV^-1) over the full gap, split at E_i, midpoint rule with ``n_levels`` levels."""
    if D0 < 0:
        raise RefusalError("D0 must be >= 0")
    E, dE = _band_levels(n_levels, Eg)
    return TrapSpectrum(E, D0 * dE, _split_kind(E), f"const({D0:g})")


def dit_u_shape(D_mid: float, D_edge: float, w: float = 0.1, n_levels: int = 100,
                Eg: float = EG_SI_TEXTBOOK) -> TrapSpectrum:
    """U shape D_mid + D_edge [exp((E - Ec)/w) + exp((Ev - E)/w)], E from E_i, Ec = Eg/2, Ev = -Eg/2 (eV)."""
    if D_mid < 0 or D_edge < 0 or w <= 0:
        raise RefusalError("U-shape needs D_mid, D_edge >= 0 and w > 0")
    E, dE = _band_levels(n_levels, Eg)
    D = D_mid + D_edge * (np.exp((E - Eg / 2) / w) + np.exp((-Eg / 2 - E) / w))
    return TrapSpectrum(E, D * dE, _split_kind(E), f"U({D_mid:g},{D_edge:g},{w:g})")


def dit_gaussian(N_tot: float, E0: float, s: float, kind: int, n_levels: int = 41) -> TrapSpectrum:
    """Gaussian band of N_tot traps (cm^-2) centred at E0 (eV from E_i), width s, integrated to +-4 s
    (Charon's +-1 s keeps only 68 %, traps-report F6). Normalised so the levels sum to N_tot exactly."""
    if N_tot < 0 or s <= 0:
        raise RefusalError("Gaussian band needs N_tot >= 0 and s > 0")
    edges = np.linspace(E0 - 4 * s, E0 + 4 * s, int(n_levels) + 1)
    E = 0.5 * (edges[1:] + edges[:-1])
    w = np.exp(-0.5 * ((E - E0) / s) ** 2)
    return TrapSpectrum(E, N_tot * w / w.sum(), np.full(E.shape, float(kind)), f"gauss({N_tot:g},{E0:g},{s:g})")


def dit_pb0(N_tot: float, Eg: float = EG_SI_TEXTBOOK, s: float = 0.10) -> TrapSpectrum:
    """Pb0 centres: donor band at Ev + 0.30 eV, acceptor band at Ev + 0.85 eV, N_tot each (Gerardi 1986, abstract
    level; width 0.10 eV from memory, traps-report table F1). Pb1 is off by default (disputed)."""
    Ev = -Eg / 2
    return dit_gaussian(N_tot, Ev + 0.30, s, +1) + dit_gaussian(N_tot, Ev + 0.85, s, -1)


def occupancy(psi_abs, E, Vt):
    """Equilibrium electron occupancy f = 1/(1 + exp((E - psi)/U_T)); psi_abs broadcasts against E."""
    x = (np.asarray(E)[None, :] - np.atleast_1d(np.asarray(psi_abs, float))[:, None]) / Vt
    return 0.5 * (1.0 - np.tanh(0.5 * x))  # = 1/(1+e^x), no overflow


def trap_charge(psi_abs, spec: TrapSpectrum, consts: Constants):
    """Interface-trap charge per area Q_it (C/cm^2) and dQ_it/dpsi (F/cm^2) at interface potential psi_abs (V from
    E_i, Fermi level 0). Acceptor -q N f, donor +q N (1 - f); both give dQ/dpsi = -q N f (1 - f)/U_T."""
    scalar = np.ndim(psi_abs) == 0
    f = occupancy(psi_abs, spec.E, consts.Vt)
    don = spec.kind > 0
    Q = consts.q * (np.where(don, spec.N * (1.0 - f), -spec.N * f)).sum(axis=1)
    dQ = -consts.q * (spec.N * f * (1.0 - f)).sum(axis=1) / consts.Vt
    if scalar:
        return float(Q[0]), float(dQ[0])
    return Q, dQ


def qf_from_recipe(orientation: str = "100", inert_anneal: bool | None = None, last_dry_T_C: float | None = None,
                   last_ambient: str | None = None) -> tuple[float, str]:
    """Recipe-based fixed-charge default (traps-report sec. 3, proposal P2). Returns (Q_f cm^-2, note).

    - final inert anneal: 1e10 (100), 5e10 (111) (Sze-Ng p393, registry VERIFIED);
    - no inert anneal, last step dry O2 at T (600-1200 C, fast pull): Q_f(111) = 10^(12 - (T - 600)/600),
      (100) = (111)/3 (Plummer Fig. 6.22 schematic, +-2x);
    - wet/steam last: no sourced number -> RefusalError (gap: Deal 1967 not read, DEFERRED);
    - nothing known: the fixed fallback 1e10 (handoff choice).
    """
    if orientation not in ("100", "111"):
        raise RefusalError("orientation must be '100' or '111'")
    ratio = 1.0 if orientation == "111" else 1.0 / 3.0
    if last_ambient is not None and last_ambient.lower() in ("wet", "steam", "h2o"):
        raise RefusalError("no sourced Q_f for a wet/steam last step (Deal 1967 not read); give Q_f explicitly")
    if inert_anneal:
        return (5e10 if orientation == "111" else 1e10), "inert anneal: Sze-Ng p393 (VERIFIED)"
    if last_dry_T_C is not None:
        if not (600.0 <= last_dry_T_C <= 1200.0):
            raise RefusalError("dry-O2 Q_f rule valid 600-1200 C only")
        q111 = 10.0 ** (12.0 - (last_dry_T_C - 600.0) / 600.0)
        return q111 * ratio, "dry O2 fast pull: Plummer Fig. 6.22 schematic fit, +-2x"
    return QF_DEFAULT, "fallback default 1e10 cm^-2 (handoff choice Dec 18)"


def dit_default(h2_anneal: bool | None, orientation: str = "100", n_levels: int = 20) -> TrapSpectrum:
    """Default uniform D_it from the hydrogen-anneal history (traps-report sec. 3): after FGA 1e10 (100) / about 5e10
    (111); without one 3e11 (100). No sourced (111) value without an anneal: refused (give D_it explicitly).
    None (history unknown) -> no traps (ideal stack)."""
    if orientation not in ("100", "111"):
        raise RefusalError("orientation must be '100' or '111'")
    if h2_anneal is None:
        return dit_const(0.0, n_levels)
    if orientation == "111" and not h2_anneal:
        raise RefusalError("no sourced D_it default for (111) without a hydrogen anneal; give D_it explicitly")
    base = (5e10 if orientation == "111" else DIT_AFTER_H2_ANNEAL) if h2_anneal else DIT_NO_H2_ANNEAL
    return dit_const(base, n_levels)
