"""Typed material parameter registry (D0). Every value carries a source id and a status; a value without a status
is refused. n_i is locked at 1.0e10 cm^-3 (C-19); mixed parameter bundles are refused by ``check_ni_bundle``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .constants import Constants
from .errors import ProvenanceError, RefusalError

STATUSES = ("VERIFIED", "source-read", "recomputed", "UNVERIFIED")


@dataclass(frozen=True)
class Param:
    value: float
    units: str
    source: str
    status: str

    def __post_init__(self):
        if self.status not in STATUSES:
            raise ProvenanceError(f"parameter from {self.source!r} has no valid status ({self.status!r})")


@dataclass(frozen=True)
class Material:
    name: str
    eps_r: Param
    Eg: Param | None = None
    chi: Param | None = None
    ni: Param | None = None


def get_material(name: str, consts: Constants) -> Material:
    """Si or SiO2 with the permittivity of the constants mode (codata 11.7 / parity 11.1 for Si; 3.9 for SiO2)."""
    src = consts.sources
    if name == "Si":
        st = "source-read" if consts.mode == "devsim_parity" else "UNVERIFIED"  # registry status of 11.7 (C-49)
        return Material(
            "Si",
            eps_r=Param(consts.eps_si, "1", src.get("eps_si", ""), st),
            Eg=Param(1.12, "eV", "Sze-Ng (library copy is 4th ed. 2021); 300 K", "UNVERIFIED"),
            chi=Param(4.05, "eV", "Sze-Ng electron affinity of Si", "UNVERIFIED"),
            ni=Param(consts.ni, "cm^-3", src.get("ni", ""), "UNVERIFIED" if consts.mode == "codata2022"
                     else "source-read"),
        )
    if name == "SiO2":
        return Material("SiO2", eps_r=Param(consts.eps_ox, "1", src.get("eps_ox", ""),
                                            "VERIFIED" if consts.mode == "codata2022" else "source-read"))
    raise RefusalError(f"unknown material {name!r}")


def eps_abs(name: str, consts: Constants) -> float:
    """Absolute permittivity (F/cm) of a material in this constants mode."""
    if name == "Si":
        return consts.eps_si * consts.eps0
    if name == "SiO2":
        return consts.eps_ox * consts.eps0
    raise RefusalError(f"unknown material {name!r}")


def ni_from_bundle(Nc: float, Nv: float, Eg: float, consts: Constants) -> float:
    """n_i = sqrt(Nc Nv) exp(-Eg / 2 U_T) (cm^-3; Eg in eV)."""
    for v, nm in ((Nc, "Nc"), (Nv, "Nv"), (Eg, "Eg")):
        if not (v > 0 and math.isfinite(v)):
            raise RefusalError(f"{nm} must be positive")
    return math.sqrt(Nc * Nv) * math.exp(-Eg / (2.0 * consts.Vt))


def check_ni_bundle(Nc: float, Nv: float, Eg: float, ni_printed: float, consts: Constants, rtol: float = 0.01) -> float:
    """Refuse a parameter bundle whose Nc, Nv, Eg do not reproduce the n_i printed with it (C-19 rule).

    Returns the computed n_i when consistent; raises ProvenanceError otherwise (Sze 2.8e19/2.65e19/1.12 eV gives
    1.066e10, +10.4 % above the printed 9.65e9: refused).
    """
    ni = ni_from_bundle(Nc, Nv, Eg, consts)
    rel = ni / ni_printed - 1.0
    if abs(rel) > rtol:
        raise ProvenanceError(f"mixed n_i bundle: computed {ni:.4g} vs printed {ni_printed:.4g} ({100 * rel:+.1f} %)")
    return ni
