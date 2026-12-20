"""Fixed oxide charge Q_f and interface-trap density defaults from the process history (traps-report sec. 3, P2).

The maintainer's decision (Dec 18, DD-17): device oxide charge 1e10 cm^-2 by default with 3e11 cm^-2 as the high
case; DEVICE-START-HERE sec. 4: "From the recipe when the sidecar has it, else 1e10 / 3e11 cm^-2". The recipe rules
are the traps-report table (sec. 3), graded there:

| sidecar `interface` | Q_f default (cm^-2) | high case | source |
| none | 1e10 | 3e11 | Sze p393 (100) (registry ox.charge.Qf.sze.100, VERIFIED); high case the maintainer's pick |
| final inert anneal: T >= 1100 C for >= 1 min, or >= 30 min below | 1e10 (100), 5e10 (111) | 3.3e10 / 1e11 | Sze p393; Plummer p267 (read) |
| last step dry O2 at T (600-1200 C), no inert anneal | Q_f(111) = 10^(12 - (T-600)/600), (100) / 3 | x 2 | Plummer Fig. 6.22 schematic (read, +-2x) |
| wet / steam last, or slow cool in O2 | dry rule with a warning (no sourced number; Deal 1967 not read) | x 2 | gap (DEFERRED) |

Interface traps (D_it at midgap, cm^-2 eV^-1): hydrogen anneal 350-500 C for <= 30 min present -> 1e10 (100),
5e10 (111) (Nicollian p782, read); none -> 3e11 (100) default (Nicollian p782, Plummer Fig. 6.23, read). D_it is
reported in provenance only; the v1.0 solver takes Q_f alone (interface traps are an unowned BOARD item).
Charge sign: Q_f is a positive sheet density (q units) at the Si/SiO2 interface node (Device1D.Qf).
"""
from __future__ import annotations

from ..errors import RefusalError

QF_DEFAULT = 1e10
QF_HIGH = 3e11
DIT_ANNEALED = {"100": 1e10, "111": 5e10}
DIT_UNANNEALED_100 = 3e11
INERT = ("inert", "N2", "Ar")
_SRC_DEFAULT = "maintainer's default, DD-17 (Sze p393 (100), registry ox.charge.Qf.sze.100); high case 3e11 cm^-2"


def _orientation_factor(orient: str) -> float:
    return {"100": 1.0 / 3.0, "111": 1.0}.get(orient, 1.0 / 3.0)


def oxide_charge_defaults(interface: dict | None) -> dict:
    """Return {Qf, Qf_high, Dit_midgap, rule, source, warnings} for a sidecar `interface` block (or None)."""
    out = {"Qf": QF_DEFAULT, "Qf_high": QF_HIGH, "Dit_midgap": None, "rule": "fallback", "source": _SRC_DEFAULT,
           "warnings": []}
    if not interface:
        out["warnings"].append("no interface block in the structure file: Q_f = 1e10 cm^-2 default, 3e11 high case")
        return out
    orient = str(interface.get("orientation", "100"))
    if orient not in ("100", "111"):
        out["warnings"].append(f"orientation ({orient}) has no sourced Q_f rule; using the (100) values")
        orient = "100"
    fa = interface.get("final_anneal") or {}
    amb = fa.get("ambient")
    T, dur = fa.get("T_C"), fa.get("duration_min")
    if T is not None and T + 273.15 >= 1687.0:
        raise RefusalError(f"final anneal at {T} C is at or above the Si melting point")
    if amb in INERT and T is not None and dur is not None and ((T >= 1100 and dur >= 1) or dur >= 30):
        out.update(Qf=1e10 if orient == "100" else 5e10, Qf_high=3.3e10 if orient == "100" else 1e11,
                   rule="inert_anneal", source="Sze p393 (VERIFIED); anneal times Plummer p267 (read)")
    elif amb in ("dry", "wet") and T is not None:
        if not 600.0 <= T <= 1200.0:
            out["warnings"].append(f"last oxidation at {T} C is outside 600-1200 C, the schematic's range; "
                                   "using the fallback 1e10 / 3e11")
        else:
            q111 = 10.0 ** (12.0 - (T - 600.0) / 600.0)
            q = q111 * (1.0 if orient == "111" else _orientation_factor(orient))
            out.update(Qf=q, Qf_high=2.0 * q, rule="dry_O2_fast_pull",
                       source="Plummer Fig. 6.22 schematic of Deal 1967 (read), (100) = (111)/3, +-2x")
            if amb == "wet" or interface.get("cool_ambient") in ("O2", "dry"):
                out["warnings"].append("wet last step or slow cool in O2: no sourced Q_f; dry fast-pull rule used "
                                       "(Deal 1967 not read, DEFERRED)")
    else:
        out["warnings"].append("interface block has no usable final anneal: Q_f fallback 1e10 / 3e11 cm^-2")
    h2 = interface.get("h2_anneal")
    if h2 and 350.0 <= float(h2.get("T_C", 0)) <= 500.0 and float(h2.get("duration_min", 1e9)) <= 30.0:
        out["Dit_midgap"] = DIT_ANNEALED[orient]
        out["Dit_source"] = "Nicollian p782 (read); hydrogen anneal 350-500 C, <= 30 min"
    else:
        out["Dit_midgap"] = DIT_UNANNEALED_100 if orient == "100" else None
        out["Dit_source"] = "no hydrogen anneal: Nicollian p782, Plummer Fig. 6.23 (read), (100) default 3e11"
        if h2:
            out["warnings"].append("h2_anneal outside 350-500 C / <= 30 min: treated as no hydrogen anneal")
    return out
