"""ModelSet: the physical-model choices of one run (INTERFACE.md sec. 3, d7-models). Defaults follow
DEVICE-START-HERE sec. 4: Masetti v1.0 mobility with dopants named, SRH on, Auger off, BGN off, Boltzmann.

Validation happens at construction (names) and in ``check(consts)`` (temperature range of 300 K fits, matched
band-gap-narrowing bundle). Solvers call ``check`` once per run and copy ``provenance()`` into the result.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

from ..errors import RefusalError
from . import bgn as _bgn
from .mobility import LOW_FIELD_MODELS, canali_parameters
from .recombination import AUGER_DZIEWIOR, LIFETIME_SETS

RECOMBINATION_PATHS = ("srh", "auger", "radiative")
FIELD_MODELS = (None, "canali")
DRIVING_FORCES = ("efield", "qf")


@dataclass(frozen=True)
class ModelSet:
    mobility: str = "masetti"
    recombination: tuple = ("srh",)
    tau_n: float | None = None          # s; None -> consts.tau_n (parity 1e-5) else DEVSIM 1e-5
    tau_p: float | None = None
    auger: bool = False
    field_mobility: str | None = None   # None | "canali" (D7, v1.1)
    bgn: str | None = None              # None | "klaassen" | "slotboom"
    fermi_dirac: bool = False
    # extras (defaults never change a v1.0 result)
    lifetime: str = "constant"          # "constant" | "doping" (tau0/(1+N/N_ref))
    lifetime_set: str = "selberherr3"
    radiative: bool = False
    auger_Cn: float = AUGER_DZIEWIOR["Cn"]
    auger_Cp: float = AUGER_DZIEWIOR["Cp"]
    mu_n: float | None = None           # constant-mobility override (cm^2/Vs)
    mu_p: float | None = None
    canali_set: str = "eq2"             # C-40d default
    driving_force: str = "efield"       # plan default; "qf" only lagged, no DEVSIM parity claim (D7 guide P2)
    field_E0: float = 1.0               # V/cm regulariser
    arora_variant: str = "selberherr"
    klaassen_set: str = "species"

    def __post_init__(self):
        if self.mobility not in LOW_FIELD_MODELS:
            raise RefusalError(f"unknown mobility model {self.mobility!r}; one of {LOW_FIELD_MODELS}")
        rec = tuple(self.recombination or ())
        object.__setattr__(self, "recombination", rec)
        for r in rec:
            if r not in RECOMBINATION_PATHS:
                raise RefusalError(f"unknown recombination path {r!r}; one of {RECOMBINATION_PATHS}")
        if self.field_mobility not in FIELD_MODELS:
            raise RefusalError(f"unknown field mobility {self.field_mobility!r}; None or 'canali'")
        if self.driving_force not in DRIVING_FORCES:
            raise RefusalError(f"unknown driving force {self.driving_force!r}; one of {DRIVING_FORCES}")
        if self.lifetime not in ("constant", "doping"):
            raise RefusalError("lifetime must be 'constant' or 'doping'")
        if self.lifetime == "doping" and self.lifetime_set not in LIFETIME_SETS:
            raise RefusalError(f"unknown lifetime set {self.lifetime_set!r}")
        for name in ("tau_n", "tau_p", "mu_n", "mu_p"):
            v = getattr(self, name)
            if v is not None and not (v > 0):
                raise RefusalError(f"{name} must be positive")
        if self.bgn not in (None, "none") + _bgn.BUNDLES[1:]:
            raise RefusalError(f"unknown band-gap narrowing set {self.bgn!r}; None, 'klaassen' or 'slotboom'")
        if self.fermi_dirac and self.bgn not in (None, "none"):
            from ..errors import ProvenanceError
            raise ProvenanceError("apparent band-gap narrowing is refused with Fermi-Dirac statistics")

    @property
    def has_auger(self) -> bool:
        return self.auger or "auger" in self.recombination

    def check(self, consts) -> None:
        """Refuse model choices that do not fit this run's constants (T for 300 K fits, matched BGN bundle)."""
        if self.mobility in ("masetti", "caughey_thomas") and abs(consts.T - 300.0) > 1e-9:
            raise RefusalError(f"{self.mobility} is a 300 K fit; T = {consts.T} K refused (choose 'klaassen')")
        if self.field_mobility == "canali":
            canali_parameters("n", consts.T, self.canali_set)
            canali_parameters("p", consts.T, self.canali_set)
        _bgn.check_bundle(consts, self.bgn, self.fermi_dirac)

    def provenance(self) -> dict:
        d = asdict(self)
        d["mobility_model"] = self.mobility
        d["recombination"] = list(self.recombination) + (["auger"] if self.auger and "auger" not in
                                                           self.recombination else [])
        return d
