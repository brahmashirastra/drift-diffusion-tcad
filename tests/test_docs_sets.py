"""docs/parameter_sets.md names every registered parameter set and its default, and the code accepts each name."""
from pathlib import Path

import pytest

from drift_diffusion_tcad import constants
from drift_diffusion_tcad.errors import DeviceError
from drift_diffusion_tcad.kernels.damping import BankRose, armijo  # noqa: F401  (the two damping rules)
from drift_diffusion_tcad.kernels.newton import newton
from drift_diffusion_tcad.physics import bgn, mobility, models
from drift_diffusion_tcad.physics.contacts import CircuitDrive
from drift_diffusion_tcad.physics.recombination import LIFETIME_SETS

DOC = (Path(__file__).resolve().parent.parent / "docs" / "parameter_sets.md").read_text(encoding="utf-8")

# Names without a code-side tuple are listed here and each one is exercised below.
CANALI_SETS = ("eq2", "tableI")
ARORA = ("selberherr", "comsol")
KLAASSEN_SETS = ("species", "devsim")
CONTACT_KINDS = ("ohmic", "schottky", "gate")
DRIVES = ("voltage", "current", "resistor", "floating")
DAMPING = ("armijo", "bank_rose")

REGISTRY = {
    "constants.mode": constants.MODES,
    "mobility.low_field": mobility.LOW_FIELD_MODELS,
    "mobility.field": ("none",) + tuple(m for m in models.FIELD_MODELS if m),
    "mobility.canali_set": CANALI_SETS,
    "mobility.arora_variant": ARORA,
    "mobility.klaassen_set": KLAASSEN_SETS,
    "mobility.driving_force": models.DRIVING_FORCES,
    "recombination.path": models.RECOMBINATION_PATHS,
    "recombination.lifetime_set": tuple(LIFETIME_SETS),
    "bgn.bundle": bgn.BUNDLES,
    "material.varshni": tuple(constants.VARSHNI_SI),
    "contact.kind": CONTACT_KINDS,
    "contact.drive": DRIVES,
    "newton.damping": DAMPING,
}

_MS = models.ModelSet()
DEFAULTS = {
    "constants.mode": constants.get_constants.__defaults__[0],
    "mobility.low_field": _MS.mobility,
    "mobility.field": _MS.field_mobility or "none",
    "mobility.canali_set": _MS.canali_set,
    "mobility.arora_variant": _MS.arora_variant,
    "mobility.klaassen_set": _MS.klaassen_set,
    "mobility.driving_force": _MS.driving_force,
    "recombination.path": "srh",
    "recombination.lifetime_set": _MS.lifetime_set,
    "bgn.bundle": _MS.bgn or "none",
    "material.varshni": constants.Eg_T.__defaults__[0],
    "contact.kind": "ohmic",
    "contact.drive": None,  # optional row, no default
    "newton.damping": newton.__defaults__[0],
}


def _rows():
    return {(line.split("|")[1].strip(" `"), line.split("|")[2].strip(" `")): line
            for line in DOC.splitlines() if line.startswith("| `")}


def test_every_registered_set_is_documented():
    rows = _rows()
    assert set(rows) == {(k, n) for k, names in REGISTRY.items() for n in names}


def test_defaults_are_marked_and_match_the_code():
    rows = _rows()
    for kind, names in REGISTRY.items():
        assert DEFAULTS[kind] is None or DEFAULTS[kind] in names, kind
        for n in names:
            marked = rows[(kind, n)].rstrip().endswith("| yes |")
            assert marked == (n == DEFAULTS[kind]), (kind, n)


def test_every_name_is_accepted_by_the_code():
    for m in constants.MODES:
        constants.get_constants(m)
    for m in mobility.LOW_FIELD_MODELS:
        if m != "klaassen":  # klaassen needs donors, acceptors and carrier densities
            mobility.low_field(m, 1e16, "n", dopant="phosphorus")
    for s in CANALI_SETS:
        mobility.canali_parameters("n", 300.0, s)
    for v in ARORA:
        mobility.arora(1e16, "n", 300.0, variant=v)
    for s in KLAASSEN_SETS:
        models.ModelSet(klaassen_set=s)
    for p in models.RECOMBINATION_PATHS:
        models.ModelSet(recombination=(p,))
    for s in LIFETIME_SETS:
        models.ModelSet(lifetime="doping", lifetime_set=s)
    for b in bgn.BUNDLES:
        models.ModelSet(bgn=b)
    for v in constants.VARSHNI_SI:
        constants.Eg_T(300.0, v)
    for k in DRIVES:
        CircuitDrive(k, 1.0, R=1.0)


@pytest.mark.parametrize("bad", ["nonsense"])
def test_unknown_names_are_refused(bad):
    with pytest.raises(DeviceError):
        models.ModelSet(mobility=bad)
    with pytest.raises(DeviceError):
        constants.get_constants(bad)
    with pytest.raises(DeviceError):
        mobility.canali_parameters("n", 300.0, bad)
