"""ModelSet (INTERFACE.md sec. 3, d7-models): defaults, validation and provenance (T8 refusals)."""
import pytest

from drift_diffusion_tcad.constants import get_constants
from drift_diffusion_tcad.errors import RefusalError
from drift_diffusion_tcad.physics.models import ModelSet


def test_defaults_match_start_here():
    m = ModelSet()
    assert m.mobility == "masetti" and m.recombination == ("srh",) and not m.auger
    assert m.bgn is None and m.fermi_dirac is False and m.field_mobility is None
    assert m.canali_set == "eq2" and m.driving_force == "efield"
    m.check(get_constants())
    m.check(get_constants("devsim_parity"))


def test_provenance_keys():
    p = ModelSet(mobility="caughey_thomas", auger=True).provenance()
    assert p["mobility_model"] == "caughey_thomas"
    assert p["recombination"] == ["srh", "auger"]


@pytest.mark.parametrize("kw", [dict(mobility="lombardi"), dict(recombination=("trap",)), dict(field_mobility="x"),
                                dict(driving_force="grad"), dict(tau_n=0.0), dict(bgn="delalamo"),
                                dict(lifetime="foo"), dict(lifetime="doping", lifetime_set="nope")])
def test_bad_names_refused(kw):
    with pytest.raises(RefusalError):
        ModelSet(**kw)


def test_300K_fits_refused_at_other_T():
    c350 = get_constants(T=350.0)
    with pytest.raises(RefusalError):
        ModelSet().check(c350)
    with pytest.raises(RefusalError):
        ModelSet(mobility="caughey_thomas").check(c350)
    ModelSet(mobility="klaassen").check(c350)
    ModelSet(mobility="constant").check(c350)
    with pytest.raises(RefusalError):
        ModelSet(mobility="klaassen", field_mobility="canali", canali_set="tableI").check(get_constants(T=320.0))
    ModelSet(mobility="klaassen", field_mobility="canali", canali_set="tableI").check(get_constants(T=370.0))
