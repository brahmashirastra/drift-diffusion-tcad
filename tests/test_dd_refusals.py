"""D3 input refusals (class T8; INTERFACE.md sec. 1 errors): unknown contact name, non-finite bias, non-ohmic
contact, oxide edges, models the 1D assembly does not carry yet (field mobility, BGN), Masetti off 300 K."""
import numpy as np
import pytest

from drift_diffusion_tcad.constants import get_constants
from drift_diffusion_tcad.dd import plan_diode, solve_bias_1d
from drift_diffusion_tcad.errors import RefusalError
from drift_diffusion_tcad.mesh.grid1d import Mesh1D
from drift_diffusion_tcad.physics.models import ModelSet
from drift_diffusion_tcad.structure import Contact, Device1D

C = get_constants("codata2022")


def test_unknown_contact_refused():
    with pytest.raises(RefusalError):
        solve_bias_1d(plan_diode(100), {"gate": 0.1}, C)


def test_nonfinite_bias_refused():
    with pytest.raises(RefusalError):
        solve_bias_1d(plan_diode(100), {"anode": float("nan")}, C)


def test_gate_contact_refused():
    d = plan_diode(100)
    d.contacts[0] = Contact("anode", 0, kind="gate", phi_ms=0.0)
    with pytest.raises(RefusalError):
        solve_bias_1d(d, {"anode": 0.1}, C)


def test_oxide_mesh_refused():
    x = np.linspace(0, 1e-4, 11)
    m = Mesh1D(x, np.array(["SiO2"] + ["Si"] * 9, dtype=object))
    d = Device1D(m, 1e17, 0.0, [Contact("a", 0), Contact("b", 10)])
    with pytest.raises(RefusalError):
        solve_bias_1d(d, {"a": 0.0}, C)


@pytest.mark.parametrize("kw", [dict(mobility="klaassen", field_mobility="canali", driving_force="qf"),
                                dict(fermi_dirac=True),
                                dict(bgn="slotboom")])  # slotboom with the 1.0e10 lock: mixed bundle
def test_unsupported_models_refused(kw):
    with pytest.raises(RefusalError):
        solve_bias_1d(plan_diode(100), {"anode": 0.1}, C, models=ModelSet(**kw))


def test_masetti_off_300K_refused():
    with pytest.raises(RefusalError):
        solve_bias_1d(plan_diode(100), {"anode": 0.1}, C.with_T(350.0), models=ModelSet(mobility="masetti"))


def test_schottky_needs_barrier():
    d = plan_diode(100)
    d.contacts[0] = Contact("anode", 0, kind="schottky", barrier=None)
    with pytest.raises(RefusalError):
        solve_bias_1d(d, {"anode": 0.1}, C)


def test_negative_srv_refused():
    d = plan_diode(100)
    d.contacts[1] = Contact("cathode", 99, surface_recomb=-1.0)
    with pytest.raises(RefusalError):
        solve_bias_1d(d, {"anode": 0.1}, C)
