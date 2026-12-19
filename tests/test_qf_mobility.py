"""D7 open question 1: the quasi-Fermi driving force for Canali, as a lagged (Picard) option (research/1219/guides/D7.md
P1, P2 and sec. 8). The plain edge field lowers mobility in built-in junction fields where carriers are not hot
(diode current 7-13 % low); the quasi-Fermi gradient does not, but a full Newton with it diverged in DEVSIM, so it is
coupled as a fixed point: Newton with frozen edge mobilities, then mu = Canali(mu_L, grad phi) from the new state,
until the mobilities change by <= 1e-12. No DEVSIM parity is claimed for this option.

Exact check: on a uniform bar n = N, so grad phi_n = grad psi and the qf option must reproduce the plain-field B4
resistor currents (DEVSIM, harvest D7-07) to 1e-10. Equilibrium check: at 0 V the quasi-Fermi levels are flat, so the
qf mobilities equal the low-field ones up to the E0 = 1 V/cm regulariser (relative (mu_L E0/v_s)^beta / beta < 1e-4),
while the plain field drops the junction-edge mobility about 10x (verify E4).

Finding (not a gate): on the 0.1 um B4 diode the qf option LOWERS the current 62-82 % at 0.4-0.8 V, more than the plain
field (12 %). Cause: at an ideal ohmic contact the minority density is pinned at n0 (100 cm^-3 here), so the minority
velocity J/(q n) near the contact is far above v_s (8e14 cm/s at 0.5 V without saturation); with the quasi-Fermi
gradient as driving force Canali caps it, which acts like a finite surface recombination velocity ~v_s. The result
then depends on the contact model more than on bulk transport; a contact with finite surface recombination velocity
is the consistent pairing. Only the direction (qf current <= low-field current) is asserted.
"""
import json
from pathlib import Path

import numpy as np
import pytest
from tolerance import assert_rel

from drift_diffusion_tcad.constants import get_constants
from drift_diffusion_tcad.dd.solve import sweep
from drift_diffusion_tcad.mesh.grid1d import Mesh1D
from drift_diffusion_tcad.physics.models import ModelSet
from drift_diffusion_tcad.structure import Contact, Device1D

PAR = get_constants("devsim_parity")
DATA = Path(__file__).parent / "data" / "devsim"


def test_qf_bar_equals_plain_field_bar():
    x = np.linspace(0.0, 1e-4, 201)
    dev = Device1D(Mesh1D(x), Nd=1e17, Na=0.0, contacts=[Contact("a", 0), Contact("b", 200)])
    m = ModelSet(mobility="masetti", field_mobility="canali", driving_force="qf", tau_n=1e-8, tau_p=1e-8)
    res = sweep(dev, "a", [0.1, 1.0, 3.0], PAR, models=m, step=0.25)
    J = np.array([abs(r.current["a"]) for r in res])
    assert_rel(J, [11006.515237250831, 71764.55256074815, 116540.9372092687], 1e-10, "qf bar vs DEVSIM plain field")


def _b4_device():
    fx = json.loads((DATA / "b4_diode_masetti_eq2.json").read_text())
    x = np.asarray(fx["x"], float)
    dev = Device1D(Mesh1D(x), Nd=np.where(x >= 0.5e-5, 1e18, 0.0), Na=np.where(x <= 0.5e-5, 1e18, 0.0),
                   contacts=[Contact("top", 0), Contact("bot", len(x) - 1)])
    return fx, dev


def test_qf_equilibrium_mobility_is_low_field():
    from drift_diffusion_tcad.dd.solve import build_system, equilibrium_state
    _, dev = _b4_device()
    m = ModelSet(mobility="masetti", field_mobility="canali", driving_force="qf", tau_n=1e-8, tau_p=1e-8)
    system, _ = build_system(dev, PAR, m)
    u, n, p = equilibrium_state(system)
    system.freeze_qf_mobility(u, n, p)
    assert np.max(np.abs(system.mu_n / system.mu_n0 - 1)) < 1e-4
    assert np.max(np.abs(system.mu_p / system.mu_p0 - 1)) < 1e-4
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        se, _ = build_system(dev, PAR, ModelSet(mobility="masetti", field_mobility="canali", tau_n=1e-8, tau_p=1e-8))
    m_e = se.edge_mobility(u, n, p)
    assert np.min(m_e["mu_n"] / se.mu_n0) < 0.15          # plain field: ~10x drop at the junction edge


def test_qf_diode_current_direction():
    fx, dev = _b4_device()
    m = ModelSet(mobility="masetti", field_mobility="canali", driving_force="qf", tau_n=1e-8, tau_p=1e-8)
    res = sweep(dev, "top", [0.4, 0.5], PAR, models=m)
    ref = {r[0]: r[1] for r in fx["rows"]}
    for r in res:
        assert 0.0 < r.current["top"] <= ref[r.bias["top"]] * (1 + 1e-9)    # Canali only lowers mobility


def test_qf_with_klaassen_refused():
    from drift_diffusion_tcad.errors import RefusalError
    x = np.linspace(0.0, 1e-4, 11)
    dev = Device1D(Mesh1D(x), Nd=1e17, Na=0.0, contacts=[Contact("a", 0), Contact("b", 10)])
    with pytest.raises(RefusalError):
        sweep(dev, "a", [0.1], PAR, models=ModelSet(mobility="klaassen", field_mobility="canali", driving_force="qf"))
