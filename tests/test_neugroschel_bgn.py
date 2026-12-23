"""Heavily doped measured diodes as the band-gap narrowing test (v1.1; data-report F3; tolerance class T11, marker
``measured``: failing rows are reported, not release-blocking, until the maintainer decides).

Data (tests/data/measured/): Neugroschel & Lindholm 1979, NASA NTRS 19800011329 (no DOI), Table 2.4 (PDF p32: area,
emitter doping 3e19-2.1e20, junction depth 0.15-0.32 um, base 2e17, diffusion length L_n 62-76 um) and Tables 2.5a-d
(PDF pp35-36: 25 ideal saturation-current points J_QNO, 322-359 K); page images read by the data run (2026-12-19).

Model (no fitting): n+p diode, box emitter to x_j, uniform p base 2e17, 300 um long base (L_n << W), ohmic contacts,
Klaassen mobility (T-dependent; phosphorus donor row), SRH with tau = L_n^2 / D_n from the measured L_n and Klaassen's
minority D_n, Dziewior Auger, n_i = 1.0e10 lock carried to T with Misiakos' shape (physics.bgn.constants_at_T).
J0 = |J(0.4 V)| / (exp(V/U_T) - 1).

T11 band: one combined sigma in log space from Sproul's largest one-sigma on n_i^2 (23 %, verify-report s.7, page read)
and the base minority mobility (+-30 %, data-report F3 assumption): sigma_log = sqrt(0.23^2 + 0.30^2) = 0.378, so
2 sigma is a factor 2.13 either way. Claims tested: without narrowing every point is far below the band (v1.0
physics cannot reproduce heavily doped diodes, data-report F3: 8-24 % in DEVSIM); with Klaassen's bundle every point
moves toward the measurement and the median lies inside the band. Per-point results are printed (-s) as the report.
"""
import csv
import math
from pathlib import Path

import numpy as np
import pytest

from drift_diffusion_tcad.constants import get_constants
from drift_diffusion_tcad.dd.solve import sweep
from drift_diffusion_tcad.mesh.grid1d import Mesh1D
from drift_diffusion_tcad.physics import mobility as mob
from drift_diffusion_tcad.physics.bgn import constants_at_T
from drift_diffusion_tcad.physics.models import ModelSet
from drift_diffusion_tcad.structure import Contact, Device1D

pytestmark = [pytest.mark.measured, pytest.mark.medium]
DATA = Path(__file__).parent / "data" / "measured"
BAND = math.exp(2 * math.hypot(0.23, 0.30))   # 2.13


def _read(name):
    return list(csv.DictReader(line for line in open(DATA / name) if not line.startswith("#")))


def _mesh(xj, W=300e-4):
    x = list(np.linspace(0.0, xj, int(round(xj / 1e-7)) + 1))
    h = 1e-7
    while x[-1] < W:
        h = min(h * 1.04, 5e-5)
        x.append(min(x[-1] + h, W))
    if x[-1] - x[-2] < 0.5 * h:
        x.pop(-2)
    return np.array(x)


def _j0(dev_row, T, bgn, V=0.4):
    NE, NB = float(dev_row["N_emitter_cm3"]), float(dev_row["N_base_cm3"])
    xj, Ln = float(dev_row["xj_um"]) * 1e-4, float(dev_row["Ln_um"]) * 1e-4
    x = _mesh(xj)
    dev = Device1D(Mesh1D(x), Nd=np.where(x <= xj, NE, 0.0), Na=NB,
                   contacts=[Contact("emitter", 0), Contact("base", len(x) - 1)])
    c = constants_at_T(get_constants("codata2022", T=T))
    tau = Ln ** 2 / (mob.klaassen("n", 1.0, NB, 1e3, NB, T) * c.Vt)
    m = ModelSet(mobility="klaassen", tau_n=tau, tau_p=tau, auger=True, bgn=bgn)
    r = sweep(dev, "emitter", [-V], c, models=m)[-1]
    return abs(r.current["emitter"]) / math.expm1(V / c.Vt)


@pytest.fixture(scope="module")
def results():
    devs = {r["device"]: r for r in _read("neugroschel1979_table2_4.csv")}
    out = []
    for p in _read("neugroschel1979_table2_5.csv"):
        T, Jm = float(p["T_K"]), float(p["J_QNO_Acm2"])
        d = devs[p["device"]]
        out.append((p["device"], T, Jm, _j0(d, T, None) / Jm, _j0(d, T, "klaassen") / Jm))
    print("\ndevice  T_K   J_meas    pred/meas no BGN   pred/meas Klaassen BGN   inside x2.13 band")
    for name, T, Jm, r0, r1 in out:
        print(f"{name:7s} {T:5.1f} {Jm:9.3g}   {r0:8.3f}           {r1:8.3f}               {1 / BAND <= r1 <= BAND}")
    return out


def test_table_complete(results):
    assert len(results) == 25 and {r[0] for r in results} == {"UF2-2", "UF3-2", "UF8-2", "UF12-2"}


def test_v10_physics_far_below_measurement(results):
    r0 = np.array([r[3] for r in results])
    assert np.all(r0 < 1 / BAND)          # every point outside the band without narrowing


def test_klaassen_bundle_moves_every_point_toward_measurement(results):
    r0 = np.array([r[3] for r in results])
    r1 = np.array([r[4] for r in results])
    assert np.all(np.abs(np.log(r1)) < np.abs(np.log(r0)))
    assert 1 / BAND <= float(np.median(r1)) <= BAND
