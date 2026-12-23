"""Mobility models vs measured silicon data (tolerance class T11, marker ``measured``: reported, not release-blocking,
until the maintainer decides). Verify-list C6: the temperature gate for any T-dependent mobility is Sproul & Green's D_n(T)
with chi^2/N < 1.

Data:
- Sproul & Green 1991, JAP 70, 846, DOI 10.1063/1.349645, Table I (PDF p5, page read by the models run, transcribed
  to tests/data/measured/sproul1991_tableI.csv): minority-electron diffusivity D_n with printed sigma, 21 cells,
  275-375 K, N_A 1.4e14-3.6e16. mu_n = D_n / (kT/q) with CODATA k, q.
- NBS SP 400-64 Table 10 electron mobility fit mu(rho) for P-doped Si, 300 K, relative standard deviation 14.8 cm^2/Vs
  (coefficients read by the 2026-12-11 run; text-only in the models run), evaluated inside its fitted range.
- Canali 1975 Table I mu_low of high-purity Si at 300, 370, 430 K (dev.canali.tableI.*, VERIFIED).
Expected outcomes (models-report finding 3, mob_vs_measured.out part c, d): Klaassen chi^2/N 0.16, Masetti fails any
temperature sweep (refused off 300 K), Klaassen lattice mobility within +-5 % of Canali.
"""
import csv
from pathlib import Path

import numpy as np
import pytest

from drift_diffusion_tcad.physics import mobility as mob

pytestmark = pytest.mark.measured
DATA = Path(__file__).parent / "data" / "measured"
Q, KB = 1.602176634e-19, 1.380649e-23


def _sproul():
    rows = [r for r in csv.reader(open(DATA / "sproul1991_tableI.csv")) if r and not r[0].startswith("#")]
    head, rows = rows[0], rows[1:]
    col = {k: i for i, k in enumerate(head)}
    get = lambda k: np.array([float(r[col[k]]) for r in rows])  # noqa: E731
    T, NA, D, uD = get("T_K"), get("NA_cm3"), get("Dn_cm2s"), get("u_Dn_cm2s")
    Vt = KB * T / Q
    return T, NA, D / Vt, uD / Vt


def test_sproul_table_complete():
    T, NA, mu, u = _sproul()
    assert len(T) == 21 and set(T) == {275.0, 300.0, 325.0, 350.0, 375.0}
    assert np.all(u > 0) and np.all((NA > 1e14) & (NA < 4e16))


@pytest.mark.parametrize("klaassen_set", ["species", "devsim"])
def test_klaassen_minority_vs_sproul_temperature(klaassen_set):
    T, NA, mu_m, u_m = _sproul()
    mu = np.array([mob.klaassen("n", 1.0, a, 1e3, a, t, klaassen_set=klaassen_set) for a, t in zip(NA, T)])
    z = (mu - mu_m) / u_m
    chi2 = float(np.mean(z ** 2))
    assert chi2 < 1.0, chi2                       # C6 gate
    assert np.all(np.abs(z) <= 2.0)               # T11: every point within 2 sigma
    assert 0.10 < chi2 < 0.25                     # models run: 0.16 (species), 0.17 (DEVSIM set)


def test_masetti_fails_temperature_sweep_and_is_refused():
    T, NA, mu_m, u_m = _sproul()
    at300 = T == 300.0
    mu300 = mob.masetti(NA[at300], "n", "phosphorus")
    assert np.all(np.abs((mu300 - mu_m[at300]) / u_m[at300]) <= 2.0)   # fine at its own 300 K
    mu_fixed = mob.masetti(NA, "n", "phosphorus")                       # held at 300 K values
    assert np.mean(((mu_fixed - mu_m) / u_m) ** 2) > 10.0               # models run: 29.5
    with pytest.raises(Exception):
        mob.masetti(NA[0], "n", "phosphorus", T=275.0)


def test_arora_vs_sproul():
    T, NA, mu_m, u_m = _sproul()
    for variant, hi in (("selberherr", 0.6), ("comsol", 0.5)):             # models run: 0.41, 0.28
        mu = np.array([mob.arora(a, "n", t, variant) for a, t in zip(NA, T)])
        assert np.mean(((mu - mu_m) / u_m) ** 2) < hi


def _nbs_e(rho):
    x = np.log10(rho)
    A = (3.0985, 3.3257, 1.2581, 0.15679)
    B = (1.0485, 0.40020, 0.049883)
    return 10 ** ((A[0] + A[1] * x + A[2] * x ** 2 + A[3] * x ** 3) / (1 + B[0] * x + B[1] * x ** 2 + B[2] * x ** 3))


def test_masetti_phosphorus_vs_nbs_fit():
    rho = np.logspace(np.log10(6e-4), 2, 400)
    mu_e = _nbs_e(rho)
    n = 1 / (Q * rho * mu_e)
    m = mob.masetti(n, "n", "phosphorus")
    rms = float(np.sqrt(np.mean((m - mu_e) ** 2)))
    assert rms / 14.8 < 1.0                       # inside the fit's own scatter (models run: 0.59)
    dev = 100 * (m / mu_e - 1)
    assert np.sqrt(np.mean(dev ** 2)) < 4.0       # models run: 3.4 %


@pytest.mark.parametrize("carrier,T,mu_low", [("n", 300.0, 1450.0), ("n", 370.0, 900.0), ("n", 430.0, 600.0),
                                               ("p", 300.0, 450.0), ("p", 370.0, 305.0), ("p", 430.0, 210.0)])
def test_klaassen_lattice_vs_canali(carrier, T, mu_low):
    if carrier == "n":
        mu = mob.klaassen("n", 1e10, 1.0, 1e10, 1e10, T)
    else:
        mu = mob.klaassen("p", 1.0, 1e10, 1e10, 1e10, T)
    assert abs(mu / mu_low - 1) < 0.05
