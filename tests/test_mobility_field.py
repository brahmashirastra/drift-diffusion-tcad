"""D7 (v1.1) Masetti + Canali field-dependent mobility, parity phase B4 (specs/D7_field_mobility.md; tcad-plan vol1
ch04 tab:dd-mob and sec. dd-devsim; research/1219/guides/D7.md).

SPEC rows (research/1219/tests/SPEC.md, D7 block): test_canali_params_300k (T2), test_canali_velocity (1e-4),
test_canali_zero_field_derivative (T7, Taylor ratio 4 +- 0.1), test_canali_beta_below_one (T8),
test_b4_resistor (1e-10 rel), test_b4_masetti_string (1e-12). test_b4_diode needs the D3 solver (in
tests/test_b4_diode.py once dd lands).

Truth for the uniform bar is analytic: with uniform doping n = N exactly and the SG flux reduces to J = q mu(E) N E
for any mesh (B(-x) - B(x) = x). DEVSIM 2.13.0 reproduces that analytic current to 9.6e-14 (harvest D7-07..D7-12,
guides/devsim_logs/d7_res*.json); the expected currents below are DEVSIM's printed values, devsim_parity constants.
Edge mobilities at the diode junction: harvest D7-14.
"""
import numpy as np
import pytest
from tolerance import assert_rel, assert_T2

from drift_diffusion_tcad.constants import get_constants
from drift_diffusion_tcad.errors import RefusalError
from drift_diffusion_tcad.physics import mobility as mob

PAR = get_constants("devsim_parity")
V = np.array([0.1, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0])
L = 1e-4  # cm, 1 um bar
BAR = {  # DEVSIM 2.13.0, harvest D7-07, D7-08, D7-10, D7-11 (A/cm^2)
    ("n", "eq2"): [11006.515237250831, 44875.2230397279, 71764.55256074815, 101174.86770072639, 116540.9372092687,
                   132041.85958683726, 139712.9195167095],
    ("n", "tableI"): [11275.15468272697, 48625.30768887349, 79866.2480390343, 113673.24256328224, 130363.17021077692,
                      145917.02351921625, 152943.69424207302],
    ("p", "eq2"): [5026.894020800513, 23014.5600450458, 40852.00367030428, 65300.54037293368, 80645.57304703347,
                   98160.79820179689, 107573.2656382828],
    ("p", "tableI"): [5022.795438894499, 22907.332614773168, 40487.70675574267, 64318.27815181098, 79116.95981813186,
                      95862.34556471174, 104799.54466897636],
}
EDGE_MU_7V = {("n", "eq2"): 124.74367813992045, ("n", "tableI"): 136.5568698589957,
              ("p", "eq2"): 96.04755860561184, ("p", "tableI"): 93.57102202587373}


def _bern(x):
    x = np.asarray(x, float)
    out = np.ones_like(x)
    nz = np.abs(x) > 1e-12
    out[nz] = x[nz] / np.expm1(x[nz])
    return out


def _bar_current(carrier, canali_set, field=True, n_nodes=1001):
    """Uniform 1 um bar, uniform mesh, linear psi, n = p = N: SG flux on every edge (A/cm^2, magnitude)."""
    from drift_diffusion_tcad.mesh.grid1d import Mesh1D
    from drift_diffusion_tcad.physics.models import ModelSet
    from drift_diffusion_tcad.structure import Device1D
    N = 1e17
    x = np.linspace(0.0, L, n_nodes)
    mesh = Mesh1D(x)
    dev = Device1D(mesh, Nd=N if carrier == "n" else 0.0, Na=N if carrier == "p" else 0.0)
    models = ModelSet(mobility="masetti", field_mobility="canali" if field else None, canali_set=canali_set)
    Vt = PAR.Vt
    h = np.diff(x)
    out = []
    for v in V:
        psi = v * x / L
        E = -np.diff(psi) / h                      # field on each edge (V/cm)
        with pytest.warns(mob.FieldMobilityWarning) if (field and not mob._warned_field["done"]) else _null():
            mu = mob.mobility(models, dev, PAR, carrier, E_par=E if field else None)
        du = np.diff(psi) / Vt
        if carrier == "n":   # J_n = q mu Vt/h [B(du) n_{i+1} - B(-du) n_i]
            J = PAR.q * mu * Vt / h * (_bern(du) * N - _bern(-du) * N)
        else:                # J_p = q mu Vt/h [B(du) p_i - B(-du) p_{i+1}]
            J = PAR.q * mu * Vt / h * (_bern(du) * N - _bern(-du) * N)
        assert np.max(np.abs(J / J[0] - 1)) < 1e-12   # same current on every edge
        out.append(abs(J[0]))
    return np.array(out)


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_canali_params_300k():
    b, vs = mob.canali_parameters("n", 300.0, "eq2")
    assert_T2(b, "1.1087")
    assert_T2(vs, "1.0035e7")
    b, vs = mob.canali_parameters("p", 300.0, "eq2")
    assert_T2(b, "1.2130")
    assert_T2(vs, "8.3674e6")
    assert mob.canali_parameters("n", 300.0, "tableI") == (1.30, 1.05e7)   # T1 dev.canali.tableI.elec.*
    assert mob.canali_parameters("p", 300.0, "tableI") == (1.21, 8.10e6)   # T1 dev.canali.tableI.holes.*


def test_canali_table_I_other_rows():
    assert mob.canali_parameters("n", 370.0, "tableI") == (1.44, 8.55e6)
    assert mob.canali_parameters("p", 430.0, "tableI") == (1.28, 6.86e6)
    with pytest.raises(RefusalError):
        mob.canali_parameters("n", 320.0, "tableI")
    with pytest.raises(RefusalError):
        mob.canali_parameters("n", 300.0, "eq3")


def test_canali_velocity():
    E = np.array([1e3, 1e4, 3e4, 1e5])
    rows = {  # harvest D7-04 (own calc mobility_ref.py, low-field Masetti P electrons / B holes at 1e17)
        ("n", "eq2"): [687907.2199, 4485284.5442, 7283808.5784, 9116729.5657],
        ("n", "tableI"): [704697.1782, 4991640.5119, 8147698.1414, 9884781.6967],
        ("p", "eq2"): [314180.8792, 2553250.2324, 5040348.317, 7213745.4321],
        ("p", "tableI"): [313924.718, 2530481.6753, 4944809.9901, 7013721.1785],
    }
    for (c, s), ref in rows.items():
        mu0 = mob.masetti(1e17, c, "phosphorus" if c == "n" else "boron")
        assert_rel(mob.drift_velocity(mu0, E, c, canali_set=s), ref, 1e-4, f"{c} {s}")


def test_canali_saturates_and_low_field_limit():
    # independent limits of the form: v -> v_s for E -> inf, mu -> mu_L for E << E_c
    for c in "np":
        b, vs = mob.canali_parameters(c, 300.0, "eq2")
        assert_rel(mob.drift_velocity(500.0, 1e9, c), vs, 1e-3)
        # at E -> 0 the regulariser leaves mu = mu_L (1 + (mu_L E0/v_s)^beta)^(-1/beta): 1.5e-5 below mu_L here
        x = 500.0 * 1.0 / vs
        assert_rel(mob.canali(500.0, 0.0, c), 500.0 * (1 + x ** b) ** (-1 / b), 1e-14)
        assert_rel(mob.canali(500.0, 1e-3, c), 500.0, 1e-4)


def _taylor_ratios(f, df, x0, h0, k=8):
    hs = h0 / 2.0 ** np.arange(k)
    rem = np.array([abs(f(x0 + h) - f(x0) - h * df(x0)) for h in hs])
    return rem[:-1] / rem[1:]


def test_canali_zero_field_derivative():
    mu0 = 721.3140684625712
    for c in "np":
        def f(E, c=c):
            return float(mob.canali(mu0, E, c))

        def df(E, c=c):
            return float(mob.canali_with_derivative(mu0, E, c)[1])

        assert np.isfinite(df(0.0))
        for E0, h0 in ((0.0, 0.05), (2e3, 50.0), (-3e4, 500.0), (1e6, 1e4)):
            r = _taylor_ratios(f, df, E0, h0, k=9)
            assert np.all(np.abs(r[2:7] - 4.0) <= 0.1), (c, E0, r)   # asymptotic halvings


def test_canali_beta_below_one():
    # Electrons at 250 K: beta_n = 2.57e-2 250^0.66 < 1 (below 256.6 K, harvest D7-06). Without the regulariser
    # dmu/dF ~ F^(beta-1) is singular at F = 0; with E0 = 1 V/cm it is finite and E0 = 0 is refused.
    b, _ = mob.canali_parameters("n", 250.0, "eq2")
    assert b < 1.0
    mu, d = mob.canali_with_derivative(1500.0, np.array([0.0, 1e-6, 1.0]), "n", T=250.0)
    assert np.all(np.isfinite(mu)) and np.all(np.isfinite(d)) and d[0] == 0.0
    with pytest.raises(RefusalError):
        mob.canali(1500.0, 0.0, "n", T=250.0, E0=0.0)
    assert 256.0 < (1 / 2.57e-2) ** (1 / 0.66) < 257.0   # beta_n = 1 at 256.6 K


def test_b4_masetti_string():
    # DEVSIM's edge model string at N_e = 1e17 (Donors + Acceptors + 1), harvest D7-02
    assert_rel(mob.masetti(1e17 + 1, "n", "phosphorus"), 721.3140684625712, 1e-12)
    assert_rel(mob.masetti(1e17 + 1, "p", "boron"), 319.0980929489702, 1e-12)


def test_b4_resistor():
    for (c, s), ref in BAR.items():
        assert_rel(_bar_current(c, s), ref, 1e-10, f"bar {c} {s}")


def test_b4_resistor_masetti_only():
    # harvest D7-09, D7-12: Masetti only, J linear in V
    assert_rel(_bar_current("n", "eq2", field=False)[[0, -1]], [11541.025095400033, 807871.7566781561], 1e-12)
    assert_rel(_bar_current("p", "eq2", field=False)[[0, -1]], [5105.569487183127, 357389.8641028416], 1e-12)


def test_b4_edge_mobility_at_7V():
    for (c, s), ref in EDGE_MU_7V.items():
        mu0 = mob.masetti(1e17, c, "phosphorus" if c == "n" else "boron")
        assert_rel(mob.canali(mu0, 7e4, c, canali_set=s), ref, 1e-12, f"{c} {s}")


def test_b4_diode_edge_mobilities():
    # harvest D7-14: DEVSIM 0.1 um diode edges; compensated junction node (total 2e18) gives N_e 1.5e18
    assert_rel(mob.masetti(1.5e18 + 1, "n", "phosphorus"), 231.05921352001002, 1e-12)
    assert_rel(mob.masetti(1.5e18 + 1, "p", "boron"), 137.51877894505762, 1e-12)
    assert_rel(mob.masetti(1e18 + 1, "n", "phosphorus"), 276.9619544707009, 1e-12)
    assert_rel(mob.masetti(1e18 + 1, "p", "boron"), 160.31196708818857, 1e-12)
    # Canali eq2 at the junction edge, E -1.0020868e6 V/cm (8 printed digits -> 1e-7)
    E = -1.0020868e6
    assert_rel(mob.canali(231.05921352001002, E, "n"), 9.74370297126163, 1e-7)
    assert_rel(mob.canali(137.51877894505762, E, "p"), 8.126644469183491, 1e-7)


def test_junction_field_drop_about_10x():
    # verify E4: equilibrium junction field in the parity diode is 3.83e5 V/cm -> Canali eq2 mobility 24 from 231
    mu = mob.canali(231.05921352001002, 3.83e5, "n")
    assert 20.0 < mu < 28.0
    assert 8.0 < 231.05921352001002 / mu < 12.0


def test_field_dispatch_derivative_and_warning():
    from drift_diffusion_tcad.mesh.grid1d import Mesh1D
    from drift_diffusion_tcad.physics.models import ModelSet
    from drift_diffusion_tcad.structure import Device1D
    dev = Device1D(Mesh1D(np.linspace(0, 1e-4, 5)), Nd=1e17, Na=0.0)
    m = ModelSet(field_mobility="canali")
    E = np.array([1e3, -2e4, 5e4, 0.0])
    mob._warned_field["done"] = False
    with pytest.warns(mob.FieldMobilityWarning):
        mu, d = mob.mobility(m, dev, PAR, "n", E_par=E, with_derivative=True)
    mu_ref, d_ref = mob.canali_with_derivative(mob.masetti(1e17, "n", "phosphorus"), E, "n")
    assert_rel(mu, mu_ref, 1e-15)
    assert np.array_equal(d, d_ref)
    mu2, d2 = mob.mobility(ModelSet(), dev, PAR, "n", E_par=E, with_derivative=True)
    assert np.all(d2 == 0) and np.allclose(mu2, mob.masetti(1e17, "n", "phosphorus"))
    with pytest.raises(RefusalError):
        mob.mobility(m, dev, PAR, "n", E_par=np.zeros(5), at="node")
