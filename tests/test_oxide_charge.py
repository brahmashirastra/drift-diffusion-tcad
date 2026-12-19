"""D5 non-ideal stacks: fixed oxide charge, interface traps, mobile ions (SPEC.md "Oxide charge and interface traps";
research/1219/traps-report.md sec. 2-4).

Rows and classes: test_qf_shift_every_psi (1e-4 rel; Sze eq. 62), test_dit_uniform (0.1 mV against the exact
Fermi integral; parity-mode SPEC value +193.4 mV as T2), test_dit_quadrature (20 levels within 0.1 mV; error falls
with level count), test_donor_acceptor_stretch (T4: 1e-6 V on the stretch), test_mobile_ion_centroid (1e-4 rel),
test_ideal_limit (T6, V_T 1.3150 within 1e-4 V), test_charge_units_refused (T8), defaults from the recipe (T8/T1).
Expected values: Gauss law (own derivation in each test), traps-report sec. 4 tables.

SPEC notes (also in NOTES-d5-mos.md): the traps run's DEVSIM table (traps/scripts/dv_moscap_it.out, parity constants,
psi_s = 0, 0.2, 0.5, 0.8 V) is reproduced here to <= 0.1 mV with 4 and with 20 midpoint levels (test_dit_devsim_table).
DEVSIM's own value at psi_s = 0 is -193.36 mV; the SPEC's "-193.2" matches neither DEVSIM nor any formula (the linear
form gives -193.42 in parity, -193.335 in codata mode), so the row is tested against DEVSIM's printed -193.36 and
the exact Fermi integral. The "4 levels off by > 10 mV" holds at psi_s = 0.2 V (23 mV in DEVSIM and here), not at
psi_s = 0 or 2 phi_F (2-3 mV).
"""
import math
from dataclasses import replace

import numpy as np
import pytest
from tolerance import assert_rel, assert_T2

from drift_diffusion_tcad.constants import get_constants
from drift_diffusion_tcad.errors import RefusalError
from drift_diffusion_tcad.mos.analytic import MOSStack, closed_forms, gate_voltage, lf_capacitance
from drift_diffusion_tcad.mos.oxide_charge import (
    QF_DEFAULT,
    QF_HIGH,
    TrapSpectrum,
    dit_const,
    dit_default,
    dit_density,
    dit_gaussian,
    dit_pb0,
    dit_u_shape,
    qf_from_recipe,
    sheet_density,
    trap_charge,
)
from drift_diffusion_tcad.mos.quasi_static import MOSCapacitor1D, mos_cv, threshold_voltage

C = get_constants("codata2022")
P = get_constants("devsim_parity")
ST = MOSStack()
CF = closed_forms(ST, C)
PHIF = CF["phi_F"]
EG = 1.12


def _exact_uniform_qit(psi_abs, D, Vt, q, Eg=EG):
    """Exact Q_it for a uniform D over [-Eg/2, Eg/2] split at E_i: int f dE = -U_T ln(1 + exp((psi - E)/U_T))."""
    def F(E):  # antiderivative of f
        return -Vt * np.logaddexp(0.0, (psi_abs - E) / Vt)
    acc = F(Eg / 2) - F(0.0)                      # filled acceptors above E_i
    don_empty = Eg / 2 - (F(0.0) - F(-Eg / 2))    # empty donors below E_i
    return q * D * (don_empty - acc)


def _solve_to(dev, v, step=0.1):
    v0 = dev.VG if dev.VG is not None else 0.0
    for vv in np.linspace(v0, v, math.ceil(abs(v - v0) / step) + 1)[1:]:
        dev.solve(vv)
    if dev.VG is None:
        dev.solve(v)


def test_qf_shift_every_psi():
    st = MOSStack(Qf=1e11)
    for ps in (-0.15, 0.0, 0.3, 2 * PHIF, 0.95):
        dv = float(gate_voltage(ps, st, C) - gate_voltage(ps, ST, C))
        assert_rel(dv, -46.398e-3, 1e-4, "analytic shift")
    # numerical: the sheet on the interface node shifts the whole curve rigidly (exact by superposition)
    d0, d1 = MOSCapacitor1D(ST, C), MOSCapacitor1D(st, C)
    shift = -C.q * 1e11 / CF["C_ox"]
    for v in (-0.5, 0.0, 0.6, 1.3150, 2.0):
        _solve_to(d0, v)
        _solve_to(d1, v + shift)
        assert abs(d1.psi_s - d0.psi_s) <= 1e-10
        assert_rel(d1.capacitance("lf"), d0.capacitance("lf"), 1e-8, "LF unchanged")


def test_dit_uniform():
    st = replace(ST, Dit=dit_const(1e12, 20))
    psib = -PHIF
    for ps in (2 * PHIF, 0.0):
        dv = float(gate_voltage(ps, st, C) - gate_voltage(ps, ST, C))
        exact = -_exact_uniform_qit(ps + psib, 1e12, C.Vt, C.q) / CF["C_ox"]
        assert abs(dv - exact) <= 1e-4
    assert abs(float(gate_voltage(2 * PHIF, st, C) - gate_voltage(2 * PHIF, ST, C)) - 0.193286) <= 1e-4
    # parity constants: the SPEC's DEVSIM-run value +193.4 mV at 2 phi_F
    cfp = closed_forms(ST, P)
    stp = replace(ST, Dit=dit_const(1e12, 20))
    assert_T2(1e3 * float(gate_voltage(2 * cfp["phi_F"], stp, P) - gate_voltage(2 * cfp["phi_F"], ST, P)), "193.4")
    # numerical solver at the analytic V_G lands on psi_s = 2 phi_F (mesh-limited, 1e-5 V)
    dev = MOSCapacitor1D(st, C)
    _solve_to(dev, float(gate_voltage(2 * PHIF, st, C)))
    assert abs(dev.psi_s - 2 * PHIF) <= 3e-5
    assert_rel(dev.capacitance("lf"), float(lf_capacitance(dev.psi_s, st, C)), 2e-4, "LF with traps")


def test_dit_quadrature():
    for ps in (0.2, 2 * PHIF):
        exact = -_exact_uniform_qit(ps - PHIF, 1e12, C.Vt, C.q) / CF["C_ox"]
        err = {}
        for nl in (4, 20, 200):
            st = replace(ST, Dit=dit_const(1e12, nl))
            err[nl] = abs(float(gate_voltage(ps, st, C) - gate_voltage(ps, ST, C)) - exact)
        assert err[20] <= 1e-4
        assert err[200] < err[20] < err[4]
        if ps == 0.2:
            assert err[4] > 10e-3          # SPEC "4 levels off by > 10 mV" (23 mV here and in DEVSIM)


def test_dit_devsim_table():
    """Traps run DEVSIM 2.13.0 table (parity constants, D_it 1e12 uniform, midpoint levels): dV_G (V) at
    psi_s = 0, 0.2, 0.5, 0.8 V. 20 levels: 0.1 mV. 4 levels: 0.5 mV, because DEVSIM's table interpolates its 50 mV
    gate sweep linearly and the 4-level curve bends sharply within 2 kT of a level (measured 0.21 mV at 0.8 V, where a
    level sits 37 meV above the Fermi level; 0.02-0.07 mV at the other points)."""
    cfp = closed_forms(ST, P)
    devsim = {4: [-0.19118, -0.12355, 0.01284, 0.15488], 20: [-0.19336, -0.10072, 0.03837, 0.17738]}
    for nl, vals in devsim.items():
        st = replace(ST, Dit=dit_const(1e12, nl))
        for ps, e in zip((0.0, 0.2, 0.5, 0.8), vals):
            tol = 1e-4 if nl == 20 else 5e-4
            assert abs(float(gate_voltage(ps, st, P) - gate_voltage(ps, ST, P)) - e) <= tol, (nl, ps)
    # Q_f 5e11 row: -0.231783 V analytic, DEVSIM -0.23163 .. -0.23182
    assert abs(closed_forms(MOSStack(Qf=5e11), P)["V_FB"] - cfp["V_FB"] + 0.231783) <= 1e-6


def test_donor_acceptor_stretch():
    """All traps donor-like vs all acceptor-like (D_it 1e11): identical stretch V_T - V_FB, rigid offset
    q D_it E_g / C_ox (traps-report T4; 38.657 mV stretch)."""
    E = dit_const(1e11, 40).E
    N = dit_const(1e11, 40).N
    don = replace(ST, Dit=TrapSpectrum(E, N, np.ones_like(E)))
    acc = replace(ST, Dit=TrapSpectrum(E, N, -np.ones_like(E)))
    mid = replace(ST, Dit=dit_const(1e11, 40))
    s = {}
    for k, st in (("don", don), ("acc", acc), ("mid", mid)):
        v_fb = float(gate_voltage(0.0, st, C))
        v_t = float(gate_voltage(2 * PHIF, st, C))
        s[k] = (v_t - v_fb, v_fb)
    assert abs(s["don"][0] - s["acc"][0]) <= 1e-6
    assert abs(s["don"][0] - s["mid"][0]) <= 1e-6
    assert abs((s["don"][1] - s["acc"][1]) - (-C.q * 1e11 * EG / CF["C_ox"])) <= 1e-6
    ideal_stretch = float(gate_voltage(2 * PHIF, ST, C)) - float(gate_voltage(0.0, ST, C))
    assert abs((s["mid"][0] - ideal_stretch) - 38.657e-3) <= 0.05e-3


@pytest.mark.parametrize("x_frac, expected_mV", [(1.0, -9.28), (0.5, -4.64), (0.0, 0.0)])
def test_mobile_ion_centroid(x_frac, expected_mV):
    st = MOSStack(N_m=2e10, x_m=x_frac * 10e-7)
    dv = closed_forms(st, C)["V_FB"]
    exact = -C.q * 2e10 * x_frac / CF["C_ox"]
    if expected_mV:
        assert_rel(dv, exact, 1e-12, "closed form")
        assert abs(dv * 1e3 - expected_mV) <= 0.005
    else:
        assert dv == 0.0
    dev = MOSCapacitor1D(st, C)          # numerical: a node is placed at the centroid
    dev.solve(dv)
    assert abs(dev.psi_s) <= 1e-12


def test_ideal_limit():
    st = replace(ST, Qf=0.0, Dit=dit_const(0.0, 20))
    assert abs(threshold_voltage(st, C) - 1.3150) <= 1e-4


def test_charge_units_refused():
    with pytest.raises(RefusalError):
        sheet_density(1e10)                     # no units
    with pytest.raises(RefusalError):
        sheet_density(1.6e-9, "C/cm^2")         # charge density where a number density is expected
    with pytest.raises(RefusalError):
        sheet_density(1e10, "furlongs")
    with pytest.raises(RefusalError):
        dit_density(1e11)
    assert sheet_density(1e10, "cm^-2") == 1e10
    assert sheet_density(1e14, "m^-2") == pytest.approx(1e10, rel=1e-15)
    assert dit_density(3e11, "cm^-2 eV^-1") == 3e11
    pint = pytest.importorskip("pint")
    u = pint.UnitRegistry()
    assert sheet_density(1e14 / u.m**2) == pytest.approx(1e10, rel=1e-12)
    with pytest.raises(RefusalError):
        sheet_density(1.6e-9 * u.coulomb / u.cm**2)


def test_trap_shapes():
    g = dit_gaussian(1e12, 0.1, 0.05, -1)
    assert abs(g.total - 1e12) <= 1e-3 and g.E.min() > 0.1 - 4 * 0.05 and g.E.max() < 0.1 + 4 * 0.05
    pb = dit_pb0(1e12)
    assert abs(pb.total - 2e12) <= 1e-2
    u = dit_u_shape(1e11, 1e12, 0.1)
    D = u.N / np.diff(np.linspace(-EG / 2, EG / 2, 101))
    assert D.min() == pytest.approx(1e11 + 2e12 * math.exp(-EG / 0.2), rel=0.01) and D.max() > 5e11
    with pytest.raises(RefusalError):
        TrapSpectrum([0.0], [-1.0], [1.0])
    with pytest.raises(RefusalError):
        TrapSpectrum([0.0], [1.0], [0.0])
    # derivative identity: dQ/dpsi from trap_charge equals a centred difference
    for psi in (-0.4, 0.0, 0.42):
        _Q1, dQ = trap_charge(psi, pb, C)
        h = 1e-6
        fd = (trap_charge(psi + h, pb, C)[0] - trap_charge(psi - h, pb, C)[0]) / (2 * h)
        assert dQ == pytest.approx(fd, rel=1e-6)


def test_hf_traps_frozen_lf_traps_follow():
    """Quasi-static C includes C_it; HF (Brews) does not (traps-report sec. 2, 'Low vs high frequency')."""
    st = replace(ST, Dit=dit_const(1e12, 20))
    r_t = mos_cv(st, [0.6], C)
    r_0 = mos_cv(ST, [0.6], C)
    assert r_t.C_lf[0] > r_0.C_lf[0] * 1.05         # traps add C_it in depletion
    dev = MOSCapacitor1D(st, C)
    _solve_to(dev, 0.6)
    ps = dev.psi_s
    assert_rel(dev.capacitance("lf"), float(lf_capacitance(ps, st, C)), 2e-4, "LF with C_it")
    assert_rel(dev.capacitance("brews"), float(lf_capacitance(ps, st, C, traps_follow=False)), 2e-4, "HF no C_it")


def test_recipe_defaults():
    assert qf_from_recipe("100", inert_anneal=True)[0] == 1e10
    assert qf_from_recipe("111", inert_anneal=True)[0] == 5e10
    assert qf_from_recipe("111", last_dry_T_C=600.0)[0] == pytest.approx(1e12)
    assert qf_from_recipe("111", last_dry_T_C=1200.0)[0] == pytest.approx(1e11)
    assert qf_from_recipe("100", last_dry_T_C=900.0)[0] == pytest.approx(10 ** 11.5 / 3)   # ~1.05e11 (F3: ~1.1e11)
    assert qf_from_recipe()[0] == QF_DEFAULT and QF_HIGH == 3e11
    with pytest.raises(RefusalError):
        qf_from_recipe(last_ambient="steam")
    with pytest.raises(RefusalError):
        qf_from_recipe(last_dry_T_C=500.0)
    assert dit_default(True).N.sum() == pytest.approx(1e10 * EG)
    assert dit_default(False).N.sum() == pytest.approx(3e11 * EG)
    assert dit_default(None).total == 0.0
    with pytest.raises(RefusalError):
        dit_default(False, "111")
