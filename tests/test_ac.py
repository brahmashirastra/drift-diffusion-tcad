"""D8 small-signal AC (v1.1), tcad-plan vol1 ch04 sec. dd-ac; spec research/1219/guides/D8.md and cv-report.md.

SPEC rows (research/1219/tests/SPEC.md, D8 table): test_ac_low_frequency_limit (1e-3), test_ac_vs_devsim_ssac (1e-4,
plan B5), test_ac_vs_depletion (5e-5 at 0-0.4 V), test_ac_row_column_sums (1e-10 of |Y11| at V >= 0.2 V),
test_c16_capacitance (1e-4, both contact cells).
Gates proposed by the guides and kept here (verify list D6-D9): MOS AC limits (cv-report s3.2, T6 1e-5), Brews HF values
(verify s16), raw-row failure in inversion (T8), DEVSIM MOS AC parity (cv-report finding 4), LF-to-HF window
(finding 6), passivity and series resistance on the C-16 diode (D8.md T3, T5), Berman-Kerr measured curve and blind
doping (cv-report finding 7-8, T11).
Classes: T2 quoted digits, T6 identity, T8 direction, T11 measured (tests/tolerance.py).
"""
import json
import math
from pathlib import Path

import numpy as np
import pytest
from ac_cases import devsim_mos, long_diode, mos, ssac_diode
from tolerance import assert_rel

from drift_diffusion_tcad.ac.small_signal import admittance, gate_charge_response, hf_capacitance, linearize
from drift_diffusion_tcad.ac.steady import dc_state, equilibrium_state
from drift_diffusion_tcad.constants import check_mode
from drift_diffusion_tcad.errors import RefusalError
from drift_diffusion_tcad.mesh.grid1d import Mesh1D
from drift_diffusion_tcad.structure import Contact, Device1D

DATA = Path(__file__).resolve().parent / "data"
MU, TAU = (400.0, 200.0), (1e-5, 1e-5)   # constant mobilities and lifetimes for the MOS stacks (cv-report s1 row 6)


def devsim_1d_nodes(lines):
    """DEVSIM create_1d_mesh node rule for lines [(pos, ps), ...]: from each line, spacing ps_a grows geometrically
    with r = 1 + (ps_b - ps_a)/(L - ps_b) while x + h < b; the last cell is the remainder. Checked node for node
    against DEVSIM 2.13.0 (257 nodes ssac_diode, 51169 and 5119 nodes C-16; max |dx| 9e-16 cm)."""
    xs = [lines[0][0]]
    for (a, pa), (b, pb) in zip(lines[:-1], lines[1:]):
        r = 1.0 + (pb - pa) / ((b - a) - pb)
        x, h = a, pa
        while x + h < b:
            x += h
            xs.append(x)
            h *= r
        xs.append(b)
    return np.array(xs)


@pytest.fixture(scope="module")
def ssac():
    dev, c, fx = ssac_diode()
    check_mode(fx["constants_mode"], c)
    out, start = {}, None
    for V in fx["bias"]:
        start = dc_state(dev, {"top": V}, c, start=start)
        st, pn, pp, _ = start
        out[V] = (st, pn, pp, admittance(linearize(dev, st, c, phi_n=pn, phi_p=pp), [1.0, 0.0]))
    return dev, c, fx, out


# ------------------------------------------------------------------------------------------------ SPEC D8 rows
def test_ac_vs_devsim_ssac(ssac):
    """B5: shipped ssac_diode.py device on DEVSIM's own nodes, 1 Hz. Measured agreement 1e-12 (dev log)."""
    dev, c, fx, out = ssac
    C = [out[V][3].C[("top", "top")][0] for V in fx["bias"]]
    assert_rel(C, fx["C_F_cm2"], 1e-4, "C vs DEVSIM")


def test_ac_vs_depletion(ssac):
    """Abrupt junction with the -2U_T Debye-tail term (Sze-Ng eq. 25, 27; C-25): C = sqrt(q eps N_eff / 2(V_bi - V -
    2U_T)), N_eff = N_A N_D/(N_A + N_D). Within 5e-5 at 0-0.4 V (DEVSIM 1.3e-5 to 1.6e-5; 0.5 V adds diffusion C)."""
    dev, c, fx, out = ssac
    Vt, Neff = c.Vt, 1e18 * 1e18 / 2e18
    Vbi = Vt * math.log(1e18 * 1e18 / c.ni ** 2)
    for V in (0.0, 0.1, 0.2, 0.3, 0.4):
        Cf = math.sqrt(c.q * c.eps_si_abs * Neff / (2 * (Vbi - V - 2 * Vt)))
        assert_rel(out[V][3].C[("top", "top")][0], Cf, 5e-5, f"V={V}")


def test_ac_low_frequency_limit(ssac):
    """C(f -> 0) (exact first-order term) equals dQ/dV from two dc solves (1 mV). Q is the charge delivered through
    the top contact: holes in the free nodes plus the Gauss charge eps E on the contact edge (the field there moves
    with V in this 0.1 um device; without it the difference is 1.75e-3 at 0 V). Measured 1.5e-7 (0 V), 5e-7 (0.4 V)."""
    dev, c, fx, out = ssac
    vol, h = dev.mesh.vol, dev.mesh.h
    for V in (0.0, 0.2, 0.4):
        Q = []
        for dv in (-1e-3, 1e-3):
            st = dc_state(dev, {"top": V + dv}, c)[0]
            Q.append(c.q * np.sum(vol[1:-1] * st.p[1:-1]) + c.eps_si_abs * (st.psi[0] - st.psi[1]) / h[0])
        C_fd = (Q[1] - Q[0]) / 2e-3
        C0 = out[V][3].C[("top", "top")][1]
        assert_rel(C0, C_fd, 1e-3, f"V={V}")
        assert_rel(C0, out[V][3].C[("top", "top")][0], 1e-6, f"C(0) vs C(1 Hz), V={V}")


def test_ac_row_column_sums(ssac):
    """Laux: zero row sums (KCL) and column sums (common-mode drive), minority-current extraction.
    <= 1e-10 of |Y11| at V >= 0.2 V (measured 9e-13 to 3e-18)."""
    dev, c, fx, out = ssac
    for V in (0.2, 0.3, 0.4, 0.5):
        Y = out[V][3].Y
        y11 = abs(Y[("top", "top")][0])
        rows = [abs(Y[("top", d)][0] + Y[("bot", d)][0]) for d in ("top", "bot")]
        cols = [abs(Y[(k, "top")][0] + Y[(k, "bot")][0]) for k in ("top", "bot")]
        assert max(rows + cols) <= 1e-10 * y11, (V, rows, cols, y11)


C16_DEVSIM = {  # DEVSIM 2.13.0 C11 at 1 Hz on its own meshes (research/1219/guides/devsim_logs/d8_c16_*.json)
    (1e-6, 0.0): 2.0875568319959747e-07, (1e-6, -1.0): 1.4374577050899023e-07,
    (1e-8, 0.0): 2.0875576035103433e-07, (1e-8, -1.0): 1.437457946671905e-07,
}


def c16_devsim_device(psc):
    """guides/scripts/d8_devsim_ac.py mesh and doping: lines (0, psc), (10 um, 1 nm), (20 um, psc); DEVSIM step(0) = 1,
    so the junction node is p-type (N_A 1e18, N_D 0); devsim_parity constants, tau 1e-5."""
    from drift_diffusion_tcad.constants import get_constants
    x = devsim_1d_nodes([(0.0, psc), (1e-3, 1e-7), (2e-3, psc)])
    N = x.size
    dev = Device1D(Mesh1D(x), np.where(x > 1e-3, 1e18, 0.0), np.where(x <= 1e-3, 1e18, 0.0),
                   [Contact("top", 0, "ohmic"), Contact("bot", N - 1, "ohmic")])
    return dev, get_constants("devsim_parity")


@pytest.mark.parametrize("psc,V", [(1e-6, 0.0), (1e-6, -1.0), (1e-8, 0.0),
                                   pytest.param(1e-8, -1.0, marks=pytest.mark.slow)])
def test_c16_capacitance(psc, V):
    """C-16 case: 20 um diode, 1 Hz. C11 equals DEVSIM on DEVSIM's node set for 10 nm and 0.1 nm contact cells
    (1e-4; measured 2e-10) and the quoted 2.0876e-7 / 1.4375e-7 (1e-4)."""
    dev, c = c16_devsim_device(psc)
    st, pn, pp, _ = dc_state(dev, {"top": V}, c)
    r = admittance(linearize(dev, st, c, phi_n=pn, phi_p=pp), [1.0])
    C = r.C[("top", "top")][0]
    assert_rel(C, C16_DEVSIM[(psc, V)], 1e-4, "vs DEVSIM")
    assert_rel(C, {0.0: 2.0876e-7, -1.0: 1.4375e-7}[V], 1e-4, "vs quoted")


# ------------------------------------------------------------------------------------------------ C-16 physics
@pytest.fixture(scope="module")
def c16_runs():
    dev, c = long_diode(1e-6)
    out = {}
    for V in (0.0, -1.0):
        st, pn, pp, _ = dc_state(dev, {"top": V}, c)
        out[V] = admittance(linearize(dev, st, c, phi_n=pn, phi_p=pp), [1.0, 1e3, 1e6])
    return dev, c, out


def test_ac_sign_reverse_bias(c16_runs):
    """T5 / P3: reverse-biased junction has C > 0 and G >= -(extraction error) at every frequency."""
    dev, c, out = c16_runs
    r = out[-1.0]
    assert np.all(r.C[("top", "top")] > 0)
    assert np.all(r.G[("top", "top")] >= -r.extraction_error[("top", "top")])


def test_c16_passive(c16_runs):
    """C-16 verdict test (D8.md s8): G11 >= -(extraction error estimate) at 1 Hz, 1 kHz, 1 MHz, 0 and -1 V. DEVSIM's
    contact-edge read gives -3.2e-6 (10 nm cells) to -2.0e-3 S/cm^2 (0.1 nm) here; the minority-current read is
    positive (measured +4.4e-10 at 0 V, 1 Hz)."""
    dev, c, out = c16_runs
    for V, r in out.items():
        G = r.G[("top", "top")]
        assert np.all(G >= -r.extraction_error[("top", "top")]), (V, G)
        assert np.all(G > 0), (V, G)


def test_c16_series_resistance_1MHz(c16_runs):
    """At 1 MHz the conductance is the neutral-region series resistance: G = (w C)^2 R with R = rho_p (L_p - x_p) +
    rho_n (L_n - x_n), rho = 1/(q mu N), x = W/2 with W = eps/C (own derivation; D8.md T3 hand estimate 8e-5).
    Within 1 % (measured 0.0 % at 0 V, 0.3 % at -1 V; DEVSIM's contact-edge value is 4 % and 16 % low)."""
    dev, c, out = c16_runs
    for V, r in out.items():
        C, G = r.C[("top", "top")][2], r.G[("top", "top")][2]
        xd = c.eps_si_abs / C / 2
        R = (10e-4 - xd) / (c.q * c.mu_p * 1e18) + (10e-4 - xd) / (c.q * c.mu_n * 1e18)
        assert_rel(G, (2 * math.pi * 1e6 * C) ** 2 * R, 1e-2, f"V={V}")


# ------------------------------------------------------------------------------------------------ MOS (F12 stack)
@pytest.fixture(scope="module")
def f12():
    """p 1e17, 10 nm oxide, codata constants, eps 11.7/3.9, phi_ms 0, first silicon cell 0.05 nm, 1 um to the body."""
    dev, c, psib, Cox = mos()
    rows = {}
    for VG in (-1.0, 0.0, 0.3, 0.6, 0.9, 1.3150, 1.5, 2.0, 3.0, 4.0):
        st, phi = equilibrium_state(dev, c, {"gate": VG})
        m = linearize(dev, st, c, phi_n=0.0, phi_p=0.0, mobility=MU, lifetime=TAU)
        rows[VG] = (st, m)
    return dev, c, psib, Cox, rows


def test_mos_ac_limits(f12):
    """cv-report s3.2 gate T3, corrected: AC at 1e-8 Hz equals the quasi-static LF capacitance within 1e-5 at every V_G
    including inversion (measured 1.2e-10), and AC at 100 kHz equals Brews' HF within 1e-8 (measured 6e-10). The
    cv-report's "10 Hz = Brews within 1e-5 at every V_G" fails near the onset of inversion: there the transition is not
    complete at 10 Hz (9.1e-5 at 1.05 V; found in the D2 workstream, confirmed here), so 10 Hz is gated only in strong
    inversion (V_G >= 1.2 V, measured <= 1.9e-6)."""
    dev, c, psib, Cox, rows = f12
    extra = {}
    for VG in np.round(np.arange(0.8, 1.45, 0.05), 2):
        st, _ = equilibrium_state(dev, c, {"gate": float(VG)})
        extra[float(VG)] = linearize(dev, st, c, phi_n=0.0, phi_p=0.0, mobility=MU, lifetime=TAU)
    models = {VG: m for VG, (st, m) in rows.items()}
    models.update(extra)
    for VG, m in models.items():
        dQ = gate_charge_response(m, [1e-8, 1e5, 10.0, 0.0])
        lf, br = hf_capacitance(m, "lf"), hf_capacitance(m, "brews")
        assert_rel(dQ[0].real, lf, 1e-5, f"LF V_G={VG}")
        assert_rel(dQ[1].real, br, 1e-8, f"HF 100 kHz V_G={VG}")
        assert_rel(dQ[3].real, lf, 1e-8, f"f=0 V_G={VG}")
        if VG >= 1.2:
            assert_rel(dQ[2].real, br, 1e-5, f"HF 10 Hz V_G={VG}")


def test_mos_lf_curve_values(f12):
    """Same LF values as D5 (SPEC test_lf_curve, D5-04): 0.94660 ... 0.97315 at V_G -1 ... 3 V, 5e-4 abs."""
    dev, c, psib, Cox, rows = f12
    exp = {-1.0: 0.94660, 0.0: 0.69884, 0.3: 0.44823, 0.6: 0.32881, 0.9: 0.27157, 1.3150: 0.36624, 1.5: 0.79279,
           2.0: 0.93948, 3.0: 0.97315}
    for VG, e in exp.items():
        C = gate_charge_response(rows[VG][1], [1e-8])[0].real / Cox
        assert abs(C - e) <= 5e-4, (VG, C, e)


def test_mos_hf_brews_values(f12):
    """Verify list D1/D2 (s16): Brews HF 0.2270 C_ox within 1 % at psi_s = 2 phi_F (V_G 1.3150 V), 0.2186 in deep
    inversion (3 V) within 1e-3 rel (mesh: 0.1 %). Frozen-electron 0.22700 and 0.21558 (D5-04, D5-06) as the check
    that the HF definitions are the ones named. The AC solve at 1 kHz equals Brews, not frozen."""
    dev, c, psib, Cox, rows = f12
    st, m = rows[1.3150]
    phiF = c.Vt * math.log(1e17 / c.ni)
    assert abs(st.psi[40] - psib - 2 * phiF) < 1e-3
    assert_rel(hf_capacitance(m, "brews") / Cox, 0.2270, 1e-2, "Brews at 2 phi_F")
    assert_rel(hf_capacitance(rows[3.0][1], "brews") / Cox, 0.2186, 1e-3, "Brews deep inversion")
    assert_rel(hf_capacitance(m, "frozen") / Cox, 0.22700, 1e-3, "frozen at V_T")
    assert_rel(hf_capacitance(rows[3.0][1], "frozen") / Cox, 0.21558, 1e-3, "frozen at 3 V")
    hf = gate_charge_response(rows[3.0][1], [1e3])[0].real
    assert abs(hf / hf_capacitance(rows[3.0][1], "brews") - 1) < 1e-6
    assert abs(hf / hf_capacitance(rows[3.0][1], "frozen") - 1) > 1e-2


def test_mos_transition_window(f12):
    """cv-report finding 6: on this stack (tau 1e-5 s, 1 um to the body) C falls from LF to HF between 1e-4 and 1e-2 Hz;
    LF holds below 1e-6 Hz and HF above 1 Hz (1e-3 rel), at V_G 2 and 3 V."""
    dev, c, psib, Cox, rows = f12
    for VG in (2.0, 3.0):
        m = rows[VG][1]
        dQ = gate_charge_response(m, [1e-6, 1e-4, 1e-2, 1.0]).real
        lf, hf = hf_capacitance(m, "lf"), hf_capacitance(m, "brews")
        assert_rel(dQ[0], lf, 1e-3, "1e-6 Hz")
        assert_rel(dQ[3], hf, 1e-3, "1 Hz")
        assert dQ[1] > hf + 0.8 * (lf - hf) and dQ[2] < hf + 0.1 * (lf - hf), dQ / Cox


def test_raw_rows_fail_in_inversion(f12):
    """T8 (cv-report finding 2): without running balances the inversion layer gets a spurious minority supply; at
    1 Hz the capacitance stays at the LF value instead of falling to Brews' HF (measured: 0.9395 vs 0.2187 C_ox at
    V_G 2 V). This test fails if the running-balance formulation is ever dropped silently."""
    dev, c, psib, Cox, rows = f12
    st, good = rows[2.0]
    raw = linearize(dev, st, c, phi_n=0.0, phi_p=0.0, mobility=MU, lifetime=TAU, cumulative=())
    hf = hf_capacitance(good, "brews")
    assert_rel(gate_charge_response(good, [1.0])[0].real, hf, 1e-3, "running balance")
    assert gate_charge_response(raw, [1.0])[0].real > 2 * hf


@pytest.mark.medium
def test_mos_devsim_ac_parity():
    """cv-report finding 4: own AC vs DEVSIM 2.13.0 drift-diffusion MOS AC on the same mesh and parity constants.
    Depletion and accumulation (V_G <= 0.4 V, DEVSIM's LF still clean): every frequency within 1e-8 (measured 1.1e-9).
    Strong inversion: only DEVSIM's HF (1 MHz) is a usable reference (its LF there is noise, finding 1): within 1e-6
    (measured 5.1e-7)."""
    dev, c, psib, fx = devsim_mos()
    check_mode(fx["constants_mode"], c)
    VG, f, Cd = np.array(fx["VG_devsim"]), np.array(fx["f_Hz"]), np.array(fx["C_F_cm2"])
    for i, v in enumerate(VG):
        if not (v <= 0.4 or v >= 0.7):
            continue
        st, _ = equilibrium_state(dev, c, {"gate": v - psib})
        m = linearize(dev, st, c, phi_n=0.0, phi_p=0.0)
        own = gate_charge_response(m, f if v <= 0.4 else f[-1:]).real
        ref = Cd[i] if v <= 0.4 else Cd[i, -1:]
        assert_rel(own, ref, 1e-8 if v <= 0.4 else 1e-6, f"VG={v}")


# ------------------------------------------------------------------------------------------------ measured
def _bk_curve(vlist, ND=4.55e15, tox=None):
    """Berman-Kerr stack: n (100), N_D 4.55e15, printed C_ox 6.5e-8 F/cm^2 (t_ox from it), codata, 100 kHz AC."""
    from drift_diffusion_tcad.constants import get_constants
    c = get_constants("codata2022")
    tox = tox or c.eps_ox_abs / 6.5e-8
    dev, c, psib, Cox = mos(NA=0.0, ND=ND, tox=tox, L_si=4e-4, h_if=1e-9, consts=c)
    out, psi = [], None
    for v in vlist:
        st, _ = equilibrium_state(dev, c, {"gate": v}, psi0=psi)
        psi = st.psi
        m = linearize(dev, st, c, phi_n=0.0, phi_p=0.0, mobility=MU, lifetime=TAU)
        out.append(gate_charge_response(m, [1e5])[0].real)
    return np.array(out), Cox


@pytest.fixture(scope="module")
def bk():
    d = np.loadtxt(DATA / "berman_kerr_fig4_27.csv", delimiter=",", comments="#", skiprows=4)
    area = math.pi * (521e-4 / 2) ** 2
    vfine = np.linspace(-6, 6, 241)
    C, Cox = _bk_curve(vfine)
    return d[:, 0], d[:, 1] * 1e-12, area, vfine, C, Cox


@pytest.mark.measured
@pytest.mark.medium
def test_berman_kerr_ac(bk):
    """Berman & Kerr 1974, 100 kHz (Nicollian & Brews Fig. 4.27, nicollian1982 p178-179 read in the C-V run). One fitted
    flatband shift, then |C_model - C_meas| <= 3 % of C_ox at every digitised point (cv-report finding 7: 0.53 % with
    the printed C_ox). C_min within 3 % of the measured 36.2-36.6 pF plateau."""
    Vm, Cm, area, vfine, C, Cox = bk
    best = min((np.max(np.abs(np.interp(Vm - vfb, vfine, C * area) - Cm)) / (Cox * area), vfb)
                for vfb in np.linspace(-0.8, 0.2, 1001))
    assert best[0] <= 0.03, best
    assert abs(np.interp(-4.0, vfine, C * area) * 1e12 / 36.4 - 1) <= 0.03


@pytest.mark.measured
@pytest.mark.medium
def test_berman_kerr_blind_doping(bk):
    """Blind N_D (cv-report finding 8): 1/C^2 slope of the measured curve over 45-95 pF, bias-corrected with the same
    extraction on the model curve, within 2 % of the printed slope value 4.60e15 (nicollian1982 p179)."""
    from drift_diffusion_tcad.constants import get_constants
    c = get_constants("codata2022")
    Vm, Cm, area, vfine, C, Cox = bk
    sel = (Cm > 45e-12) & (Cm < 95e-12)
    slope = np.polyfit(Vm[sel], (area / Cm[sel]) ** 2, 1)[0]
    ND_blind = 2 / (c.q * c.eps_si_abs * abs(slope))
    vfb = min((np.max(np.abs(np.interp(Vm - v, vfine, C * area) - Cm)), v) for v in np.linspace(-0.8, 0.2, 1001))[1]
    Cmod = np.interp(Vm[sel] - vfb, vfine, C * area)
    slope_m = np.polyfit(Vm[sel], (area / Cmod) ** 2, 1)[0]
    ND_m = 2 / (c.q * c.eps_si_abs * abs(slope_m))
    assert_rel(4.55e15 * ND_blind / ND_m, 4.60e15, 0.02, "blind N_D")


# ------------------------------------------------------------------------------------------------ refusals
def test_ac_refusals(ssac):
    """T8: negative or non-finite frequency, unsupported contact kind, unknown HF mode."""
    dev, c, fx, out = ssac
    st, pn, pp, r = out[0.0]
    m = linearize(dev, st, c, phi_n=pn, phi_p=pp)
    for bad in (-1.0, float("nan"), float("inf")):
        with pytest.raises(RefusalError):
            admittance(m, [bad])
    cts = [Contact("top", 0, "schottky", barrier=0.8), Contact("bot", dev.mesh.n_nodes - 1)]
    d2 = Device1D(dev.mesh, dev.Nd, dev.Na, cts)
    with pytest.raises(RefusalError):
        linearize(d2, st, c, phi_n=pn, phi_p=pp)
    dm, cm, _, _ = mos()
    stm, _ = equilibrium_state(dm, cm, {"gate": 1.0})
    with pytest.raises(RefusalError):
        hf_capacitance(linearize(dm, stm, cm, phi_n=0.0, phi_p=0.0, mobility=MU), "delta")


def test_fixture_files_present():
    for f in ("ac_ssac_diode.json", "ac_mos.json"):
        d = json.load(open(DATA / "devsim" / f))
        assert d["constants_mode"] == "devsim_parity"


# ------------------------------------------------------------------------------------------------ cross-module checks
def test_ac_on_dd_solver_state():
    """The production dc solver (dd.solve_bias_1d, D3) feeds the AC solve through the INTERFACE entry point ac_solve:
    B5 capacitance within 1e-4 of DEVSIM (measured 1.2e-12), and the AC module's own dc_state equals D3's psi to
    1e-12 V (measured 1e-16 V)."""
    from drift_diffusion_tcad.ac.small_signal import ac_solve
    from drift_diffusion_tcad.dd import solve_bias_1d
    dev, c, fx = ssac_diode()
    g = None
    for V, ref in zip(fx["bias"], fx["C_F_cm2"]):
        g = solve_bias_1d(dev, {"top": V}, c, guess=g)
        a = ac_solve(g, dev, c, freqs=[1.0])
        assert_rel(a.C[("top", "top")][0], ref, 1e-4, f"V={V}")
        st = dc_state(dev, {"top": V}, c)[0]
        assert np.max(np.abs(st.psi - g.state.psi)) <= 1e-12


def test_mos_ac_matches_d5():
    """mos_ac_cv (full AC at D5's equilibrium states) equals D5's quasi-static C_lf at f = 0 and 1e-8 Hz and D5's Brews
    C_hf at 1 kHz within 1e-8 (measured 3e-10 and 3e-10), F12 stack."""
    from drift_diffusion_tcad.ac.mos_ac import mos_ac_cv
    from drift_diffusion_tcad.constants import get_constants
    from drift_diffusion_tcad.mos.analytic import MOSStack
    from drift_diffusion_tcad.mos.quasi_static import mos_cv
    c, st = get_constants("codata2022"), MOSStack()
    V = [-1.0, 0.0, 0.6, 1.315, 2.0, 3.0]
    cv = mos_cv(st, V, c)
    ac = mos_ac_cv(st, V, c, [0.0, 1e-8, 1e3], mobility=MU, lifetime=TAU)
    assert cv.hf_mode == "brews"
    assert_rel(ac.C[:, 0], cv.C_lf, 1e-8, "f=0")
    assert_rel(ac.C[:, 1], cv.C_lf, 1e-8, "1e-8 Hz")
    assert_rel(ac.C[:, 2], cv.C_hf, 1e-8, "1 kHz")


def _p_plus_n_diode():
    """Long-base p+-n diode for the diffusion-admittance gate (guides/D8.md T4): p+ 1e20 over 300 um (3 L_n, electron
    injection about 0.1 %), n 1e17 over 600 um (8.3 L_p = 72 um), tau 1e-5 s, devsim_parity constants (mu 400/200);
    1 nm at the junction, cells <= 0.5 um from 20 um before to 150 um after it, 2 um at the contacts."""
    from ac_cases import graded

    from drift_diffusion_tcad.constants import get_constants
    Lp_reg, Ln_reg = 300e-4, 600e-4
    x = np.concatenate([graded(0, Lp_reg, 2e-4, 1e-7, 1.05), graded(Lp_reg, Lp_reg + Ln_reg, 1e-7, 2e-4, 1.05)[1:]])
    out = [x[0]]
    for a, b in zip(x[:-1], x[1:]):
        if b > Lp_reg - 20e-4 and a < Lp_reg + 150e-4 and b - a > 0.5e-4:
            out += list(np.linspace(a, b, int(math.ceil((b - a) / 0.5e-4)) + 1)[1:])
        else:
            out.append(b)
    x = np.array(out)
    N = x.size
    j = int(np.argmin(np.abs(x - Lp_reg)))
    dev = Device1D(Mesh1D(x), np.where(np.arange(N) > j, 1e17, 0.0), np.where(np.arange(N) <= j, 1e20, 0.0),
                   [Contact("top", 0, "ohmic"), Contact("bot", N - 1, "ohmic")])
    return dev, get_constants("devsim_parity"), Lp_reg, Ln_reg


def test_ac_diffusion_admittance():
    """T4 (guides/D8.md): the only gate on the j w M terms of the continuity rows. Long-base p+-n diode at 0.6 V:
    Y_D = G_0 sqrt(1 + j w tau_p), Pierret 1996 eq. (7.28)-(7.29a) (pierret1996_partial p86, page image read
    in the D8 build). After removing the neutral-region series resistance (Z - R, R = sum L/(q mu N)), G(w) - G(0)
    equals G(0) [Re sqrt(1 + j w tau) - 1] within 2 % for w tau 0.1 ... 100 (measured -0.6 % flat: the
    non-diffusion part of G(0), recombination in the depletion region and the finite n region)."""
    dev, c, Lp_reg, Ln_reg = _p_plus_n_diode()
    st, pn, pp, _ = dc_state(dev, {"top": 0.6}, c)
    tau = 1e-5
    wt = np.array([0.1, 1.0, 10.0, 100.0])
    r = admittance(linearize(dev, st, c, phi_n=pn, phi_p=pp), np.concatenate([[0.0], wt / tau / (2 * math.pi)]))
    Y = r.Y[("top", "top")].copy()
    Y[0] = r.G[("top", "top")][0]
    R = Ln_reg / (c.q * c.mu_n * 1e17) + Lp_reg / (c.q * c.mu_p * 1e20)
    Yi = 1.0 / (1.0 / Y - R)
    G0 = Yi[0].real
    assert_rel(Yi[1:].real - G0, G0 * (np.sqrt(1 + 1j * wt).real - 1), 0.02, "diffusion conductance")


def test_junction_capacitance_helper():
    """INTERFACE junction_capacitance(device, consts, V): same numbers as the explicit path (B5 values, 1e-4)."""
    from drift_diffusion_tcad.ac.small_signal import junction_capacitance
    dev, c, fx = ssac_diode()
    C, G = junction_capacitance(dev, c, fx["bias"])
    assert_rel(C, fx["C_F_cm2"], 1e-4, "junction_capacitance")
    assert np.all(np.diff(G) > 0)



# ------------------------------------------------------------------------------------------------ interface traps
def _trap_case(VG, spec, **trap_kw):
    from drift_diffusion_tcad.ac.small_signal import InterfaceTraps
    from drift_diffusion_tcad.constants import get_constants
    from drift_diffusion_tcad.mos.analytic import MOSStack
    from drift_diffusion_tcad.mos.quasi_static import MOSCapacitor1D
    from drift_diffusion_tcad.structure import State1D
    c = get_constants("codata2022")
    cap = MOSCapacitor1D(MOSStack(Dit=spec), c)
    cap.solve(0.0)
    for vv in np.linspace(0.0, VG, 15)[1:]:
        cap.solve(vv)
    n, p = cap._carriers(cap.psi)
    si = cap.Vsi > 0
    dev = Device1D(cap.mesh, 0.0, np.where(si, 1e17, 0.0), [Contact("gate", 0, "gate"), Contact("body", cap.N - 1)])
    st = State1D(cap.psi, n, p)
    tr = InterfaceTraps.from_spectrum(cap.iif, spec, **trap_kw)
    mt = linearize(dev, st, c, phi_n=0.0, phi_p=0.0, mobility=MU, lifetime=TAU, traps=tr)
    m0 = linearize(dev, st, c, phi_n=0.0, phi_p=0.0, mobility=MU, lifetime=TAU)
    return c, cap, tr, mt, m0, p[cap.iif]


@pytest.mark.parametrize("VG", [0.3, 0.6])
def test_trap_single_level_conductance(VG):
    """Single-level interface trap in depletion (p 1e17 F12 stack, one level at E_i - 0.10 eV, 1e10 cm^-2):
    the trap branch Y_it = Y_s - Y_s(no traps), Y_s = 1/(1/Y - 1/(j w C_ox)), follows Nicollian & Brews eq. (5.7a,b):
    G_P/w = C_T w tau/(1 + (w tau)^2), C_P - C_D = C_T/(1 + (w tau)^2), C_T = q N_T f0 (1 - f0)/U_T,
    tau = (1 - f0)/(c_p p_s) for majority holes (N&B p183 writes the n-type form f0/(c_n n_s); nicollian1982 p195-196
    page images read in the D8 build). Within 1 % for w tau 0.1 ... 10 (measured 8e-4 G, 1.7e-3 C at 0.6 V)."""
    from drift_diffusion_tcad.mos.oxide_charge import TrapSpectrum
    spec = TrapSpectrum([-0.10], [1e10], [1.0])
    c, cap, tr, mt, m0, ps = _trap_case(VG, spec)
    f0 = mt.trap_f[0]
    CT = c.q * 1e10 * f0 * (1 - f0) / c.Vt
    tau = (1 - f0) / (tr.sigma_p * tr.v_th * ps)
    assert_rel(mt.trap_tau[0], tau, 1e-2, "tau")
    wt = np.array([0.1, 0.3, 1.0, 3.0, 10.0])
    w = wt / tau
    f = w / (2 * math.pi)
    Y = 1j * w * gate_charge_response(mt, f)
    Y0 = 1j * w * gate_charge_response(m0, f)
    Yit = 1 / (1 / Y - 1 / (1j * w * cap.Cox)) - 1 / (1 / Y0 - 1 / (1j * w * cap.Cox))
    assert_rel(Yit.real / w, CT * wt / (1 + wt ** 2), 1e-2, "G_P/w")
    assert_rel(Yit.imag / w, CT / (1 + wt ** 2), 1e-2, "C_P - C_D")


@pytest.mark.parametrize("VG", [0.3, 0.6, 1.0, 1.5, 2.0])
def test_trap_limits_match_d5(VG):
    """With interface traps (D5 TrapSpectrum, uniform 1e11 cm^-2 eV^-1 over the gap, 20 levels), the AC at f = 0 equals
    D5's quasi-static C_lf with traps following (1e-8; measured 5e-12 after computing the fast carrier's capture term
    through the rate equation), and with slow traps (sigma 1e-22 cm^2, so every level is frozen at 10 MHz) the AC at
    10 MHz equals D5's Brews HF with traps frozen (1e-6), in depletion and inversion. With the default cross sections
    the band-edge levels still respond at 10 MHz (tau down to 1e-11 s), which is physics, not a test failure."""
    from drift_diffusion_tcad.mos.oxide_charge import dit_const
    spec = dit_const(1e11, n_levels=20)
    c, cap, tr, mt, m0, ps = _trap_case(VG, spec)
    assert_rel(gate_charge_response(mt, [0.0])[0].real, cap.capacitance("lf"), 1e-8, "LF with traps")
    c, cap, tr, mt, m0, ps = _trap_case(VG, spec, sigma_n=1e-22, sigma_p=1e-22)
    assert np.min(mt.trap_tau) * 2 * math.pi * 1e7 > 100
    assert_rel(gate_charge_response(mt, [1e7])[0].real, cap.capacitance("brews"), 1e-6, "HF traps frozen")


def test_mos_ac_cv_with_dit():
    """mos_ac_cv on a stack with D_it (uniform 1e11 cm^-2 eV^-1): f = 0 equals D5 mos_cv C_lf (traps follow) to 1e-8."""
    from drift_diffusion_tcad.ac.mos_ac import mos_ac_cv
    from drift_diffusion_tcad.constants import get_constants
    from drift_diffusion_tcad.mos.analytic import MOSStack
    from drift_diffusion_tcad.mos.oxide_charge import dit_const
    from drift_diffusion_tcad.mos.quasi_static import mos_cv
    c, st = get_constants("codata2022"), MOSStack(Dit=dit_const(1e11, n_levels=20))
    V = [-0.5, 0.3, 0.8, 1.5]
    assert_rel(mos_ac_cv(st, V, c, [0.0], mobility=MU, lifetime=TAU).C[:, 0], mos_cv(st, V, c).C_lf, 1e-8, "Dit LF")


def test_ac_default_models_codata():
    """ac_solve(models=None) in codata2022 resolves the models as the dc solver does (ModelSet(): Masetti, named
    dopants; requested by D4). Plan diode (1e16/1e17, 4 um): G at f = 0 equals dI/dV from two D3 dc solves
    (0.1 mV; a 1 mV step alone gives the 2.5e-4 central-difference error) within 1e-4 at 0.3 and 0.5 V, and C is the
    same at 1 Hz and f = 0 (1e-6)."""
    from drift_diffusion_tcad.ac.small_signal import ac_solve
    from drift_diffusion_tcad.constants import get_constants
    from drift_diffusion_tcad.dd import solve_bias_1d
    from drift_diffusion_tcad.dd.devices import plan_diode
    c = get_constants("codata2022")
    dev = plan_diode()
    a_ = dev.contacts[0].name
    for V in (0.3, 0.5):
        r = solve_bias_1d(dev, {a_: V}, c)
        cur = [solve_bias_1d(dev, {a_: V + d}, c, guess=r).current[a_] for d in (-1e-4, 1e-4)]
        ac = ac_solve(r, dev, c, freqs=[0.0, 1.0])
        assert_rel(ac.G[(a_, a_)][0], (cur[1] - cur[0]) / 2e-4, 1e-4, f"G V={V}")
        assert_rel(ac.C[(a_, a_)][1], ac.C[(a_, a_)][0], 1e-6, f"C V={V}")
