"""Views of the live page (site/): each function takes plain control values and returns one JSON-ready dictionary of
curves, points and tables (format: `viewkit`). No plotting library, so the page needs numpy and scipy only; the
notebook keeps the figures of `interactive`. Meshes and settings are those of `interactive` (DD-23), and
tests/test_views.py holds the two modules to the same values.

    from drift_diffusion_tcad import views
    views.mos_capacitor(sub_type="n", n_sub_cm3=4.55e15, t_ox_nm=53.268, v_fb=-0.3535, vg_v=-0.5)["result"]
"""
from __future__ import annotations

import functools
import json
import math
from dataclasses import replace
from importlib import resources

import numpy as np

from . import viewkit as vk
from .constants import get_constants
from .errors import DeviceError
from .interactive import (
    CANALI_SETS,
    CAP_NODES,
    CARRIERS,
    DIODE_NODES,
    DONORS,
    EG_SI,
    MOBILITY_MODELS,
    MODE,
    MOS_N_OX,
    MOS_N_SI,
    SUB_TYPES,
    _diode_k,
    _diode_length,
    _diode_model,
    _mos_stack,
)

view = vk.make_view(DeviceError, ValueError, KeyError, TypeError, ArithmeticError)
DATASETS = ("cv", "cells-300K", "cells-T", "heavy")
DEVSIM_WORST = (("Current, 20 cases", "9.4 × 10⁻¹³"), ("Junction capacitance", "1.1 × 10⁻¹²"), ("2D potential", "2.1 × 10⁻¹⁴ V"))
BERMAN = "Data: Berman and Kerr 1974, digitised from Nicollian and Brews 1982, Fig. 4.27."
BIAS, DENSITY, ENERGY = "Voltage (V)", "Density (cm⁻³)", "Energy (eV)"


@functools.lru_cache(maxsize=1)
def measured() -> dict:
    """data/measured_comparison.json (written by scripts/make_measured_reference.py)."""
    return json.loads((resources.files(__package__) / "data" / "measured_comparison.json").read_text(encoding="utf-8"))


def _up(v):
    """The next round number above v, for a linear axis that starts at zero."""
    e = 10.0 ** math.floor(math.log10(v))
    return next(k * e for k in (1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10) if k * e >= v * 0.9999)


def _log(lo, hi, most=1e-30):
    return 10.0 ** math.floor(math.log10(max(lo, most))), 10.0 ** math.ceil(math.log10(hi))


# -------------------------------------------------------------------------------------------------- MOS capacitor
@functools.lru_cache(maxsize=32)
def _cv(tox, ns, sub, vfb, span):
    from .mos.quasi_static import mos_cv

    c = get_constants(MODE)
    stack, _ = _mos_stack(tox, ns, sub, c)
    stack = replace(stack, phi_ms=vfb)
    v = np.linspace(-span, span, 101)
    pts = np.array([p[0] for p in measured()["cv"]["points"]])
    r = mos_cv(stack, np.unique(np.r_[v, pts]), c, n_si=MOS_N_SI, n_ox=MOS_N_OX)
    return stack, r


def _is_1974(sub, ns, tox, vfb):
    d = measured()["cv"]
    return sub == "n" and abs(ns / d["n_sub_cm3"] - 1) < 5e-3 and abs(tox - d["t_ox_nm"]) < 0.03 and abs(vfb - d["v_fb"]) < 3e-4


@view
def mos_capacitor(sub_type="n", n_sub_cm3=4.55e15, t_ox_nm=53.268, v_fb=-0.3535, vg_v=-0.5, show_low=True, show_measured=True):
    """Low- and high-frequency C-V of a MOS capacitor with the bands and carriers at one gate voltage, against Berman and
    Kerr's 1974 curve when the structure is theirs. v_fb is the flat-band voltage (work function and fixed charge)."""
    from .mos.analytic import closed_forms
    from .mos.quasi_static import MOSCapacitor1D, mos_cv

    sub = vk.choice("substrate type", sub_type, SUB_TYPES)
    ns, tox = vk.number("substrate doping", n_sub_cm3, 1e13, 1e19, "cm⁻³"), vk.number("oxide thickness", t_ox_nm, 1, 200, "nm")
    vfb, vg = vk.number("flat-band voltage", v_fb, -5, 5, "V"), vk.number("gate voltage", vg_v, -10, 10, "V")
    same = _is_1974(sub, ns, tox, vfb)
    c, d = get_constants(MODE), measured()["cv"]
    vt_guess = closed_forms(replace(_mos_stack(tox, ns, sub, c)[0], phi_ms=vfb), c)["V_T"]
    span = 10.0 if max(abs(vg), abs(vt_guess)) > 4.7 else 5.0
    stack, r = _cv(tox, ns, sub, vfb, span)
    cf = closed_forms(stack, c)
    one = mos_cv(stack, [vg], c, n_si=MOS_N_SI, n_ox=MOS_N_OX)
    hf, lf = float(one.C_hf[0] / one.C_ox), float(one.C_lf[0] / one.C_ox)
    cap = MOSCapacitor1D(stack, c, n_si=MOS_N_SI, n_ox=MOS_N_OX)
    for v in np.linspace(cf["V_FB"], vg, max(1, math.ceil(abs(vg - cf["V_FB"]) / 0.1)) + 1):
        cap.solve(float(v))
    n, p = cap._carriers(cap.psi)
    u = (1.0 if sub == "p" else -1.0) * cap.psi_s
    regime = ("accumulation" if u < -c.Vt else "depletion" if u < cf["phi_F"] else "weak inversion" if u < 2.0 * cf["phi_F"] else "strong inversion")

    ser = [vk.line(r.V, r.C_lf / r.C_ox, "faint", "Low frequency")] if show_low else []
    ser.append(vk.line(r.V, r.C_hf / r.C_ox, "model", "High frequency"))
    ax = vk.axis("Gate voltage (V)", -span, span)
    note = None
    plots, dev = [], []
    if same and show_measured:
        pts = np.array(d["points"])
        ser.append(vk.points(pts[:, 0], pts[:, 1] / d["c_ox_pF"], "measured", "Berman and Kerr 1974, 100 kHz", color=vk.ramp(1)))
        dev = 100.0 * (np.interp(pts[:, 0], r.V, r.C_hf / r.C_ox) - pts[:, 1] / d["c_ox_pF"])
        lim = 1.0 if np.max(np.abs(dev)) < 0.95 else _up(float(np.max(np.abs(dev))) * 1.05)
        plots.append(vk.plot("Deviation of the model from each measurement", ax, vk.axis("Deviation (% of *C*_{ox})", -lim, lim), [vk.points(pts[:, 0], dev, "model")],
                             size="sub", hlines=[{"at": 0.0}], note="22 digitised points. Reading error is about ±0.2 % of *C*_{ox} and ±0.01 V."))
    elif show_measured:
        note = "Comparison hidden: the 1974 capacitor is n-type, 4.55 × 10¹⁵ cm⁻³, 53.27 nm oxide, −0.3535 V flat band."
    kind = f"{sub}-type, {vk.power(ns)} cm⁻³, {vk.num(tox, 1)} nm oxide"
    plots.insert(0, vk.plot(f"Capacitance against gate voltage, {kind}", ax, vk.axis("*C* / *C*_{ox}", 0, 1.05), ser, note=note, mark={"x": vg, "y": hf, "text": None}))
    x = cap.mesh.x * 1e7
    top = min(float(x[-1]), max(4.0 * cf["W_max"] * 1e7, 50.0))
    k = (x >= 0) & (x <= x[min(x.size - 1, int(np.searchsorted(x, top)))])           # one node past the axis, so lines reach its edge
    band = np.r_[-cap.psi[k] + EG_SI / 2, -cap.psi[k] - EG_SI / 2, 0.0]
    pad = 0.12 * float(np.ptp(band))
    plots.append(vk.plot("Bands in the silicon", vk.axis("Depth (nm)", 0, top), vk.axis(ENERGY, float(band.min()) - pad, float(band.max()) + pad),
                         [vk.line(x[k], -cap.psi[k] + EG_SI / 2, "reference", "*E*_{c}, *E*_{v}"), vk.line(x[k], -cap.psi[k] - EG_SI / 2, "reference"),
                          vk.line([0, top], [0, 0], "c2", "Fermi level")], size="half"))
    si = x >= 0
    y_lo, y_hi = _log(max(1.0, min(float(n[si].min()), float(p[si].min()))), max(float(n[si].max()), float(p[si].max()), ns) * 1.5)
    plots.append(vk.plot("Carriers in the silicon", vk.axis("Depth (nm)", 0, top), vk.axis(DENSITY, y_lo, y_hi, "log"),
                         [vk.line(x[k], n[k], "model", "Electrons"), vk.line(x[k], p[k], "c1", "Holes")], size="half", hlines=[{"at": ns, "label": "doping"}]))
    tables = [vk.rows("High frequency", ("Low frequency", vk.num(lf, 3), "*C*/*C*_{ox}"), ("Surface potential", vk.num(cap.psi_s, 3), "V"), ("Surface", regime, "")),
              vk.rows("Stack", ("Oxide capacitance", vk.num(r.C_ox * 1e6, 4), "µF/cm²"), ("Threshold voltage", vk.num(cf["V_T"], 2), "V"),
                      ("Widest depletion", vk.num(cf["W_max"] * 1e7, 0), "nm"), ("Inversion minimum", vk.num(cf["C_min_over_Cox"], 3), "*C*/*C*_{ox}"))]
    if len(dev):
        tables.append(vk.grid("Agreement with 1974 data", ["|dev.|, % of *C*_{ox}", "Median", "Worst"], [["22 points", vk.num(vk.median_abs(dev), 2), vk.num(float(np.max(np.abs(dev))), 2)]]))
    return {"title": f"MOS capacitor, {kind}", "plots": plots, "tables": tables,
            "result": {"value": vk.num(hf, 3), "unit": f"*C*/*C*_{{ox}} at {vk.num(vg, 2)} V", "label": "High frequency"},
            "validity": ["300 K, Boltzmann statistics, uniform doping, no interface traps, no quantum correction. At high frequency the inversion charge stays fixed (Brews’ rule)."]
            + (["Two values were set from the 1974 curve itself: the oxide thickness and the flat-band voltage."] if same else []),
            "sources": [BERMAN]}


# ---------------------------------------------------------------------------------------------------------- diode
@functools.lru_cache(maxsize=12)
def _diode(na, nd, tau, mob):
    """(device, model set, {bias: solved state}) on the grid of `interactive.pn_diode`."""
    from .dd import solve as dd_solve
    from .dd.devices import plan_diode

    c = get_constants(MODE)
    length = _diode_length(na, nd, c, 2.0)
    dev = plan_diode(DIODE_NODES, NA=na, ND=nd, length=length, k=_diode_k(length, DIODE_NODES, na, nd, c), junction="node")
    models, res = _diode_model(mob, tau), {}
    for volts in (np.arange(0.0, 1.0001, 0.05), np.arange(-0.1, -2.0001, -0.1)):
        volts = [float(np.round(v, 4)) for v in volts]
        res.update(zip(volts, dd_solve.sweep(dev, "anode", volts, c, models=models, step=0.1)))
    return dev, models, res


@view
def diode(na_cm3=1e16, nd_cm3=1e17, bias_v=0.4, tau_s=1e-8, mobility_set="constant"):
    """Abrupt p-n diode at one bias: current-voltage curve, bands with quasi-Fermi levels, carriers and the two currents."""
    from .dd import solve as dd_solve

    na, nd = vk.number("acceptor doping", na_cm3, 1e13, 1e20, "cm⁻³"), vk.number("donor doping", nd_cm3, 1e13, 1e20, "cm⁻³")
    bias, tau = float(np.round(vk.number("bias", bias_v, -2, 1, "V"), 4)), vk.number("lifetime", tau_s, 1e-12, 1, "s")
    mob = vk.choice("mobility model", mobility_set, MOBILITY_MODELS)
    c = get_constants(MODE)
    dev, models, res = _diode(na, nd, tau, mob)
    r = res.get(bias) or dd_solve.sweep(dev, "anode", [0.0, bias], c, models=models, step=0.1)[-1]
    vs = np.array(sorted(v for v in {*res, bias} if abs(v) > 1e-9))
    js = np.abs([(r if v == bias else res[v]).current["anode"] for v in vs])
    jb = abs(r.current["anode"])
    x, psi, n, p = dev.mesh.x * 1e4, r.state.psi, r.state.n, r.state.p
    phin, phip = r.state.quasi_fermi(c)
    vbi = c.Vt * math.log(na * nd / c.ni ** 2)
    w0 = math.sqrt(2.0 * c.eps_si_abs * max(vbi, 0.3) / c.q * (1.0 / na + 1.0 / nd)) * 1e4
    half = min(float(x[-1]), max(1.0, 3.0 * w0))
    past = float(x[min(x.size - 1, int(np.searchsorted(x, half)))])
    k = np.abs(x) <= max(past, half) * 1.000001                                       # one node past the axis on each side
    ax = vk.axis("Position (µm)", -half, half)
    y_lo, y_hi = _log(float(js[js > 0].min()), float(js.max()))
    ideality = math.nan
    if bias > 0.05:
        near = dd_solve.sweep(dev, "anode", [0.0, bias, bias + 0.01], c, models=models, step=0.1)
        ideality = 0.01 / (c.Vt * math.log(near[2].current["anode"] / near[1].current["anode"]))
    band = np.r_[-psi + EG_SI / 2, -psi - EG_SI / 2]
    pad = 0.12 * float(np.ptp(band))
    d_lo, d_hi = _log(max(1.0, min(float(n.min()), float(p.min()))), max(float(n.max()), float(p.max())) * 1.5)
    xm = 0.5 * (x[1:] + x[:-1])
    km = np.abs(xm) <= half * 1.05
    jn, jp = np.asarray(r.Jn), np.asarray(r.Jp)
    scale = max(float(np.max(np.abs(jn))), float(np.max(np.abs(jp))), float(np.max(np.abs(jn + jp))), 1e-300)
    unit = 10.0 ** math.floor(math.log10(scale))
    jlo, jhi = (min(0.0, float(np.min(np.r_[jn, jp]))) / unit, max(0.0, float(np.max(np.r_[jn, jp, jn + jp]))) / unit)
    span = (jhi - jlo) or 1.0
    named = {"constant": "constant, 400 and 200 cm²/V s", "caughey_thomas": "Caughey and Thomas 1967", "masetti": "Masetti et al. 1983", "klaassen": "Klaassen 1992"}
    kind = f"{vk.power(na)} / {vk.power(nd)} cm⁻³"
    zero = abs(bias) < 1e-9
    return {"title": f"p-n diode, {kind}", "plots": [
                vk.plot(f"Current density against voltage, {kind}", vk.axis(BIAS, -2, 1), vk.axis("|*J*| (A/cm²)", y_lo, y_hi, "log"), [vk.line(vs, np.where(js > 0, js, np.nan), "model", "This package")],
                        mark=None if zero else {"x": bias, "y": jb, "text": None}, note="The p side is at the plotted voltage. Zero volts is left out: the current there is rounding noise."),
                vk.plot("Bands and quasi-Fermi levels", ax, vk.axis(ENERGY, float(band.min()) - pad, float(band.max()) + pad),
                        [vk.line(x[k], -psi[k] + EG_SI / 2, "reference", "*E*_{c}, *E*_{v}"), vk.line(x[k], -psi[k] - EG_SI / 2, "reference"),
                         vk.line(x[k], -phin[k], "model", "*E*_{Fn}"), vk.line(x[k], -phip[k], "c1", "*E*_{Fp}")], size="half"),
                vk.plot("Carriers", ax, vk.axis(DENSITY, d_lo, d_hi, "log"), [vk.line(x[k], n[k], "model", "Electrons"), vk.line(x[k], p[k], "c1", "Holes")], size="half"),
                vk.plot("Electron and hole current along the diode", ax, vk.axis(f"*J* ({vk.power(unit)} A/cm²)" if unit != 1 else "*J* (A/cm²)", jlo - 0.06 * span, jhi + 0.06 * span),
                        [vk.line(xm[km], jn[km] / unit, "model", "Electrons"), vk.line(xm[km], jp[km] / unit, "c1", "Holes"), vk.line(xm[km], (jn + jp)[km] / unit, "reference", "Total")], size="sub")],
            "result": {"value": "0" if zero else vk.sci(jb), "unit": f"A/cm² at {vk.num(bias, 2, True)} V", "label": "Current density"},
            "tables": [vk.rows("Current density", ("Built-in voltage", vk.num(vbi, 3), "V"), ("Depletion at 0 V", vk.num(w0, 3), "µm"), ("Ideality factor", vk.num(ideality, 2), ""))],
            "validity": ["300 K, Boltzmann statistics, ohmic contacts, Shockley-Read-Hall recombination. No breakdown or tunnelling."],
            "sources": [f"Mobility: {named[mob]}.", f"Solved on {DIODE_NODES} nodes; the figures in the repository use finer meshes (DD-23)."]}


# -------------------------------------------------------------------------------------------- junction capacitance
@functools.lru_cache(maxsize=12)
def _capacitance(na, nd, f):
    from .ac.small_signal import admittance, linearize
    from .dd import solve as dd_solve
    from .dd.devices import plan_diode

    c = get_constants(MODE)
    length = _diode_length(na, nd, c, 3.0)
    dev = plan_diode(CAP_NODES, NA=na, ND=nd, length=length, k=_diode_k(length, CAP_NODES, na, nd, c), junction="node")
    vr, vf = np.array([-3.0, -2.5, -2.0, -1.5, -1.0, -0.5, 0.0]), np.array([0.1, 0.2, 0.3, 0.4, 0.5])

    def cap(volts, step):
        return np.array([admittance(linearize(dev, r, c), [f], drive=["anode"]).C[("anode", "anode")][0]
                         for r in dd_solve.sweep(dev, "anode", [float(v) for v in volts], c, step=step)])
    return vr, cap(vr[::-1], 0.25)[::-1], vf, cap(vf, 0.1)


@view
def junction_capacitance(na_cm3=1e16, nd_cm3=1e17, freq_hz=1.0):
    """Small-signal capacitance of a p-n diode and its Mott-Schottky line, whose slope returns the doping."""
    na, nd = vk.number("acceptor doping", na_cm3, 1e13, 1e19, "cm⁻³"), vk.number("donor doping", nd_cm3, 1e13, 1e19, "cm⁻³")
    f = vk.number("frequency", freq_hz, 1e-3, 1e10, "Hz")
    c = get_constants(MODE)
    vr, cr, vf, cf = _capacitance(na, nd, f)
    y = 1.0 / cr ** 2
    fit = vr <= -0.5
    slope, icpt = np.polyfit(vr[fit], y[fit], 1)
    n_fit, n_eff, v0 = -2.0 / (c.q * c.eps_si_abs * slope), na * nd / (na + nd), -icpt / slope
    end = max(float(v0), 0.5) + 0.2
    allc = np.r_[cr, cf] * 1e9
    unit = 10.0 ** math.floor(math.log10(float(y.max())))
    line = np.array([vr[0], v0])
    kind = f"{vk.power(na)} / {vk.power(nd)} cm⁻³"
    return {"title": f"Junction capacitance, {kind}", "plots": [
                vk.plot(f"Junction capacitance against voltage, {kind}", vk.axis(BIAS, -3.2, end), vk.axis("Capacitance (nF/cm²)", 0, _up(float(allc.max()) * 1.05)),
                        [vk.line(np.r_[vr, vf], allc, "model", "This package"), vk.points(np.r_[vr, vf], allc, "model")]),
                vk.plot("Mott-Schottky line", vk.axis(BIAS, -3.2, end), vk.axis(f"1/*C*² ({vk.power(unit)} cm⁴/F²)", 0, _up(float(y.max()) / unit * 1.05)),
                        [vk.line(line, np.polyval([slope, icpt], line) / unit, "c1", "Line through −3 to −0.5 V"), vk.points(vr, y / unit, "model", "This package")], size="sub")],
            "result": {"value": vk.sci(n_fit), "unit": "cm⁻³ from the slope", "label": "Doping"},
            "tables": [vk.rows("Doping", ("Exact, *N*_{A}*N*_{D}/(*N*_{A}+*N*_{D})", vk.sci(n_eff), "cm⁻³"), ("Difference", vk.num(100 * (n_fit / n_eff - 1), 2, True), "%"),
                               ("Voltage intercept", vk.num(v0, 3), "V"), ("At 0 V", vk.sig(float(cr[-1]) * 1e9), "nF/cm²"))],
            "validity": ["300 K. The slope gives one number, the two dopings combined; it cannot separate them."],
            "sources": ["Small-signal AC solve on the drift-diffusion state, Masetti mobility, lifetime 10⁻⁵ s."]}


# ------------------------------------------------------------------------------------------------------ transport
@view
def mobility(carrier="n", dopant="phosphorus", temperature_k=300.0, doping_cm3=1e17):
    """Low-field mobility models against doping at one temperature, and against temperature at one doping."""
    from .physics import mobility as mob

    car, don = vk.choice("carrier", carrier, CARRIERS), vk.choice("dopant", dopant, DONORS)
    temp, ref = vk.number("temperature", temperature_k, 200, 500, "K"), vk.number("doping", doping_cm3, 1e13, 1e21, "cm⁻³")
    at300, sp = abs(temp - 300.0) < 1e-9, don if car == "n" else "boron"

    def klaassen(N, T):
        N = np.atleast_1d(np.asarray(N, dtype=float))
        few = get_constants(MODE, T).ni ** 2 / N
        return mob.klaassen("n", N, 1.0, N, few, T, donor=don) if car == "n" else mob.klaassen("p", 1.0, N, few, N, T)
    N, T = np.logspace(14, 21, 106), np.linspace(250.0, 450.0, 41)
    ser = [vk.line(N, klaassen(N, temp), "model", "Klaassen 1992"), vk.line(N, mob.arora(N, car, temp), "c3", "Arora et al. 1982")]
    body = [["Klaassen 1992", float(klaassen(ref, temp)[0])], ["Arora et al. 1982", float(mob.arora(ref, car, temp))]]
    if at300:
        ser += [vk.line(N, mob.masetti(N, car, sp), "c1", "Masetti et al. 1983"), vk.line(N, mob.caughey_thomas(N, car), "c2", "Caughey and Thomas 1967")]
        body += [["Masetti et al. 1983", float(mob.masetti(ref, car, sp))], ["Caughey and Thomas 1967", float(mob.caughey_thomas(ref, car))]]
    kt, at = np.array([float(klaassen(ref, t)[0]) for t in T]), np.array([float(mob.arora(ref, car, t)) for t in T])
    base = body[0][1]
    who = f"{'electrons' if car == 'n' else 'holes'}, {sp}"
    return {"title": f"Low-field mobility, {who}", "plots": [
                vk.plot(f"Mobility against doping at {temp:g} K, {who}", vk.axis("Doping (cm⁻³)", 1e14, 1e21, "log"), vk.axis("Mobility (cm²/V s)", 0, _up(max(v for s in ser for v in s["y"]) * 1.03)), ser,
                        vlines=[{"at": ref, "label": f"{vk.power(ref)} cm⁻³"}] if 1e14 <= ref <= 1e21 else [],
                        note=None if at300 else "Masetti and Caughey-Thomas are 300 K fits, so they are drawn only at 300 K."),
                vk.plot(f"Mobility against temperature at {vk.power(ref)} cm⁻³", vk.axis("Temperature (K)", 250, 450), vk.axis("Mobility (cm²/V s)", 0, _up(float(max(kt.max(), at.max())) * 1.03)),
                        [vk.line(T, kt, "model", "Klaassen 1992"), vk.line(T, at, "c3", "Arora et al. 1982")], size="sub", vlines=[{"at": temp, "label": f"{temp:g} K"}] if 250 <= temp <= 450 else [])],
            "result": {"value": vk.num(base, 0), "unit": "cm²/V s, Klaassen", "label": "Mobility"},
            "tables": [vk.grid(f"At {vk.power(ref)} cm⁻³, {temp:g} K", ["Model", "cm²/V s", "vs first, %"], [[a, vk.num(b, 0), vk.num(100 * (b / base - 1), 0, True)] for a, b in body])],
            "validity": ["Bulk silicon at low field. Klaassen’s parameters come from DEVSIM’s source, not from the paper (LIMITATIONS.md)."],
            "sources": ["Klaassen 1992; Arora, Hauser and Roulston 1982 (Selberherr’s form); Masetti, Severi and Solmi 1983; Caughey and Thomas 1967."]}


@view
def drift_velocity(carrier="n", temperature_k=300.0, doping_cm3=1e14, canali_set="eq2"):
    """Drift velocity and mobility against electric field: Canali's law on the Klaassen low-field mobility."""
    from .physics import mobility as mob

    car, cset = vk.choice("carrier", carrier, CARRIERS), vk.choice("Canali set", canali_set, CANALI_SETS)
    temp, ref = vk.number("temperature", temperature_k, 200, 500, "K"), vk.number("doping", doping_cm3, 1e13, 1e19, "cm⁻³")
    beta, vs = mob.canali_parameters(car, temp, cset)
    ni = get_constants(MODE, temp).ni
    low = float(mob.klaassen("n", ref, 1.0, ref, ni ** 2 / ref, temp) if car == "n" else mob.klaassen("p", 1.0, ref, ni ** 2 / ref, ref, temp))
    e = np.logspace(2, 6, 161)
    mu = np.asarray(mob.canali(np.full_like(e, low), e, car, temp, cset), float)
    who = f"{'electrons' if car == 'n' else 'holes'}, {temp:g} K, {vk.power(ref)} cm⁻³"
    return {"title": f"Drift velocity, {who}", "plots": [
                vk.plot(f"Drift velocity against field: {who}", vk.axis("Electric field (V/cm)", 1e2, 1e6, "log"), vk.axis("Velocity (cm/s)", 1e4, 1e8, "log"),
                        [vk.line(e, low * e, "reference", "Low-field law, *μE*"), vk.line(e, mu * e, "model", "Canali")], hlines=[{"at": float(vs), "label": "saturation"}]),
                vk.plot("Mobility against field", vk.axis("Electric field (V/cm)", 1e2, 1e6, "log"), vk.axis("Mobility (cm²/V s)", 0, _up(low * 1.05)), [vk.line(e, mu, "model", "Canali")], size="sub")],
            "result": {"value": vk.sci(vs), "unit": "cm/s saturation velocity", "label": "Result"},
            "tables": [vk.rows("Result", ("Low-field mobility", vk.num(low, 0), "cm²/V s"), ("Canali exponent *β*", vk.sig(float(beta)), ""),
                               ("Field at half mobility", vk.sci(float(np.interp(-low / 2, -mu, e))), "V/cm"))],
            "validity": ["Table I of the paper has rows at 300, 370 and 430 K only; other temperatures are refused for that set."],
            "sources": ["Canali, Majni, Minder and Ottaviani 1975. Low-field mobility: Klaassen 1992."]}


# ----------------------------------------------------------------------------------------------------- validation
def _rows(kind):
    """[(row dictionary, deviation %, inside 2 sigma)] of one stored diode data set."""
    d = measured()
    if kind == "heavy":
        band = d["heavy"]["band"]
        return [(r, 100 * (r["model"] / r["measured"] - 1), 1 / band <= r["model"] / r["measured"] <= band) for r in d["heavy"]["rows"]]
    return [(r, 100 * (r["model"] / r["measured"] - 1), abs(r["model"] / r["measured"] - 1) <= 2 * r["sigma"]) for r in d["cells_300K" if kind == "cells-300K" else "cells_T"]]


def _lines(rows, key, y, role, label):
    """One line per device, the label on the first only."""
    out = []
    for name in dict.fromkeys(r[key] for r in rows):
        s = sorted((r for r in rows if r[key] == name), key=lambda r: r["T"])
        out.append(vk.line([r["T"] for r in s], [r[y] for r in s], role, None if out else label))
    return out


@view
def validation(dataset="cv"):
    """Every published measurement in the repository against the package, and one set point by point."""
    vk.choice("dataset", dataset, DATASETS)
    d = measured()["cv"]
    _, r = _cv(d["t_ox_nm"], d["n_sub_cm3"], "n", d["v_fb"], 5.0)
    pts = np.array(d["points"])
    model = np.interp(pts[:, 0], r.V, r.C_hf / r.C_ox) * d["c_ox_pF"]
    dev = 100.0 * (model - pts[:, 1]) / d["c_ox_pF"]
    body = [("cv", ["MOS C-V, 1974", len(pts), vk.num(vk.median_abs(dev), 1), vk.num(vk.largest(dev), 1, True), "n/a"])]
    for key, name in (("cells-300K", "n⁺p cells, 300 K"), ("cells-T", "n⁺p cells, 275–375 K"), ("heavy", "Heavily doped diodes")):
        q = _rows(key)
        body.append((key, [name, len(q), vk.num(vk.median_abs(v[1] for v in q)), vk.num(vk.largest(v[1] for v in q), 1, True), f"{sum(v[2] for v in q)}/{len(q)}"]))
    out = {"lead": {"title": "Comparison with measurements", "text": "Deviation from the measurement in percent; for C-V, percent of the oxide capacitance."},
           "datasets": [vk.dataset_table("Published data", ["Data", "*n*", "Median", "Worst", "In 2*σ*"], body),
                        vk.dataset_table("Another code: DEVSIM 2.13, same nodes and constants", ["Quantity", "Largest difference"], [(None, list(v)) for v in DEVSIM_WORST])],
           "selected": dataset,
           "caveats": ["The 1974 paper gives no *σ*; its oxide thickness and flat-band voltage were set from the curve itself. The 300 K cells take the measured diffusivity as input.",
                       "The 2*σ* band of the heavily doped diodes is a factor 2.13 and includes an assumed ±30 % on mobility.",
                       "Agreement with DEVSIM shows that the equations are solved the same way. It is not validation.",
                       "Diode rows are stored results of the repository’s measured-data tests; the C-V curve is solved here."]}
    if dataset == "cv":
        v = np.linspace(-4, 5, 181)
        out.update(title="High-frequency C-V, Berman and Kerr 1974", subtitle="Aluminium gate, n-type (100), 4.55 × 10¹⁵ cm⁻³, 100 kHz. Oxide 53.27 nm, flat band −0.3535 V.",
                   plots=[vk.plot("High-frequency C-V", vk.axis("Gate voltage (V)", -4, 5), vk.axis("Capacitance (pF)", 0, 150),
                                  [vk.line(v, np.interp(v, r.V, r.C_hf / r.C_ox) * d["c_ox_pF"], "model", "This package"), vk.points(pts[:, 0], pts[:, 1], "measured", "Measured", color=vk.ramp(1))])],
                   points=vk.grid("Point by point", ["Gate voltage (V)", "Measured (pF)", "Package (pF)", "Dev. (% of *C*_{ox})"],
                                  [[vk.num(a[0], 3), vk.num(a[1], 2), vk.num(m, 2), vk.num(e, 2, True)] for a, m, e in zip(pts, model, dev)]), sources=[BERMAN])
        return out
    q = _rows(dataset)
    rows = [v[0] for v in q]
    yes = ["no", "yes"]
    if dataset == "cells-300K":
        s = sorted(rows, key=lambda z: z["N_A"])
        out.update(title="Base saturation current at 300 K, Sproul and Green 1991", subtitle="Five n⁺p cells of 4 cm². The measured electron diffusivity is an input; no band-gap narrowing.",
                   plots=[vk.plot("Base saturation current against doping", vk.axis("Base doping (cm⁻³)", 1e14, 1e17, "log"), vk.axis("Saturation current (A)", 1e-12, 1e-9, "log"),
                                  [vk.line([z["N_A"] for z in s], [z["model"] for z in s], "model", "This package"), vk.points([z["N_A"] for z in s], [z["measured"] for z in s], "measured", "Measured")])],
                   points=vk.grid("Point by point", ["Doping (cm⁻³)", "Measured (A)", "Package (A)", "Dev. (%)", "*σ* (%)", "In 2*σ*"],
                                  [[vk.sci(z["N_A"]), vk.sci(z["measured"]), vk.sci(z["model"]), vk.num(e, 1, True), vk.num(100 * z["sigma"], 1), yes[i]] for z, e, i in q]),
                   sources=["Data: Sproul and Green, J. Appl. Phys. 70 (1991) 846, Table I."])
    elif dataset == "cells-T":
        ser = _lines([z for z in rows if z["rho"] != "2*"], "rho", "model", "model", "This package")
        for s, name in zip(ser, dict.fromkeys(z["rho"] for z in rows if z["rho"] != "2*")):
            s["tag"] = f"{name} Ωcm"
        out.update(title="Base saturation current, 275 to 375 K, Sproul and Green 1991",
                   subtitle="Klaassen mobility and the package’s intrinsic density; no measured transport value enters. The line label is the base resistivity.",
                   plots=[vk.plot("Base saturation current against temperature", vk.axis("Temperature (K)", 270, 380), vk.axis("Saturation current (A)", 1e-14, 1e-5, "log"),
                                  ser + [vk.points([z["T"] for z in rows], [z["measured"] for z in rows], "measured", "Measured")])],
                   points=vk.grid("Point by point", ["Base (Ω cm)", "*T* (K)", "Measured (A)", "Package (A)", "Dev. (%)", "*σ* (%)", "In 2*σ*"],
                                  [[z["rho"], vk.num(z["T"], 0), vk.sci(z["measured"]), vk.sci(z["model"]), vk.num(e, 1, True), vk.num(100 * z["sigma"], 1), yes[i]] for z, e, i in q]),
                   sources=["Data: Sproul and Green, J. Appl. Phys. 70 (1991) 846."])
    else:
        out.update(title="Emitter saturation current, Neugroschel and Lindholm 1979", subtitle="Four n⁺p diodes, emitter 3 × 10¹⁹ to 2.1 × 10²⁰ cm⁻³. Klaassen mobility and band-gap narrowing, nothing fitted.",
                   plots=[vk.plot("Emitter saturation current against temperature", vk.axis("Temperature (K)", 320, 360), vk.axis("Saturation current (A/cm²)", 1e-12, 1e-8, "log"),
                                  _lines(rows, "device", "model", "model", "This package") + _lines(rows, "device", "without_bgn", "c1", "Without band-gap narrowing")
                                  + [vk.points([z["T"] for z in rows], [z["measured"] for z in rows], "measured", "Measured")])],
                   points=vk.grid("Point by point", ["Diode", "*T* (K)", "Measured (A/cm²)", "Package (A/cm²)", "Package / measured", "In 2*σ*"],
                                  [[z["device"], vk.num(z["T"], 1), vk.sci(z["measured"]), vk.sci(z["model"]), vk.num(z["model"] / z["measured"], 2), yes[i]] for z, e, i in q]),
                   sources=["Data: Neugroschel and Lindholm 1979, Tables II to V."])
    return out


VIEWS = ("mos_capacitor", "diode", "junction_capacitance", "mobility", "drift_velocity", "validation")
