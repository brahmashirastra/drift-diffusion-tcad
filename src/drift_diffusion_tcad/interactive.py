"""Plot functions for the notebook (examples/notebooks/explore_device.ipynb) and the live page (site/): each takes
plain numeric or named values and returns a matplotlib Figure. Needs the `plot` or `interactive` extra; matplotlib
is imported inside the functions, so importing this module costs nothing and the rest of the package never needs
matplotlib. Only numpy, scipy and matplotlib are used (no h5py, no streamlit), so the module runs under Pyodide.

Every curve is computed by the package with the settings named in the figure. The figures use `paperstyle.py`
without LaTeX; calling a function applies those settings to matplotlib globally. A combination the package refuses
(a 300 K fit at another temperature, a Canali Table I row that does not exist, a doping outside the range) returns
a figure that states the refusal instead of raising, so a slider can be dragged anywhere.

Cost: every function finishes in under about 3 s on a laptop CPU. The meshes are therefore coarser than those of
the figure scripts: 241 nodes for the diode (`pn_diode`), 201 for the capacitance (`junction_capacitance`),
150 silicon and 20 oxide nodes for the MOS capacitor (`mos_capacitor`). The constants mode is `codata2022`.

    from drift_diffusion_tcad import interactive
    interactive.pn_diode(bias_v=0.6).savefig("diode.png")
"""
from __future__ import annotations

import inspect
import math
import textwrap
import warnings

import numpy as np

from . import paperstyle as ps
from .constants import get_constants
from .errors import DeviceError

BLUE, MAGENTA, GREEN, VIOLET, SKY, GREY = ps.PALETTE
SIZE = ps.figsize(ps.ONEHALF)
WIDE = (ps.DOUBLE, 2.9)
TX = ps.text
SN = ps.setname
MODE = "codata2022"
REFUSED = (DeviceError, ValueError, KeyError, TypeError, ArithmeticError)

MOBILITY_MODELS = ("constant", "caughey_thomas", "masetti", "klaassen")
SUB_TYPES = ("p", "n")
CARRIERS = ("n", "p")
DONORS = ("phosphorus", "arsenic")
CANALI_SETS = ("eq2", "tableI")
FUNCTIONS = ("pn_diode", "mos_capacitor", "mobility_models", "junction_capacitance", "drift_velocity")

# Mesh sizes (design choice: chosen so each call stays under about 3 s; the figure scripts use finer meshes).
DIODE_NODES = 241
CAP_NODES = 201
MOS_N_SI, MOS_N_OX = 150, 20
EG_SI = 1.12            # eV, textbook value used only to draw E_c and E_v (as in the figure scripts)

DEPTH_UM = r"Position $x$ ($\mu$m)"
ENERGY = r"Energy $E$ (eV)"
DENS = r"Density $n$, $p$ (cm$^{-3}$)"
VOLT = r"Voltage $V$ (V)"


# ---------------------------------------------------------------------------------------------------- plumbing
def _figure(nrows=1, ncols=1, figsize=None, **kw):
    """A Figure not registered with pyplot (no global state; notebooks display the returned object)."""
    from matplotlib.figure import Figure

    fig = Figure(figsize=figsize or SIZE, dpi=110, layout="constrained")
    axes = fig.subplots(nrows, ncols, squeeze=False, **kw)
    return fig, axes


def _wrap(text, width=110):
    return "\n".join(textwrap.wrap(str(text), width))


def refusal_figure(message):
    """A figure that states why the package refused the combination (used instead of raising)."""
    ps.apply(usetex=False)
    fig, ax = _figure(figsize=(ps.DOUBLE, 1.6))
    ax = ax[0, 0]
    ax.axis("off")
    ax.text(0.0, 0.9, "Refused by the package", fontsize=11, va="top", transform=ax.transAxes)
    ax.text(0.0, 0.62, TX(_wrap(str(message).replace("$", ""), 95)), fontsize=9, va="top", transform=ax.transAxes)
    fig.refusal = str(message)
    return fig


def _styled(fn):
    """Apply paperstyle without LaTeX, record package warnings, turn refusals into figures."""
    signature = inspect.signature(fn)

    def wrapper(*args, **kwargs):
        signature.bind(*args, **kwargs)          # a wrong call signature is a programming error, not a refusal
        ps.apply(usetex=False)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                fig = fn(*args, **kwargs)
            except REFUSED as exc:
                return refusal_figure(exc)
        notes = []
        for w in caught:
            text = str(w.message)
            if text not in notes:
                notes.append(text)
        notes += [n for n in getattr(fig, "notes", []) if n not in notes]
        fig.notes = notes
        if notes:
            fig.supxlabel(TX(_wrap("Note: " + " | ".join(notes), 150)), fontsize=7, color=MAGENTA)
        return fig
    wrapper.__name__, wrapper.__doc__ = fn.__name__, fn.__doc__
    return wrapper


def _number(name, value, lo, hi):
    """float(value) inside [lo, hi] or a refusal that names the range."""
    v = float(value)
    if not (math.isfinite(v) and lo <= v <= hi):
        raise ValueError(f"{name} = {value!r} is outside the range {lo:g} to {hi:g} of this panel")
    return v


def _choice(name, value, options):
    if value not in options:
        raise ValueError(f"unknown {name} {value!r}; accepted: {', '.join(options)}")
    return value


def _chip(v, digits=3):
    """Plain-text number for a readout chip: 1.29 × 10⁻² style."""
    m, e = f"{float(v):.{digits - 1}e}".split("e")
    sup = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
    return m if int(e) == 0 else f"{m} × 10{str(int(e)).translate(sup)}"


def _sci(v, digits=2):
    """v as mathtext without dollar signs: 3.2\\times10^{16}, 10^{16} for an exact power of ten, plain for 0.1 to 1e4."""
    if 0.1 <= abs(v) < 1e4:
        return f"{v:.{digits}g}"
    e = math.floor(math.log10(abs(v)) + 1e-9)
    m = v / 10.0 ** e
    if abs(m - 1.0) < 1e-6:
        return f"10^{{{e:d}}}"
    return f"{m:.{digits}g}\\times10^{{{e:d}}}"


# ---------------------------------------------------------------------------------------------------- 1. diode
def _diode_length(na, nd, c, v_rev):
    """Device length (cm): six depletion widths at reverse bias v_rev, between 4 um and 60 um."""
    vbi = max(c.Vt * math.log(na * nd / c.ni ** 2), 0.3)
    w = math.sqrt(2.0 * c.eps_si_abs * (vbi + v_rev) / c.q * (1.0 / na + 1.0 / nd))
    return float(min(max(6.0 * w, 4e-4), 6e-3))


def _diode_k(length, n_nodes, na, nd, c):
    """sinh grading constant giving a junction cell of half the smaller Debye length (at least 0.1 nm)."""
    ld = math.sqrt(c.eps_si_abs * c.Vt / (c.q * max(na, nd)))
    h0 = max(0.5 * ld, 1e-8)
    ratio = h0 * (n_nodes - 1) / length            # = k / sinh(k)
    if ratio >= 1.0:
        return 1e-3
    from scipy.optimize import brentq
    return float(brentq(lambda k: k / math.sinh(k) - ratio, 1e-3, 40.0))


def _diode_model(mobility, tau):
    from .physics.models import ModelSet
    if mobility == "constant":
        return ModelSet(mobility="constant", mu_n=400.0, mu_p=200.0, recombination=("srh",), tau_n=tau, tau_p=tau)
    return ModelSet(mobility=mobility, recombination=("srh",), tau_n=tau, tau_p=tau)


@_styled
def pn_diode(*, na_cm3=1e16, nd_cm3=1e17, bias_v=0.4, tau_s=1e-8, mobility="constant"):
    """Abrupt p-n diode (p left, n right, ohmic contacts, 300 K, Boltzmann statistics, SRH with lifetime tau_s) at one
    bias: band edges with the quasi-Fermi levels, carrier densities, the current-voltage curve with the bias
    point, and the electron and hole current along the device. `mobility` is `constant` (400 and 200 cm2/V s),
    `caughey_thomas`, `masetti` or `klaassen` (all from total doping). The curve is solved by bias continuation
    on 241 sinh-graded nodes (about 1 s)."""
    from .dd import solve as dd_solve
    from .dd.devices import plan_diode

    na = _number("N_A", na_cm3, 1e12, 1e20)
    nd = _number("N_D", nd_cm3, 1e12, 1e20)
    bias = _number("bias", bias_v, -2.0, 1.0)
    tau = _number("lifetime", tau_s, 1e-12, 1.0)
    mob = _choice("mobility model", mobility, MOBILITY_MODELS)
    c = get_constants(MODE)
    length = _diode_length(na, nd, c, 2.0)
    k = _diode_k(length, DIODE_NODES, na, nd, c)
    dev = plan_diode(DIODE_NODES, NA=na, ND=nd, length=length, k=k, junction="node")
    models = _diode_model(mob, tau)
    grid = np.unique(np.round(np.r_[np.arange(0.0, 1.0001, 0.05), np.arange(-2.0, 0.0, 0.1), bias], 4))
    fwd = [float(v) for v in grid[grid >= 0.0]]
    rev = [float(v) for v in grid[grid < 0.0][::-1]]
    res = {}
    for v, r in zip(fwd, dd_solve.sweep(dev, "anode", fwd, c, models=models, step=0.1)):
        res[v] = r
    if rev:
        for v, r in zip(rev, dd_solve.sweep(dev, "anode", rev, c, models=models, step=0.1)):
            res[v] = r
    vs = np.array([v for v in sorted(res) if abs(v) > 1e-9])        # J(0) is rounding noise: not drawn
    js = np.array([res[v].current["anode"] for v in vs])
    r = res[float(np.round(bias, 4))]
    x_um = dev.mesh.x * 1e4
    psi, n, p = r.state.psi, r.state.n, r.state.p
    phin, phip = r.state.quasi_fermi(c)
    net = dev.Nd - dev.Na
    vbi = c.Vt * math.log(na * nd / c.ni ** 2)
    w0 = math.sqrt(2.0 * c.eps_si_abs * max(vbi, 0.3) / c.q * (1.0 / na + 1.0 / nd)) * 1e4
    half = min(x_um[-1], max(1.0, 3.0 * w0))
    xm = 0.5 * (x_um[1:] + x_um[:-1])

    fig, axs = _figure(2, 2, figsize=(ps.DOUBLE, 5.0))
    (a, b), (cc, d) = axs
    a.plot(x_um, -psi + EG_SI / 2, color=GREY, label="$E_c$, $E_v$")
    a.plot(x_um, -psi - EG_SI / 2, color=GREY)
    a.plot(x_um, -phin, color=BLUE, label="$E_{Fn}$")
    a.plot(x_um, -phip, color=MAGENTA, ls=ps.DASHES[1], label="$E_{Fp}$")
    a.set_xlim(-half, half)
    lo_e, hi_e = float((-psi - EG_SI / 2).min()), float((-psi + EG_SI / 2).max())
    lo_e = min(lo_e, float((-phip).min()), float((-phin).min()))
    hi_e = max(hi_e, float((-phin).max()), float((-phip).max()))
    a.set_ylim(lo_e - 0.28 * (hi_e - lo_e), hi_e + 0.14 * (hi_e - lo_e))
    a.set_xlabel(DEPTH_UM)
    a.set_ylabel(ENERGY)
    a.legend(fontsize=7, loc="lower center", ncol=3)
    ps.panel_label(a, "a")
    b.semilogy(x_um, n, color=BLUE, label="$n$")
    b.semilogy(x_um, p, color=MAGENTA, ls=ps.DASHES[1], label="$p$")
    b.semilogy(x_um, np.maximum(np.abs(net), 1.0), color=GREY, ls=ps.DASHES[3], lw=ps.LW_THIN,
               label=r"$|N_D - N_A|$")
    b.set_xlim(-half, half)
    b.set_ylim(max(1.0, min(n.min(), p.min()) / 3.0), max(n.max(), p.max()) * 1e3)
    b.set_xlabel(DEPTH_UM)
    b.set_ylabel(DENS)
    b.legend(fontsize=7, loc="upper right", ncol=3)
    ps.panel_label(b, "b", x=0.03, y=0.95)
    cc.semilogy(vs, np.maximum(np.abs(js), 1e-30), color=BLUE)
    jb = abs(r.current["anode"])
    cc.semilogy([bias], [max(jb, 1e-30)], ls="none", marker="o", ms=5, color=MAGENTA,
                label=f"$V$ = {bias:+.2f} V, $|J|$ = ${_sci(max(jb, 1e-30), 3)}$ A/cm$^2$")
    cc.set_ylim(np.abs(js).min() / 3.0, np.abs(js).max() * 30.0)
    cc.set_xlabel(VOLT)
    cc.set_ylabel(r"Current density $|J|$ (A/cm$^2$)")
    cc.legend(fontsize=7, loc="upper left")
    ps.panel_label(cc, "c", x=0.03, y=0.80)
    d.plot(xm, r.Jn, color=BLUE, label="$J_n$")
    d.plot(xm, r.Jp, color=MAGENTA, ls=ps.DASHES[1], label="$J_p$")
    d.plot(xm, r.Jn + r.Jp, color=GREY, lw=ps.LW_THIN, label="$J_n + J_p$")
    d.set_xlim(-half, half)
    d.set_xlabel(DEPTH_UM)
    d.set_ylabel(r"Current density $J$ (A/cm$^2$)")
    jl, jh = d.get_ylim()
    d.set_ylim(jl, jh + 0.12 * (jh - jl))                         # room for the panel letter above the curves
    d.legend(fontsize=7, loc="best")
    ps.panel_label(d, "d", x=0.03, y=0.95)
    fig.suptitle(TX(f"$N_A$ = ${_sci(na)}$, $N_D$ = ${_sci(nd)}$ cm$^{{-3}}$, $\\tau$ = ${_sci(tau)}$ s, "
                    f"mobility {mob}"), fontsize=8)
    fig.data = {"V": vs, "J": js, "x_um": x_um, "psi": psi, "n": n, "p": p, "vbi": vbi, "length_cm": length}
    fig.readout = [("Current density |J|", f"{_chip(jb)} A/cm²"), ("Built-in voltage", f"{vbi:.3f} V"),
                   ("Depletion width at 0 V", f"{w0:.3f} µm")]
    return fig


# ---------------------------------------------------------------------------------------------------- 2. MOS
def _mos_stack(t_ox_nm, n_sub, sub_type, c):
    from .mos.analytic import MOSStack, closed_forms
    base = MOSStack(t_ox=t_ox_nm * 1e-7, N_sub=n_sub, sub_type=sub_type)
    cf = closed_forms(base, c)
    t_body = max(1e-4, 3.0 * cf["W_max"] + 20.0 * cf["L_D"])
    stack = MOSStack(t_ox=t_ox_nm * 1e-7, N_sub=n_sub, sub_type=sub_type, t_body=t_body)
    return stack, closed_forms(stack, c)


@_styled
def mos_capacitor(*, t_ox_nm=10.0, n_sub_cm3=1e17, sub_type="p", vg_v=1.0):
    """Ideal MOS capacitor (aluminium-like gate with phi_ms = 0, no oxide charge, 300 K): quasi-static low-frequency
    and Brews high-frequency C-V from -5 to +5 V, the band diagram at the chosen gate voltage, and the carrier
    densities near the surface. Equilibrium Poisson on 20 oxide and 150 silicon nodes (about 0.5 s). V_FB and V_T
    in the title are the closed forms (`mos.analytic`)."""
    from .mos.quasi_static import MOSCapacitor1D, mos_cv

    tox = _number("t_ox", t_ox_nm, 1.0, 100.0)
    ns = _number("N_sub", n_sub_cm3, 1e13, 1e19)
    sub = _choice("substrate type", sub_type, SUB_TYPES)
    vg = _number("V_G", vg_v, -10.0, 10.0)
    c = get_constants(MODE)
    stack, cf = _mos_stack(tox, ns, sub, c)
    grid = np.unique(np.round(np.r_[np.arange(-5.0, 5.0001, 0.1), vg], 4))
    cv = mos_cv(stack, grid, c, n_si=MOS_N_SI, n_ox=MOS_N_OX)
    cap = MOSCapacitor1D(stack, c, n_si=MOS_N_SI, n_ox=MOS_N_OX)
    v0 = cf["V_FB"]
    for vv in np.linspace(v0, vg, max(1, math.ceil(abs(vg - v0) / 0.1)) + 1):
        cap.solve(float(vv))
    n, p = cap._carriers(cap.psi)
    s = 1.0 if sub == "p" else -1.0
    u = s * cap.psi_s
    if u < -c.Vt:
        regime = "accumulation"
    elif u < cf["phi_F"]:
        regime = "depletion"
    elif u < 2.0 * cf["phi_F"]:
        regime = "weak inversion"
    else:
        regime = "strong inversion"
    x_nm = cap.mesh.x * 1e7
    iif = cap.iif
    xmax = min(x_nm[-1], max(4.0 * cf["W_max"] * 1e7, 50.0))
    kg = int(np.argmin(np.abs(cv.V - vg)))

    fig, axs = _figure(1, 3, figsize=WIDE)
    a, b, d = axs[0]
    a.plot(cv.V, cv.C_lf / cv.C_ox, color=BLUE, label="low frequency")
    a.plot(cv.V, cv.C_hf / cv.C_ox, color=MAGENTA, ls=ps.DASHES[1], label="high frequency")
    a.plot([cv.V[kg]] * 2, [cv.C_lf[kg] / cv.C_ox, cv.C_hf[kg] / cv.C_ox], ls="none", marker="o", ms=4, color=GREEN)
    a.axvline(vg, color=GREEN, lw=ps.LW_THIN)
    a.set_xlim(-5, 5)
    a.set_ylim(0, 1.15)
    a.set_xlabel(r"Gate voltage $V_G$ (V)")
    a.set_ylabel(r"Capacitance ratio $C/C_\mathrm{ox}$")
    a.legend(fontsize=7, loc="lower left" if sub == "p" else "lower right")
    ps.panel_label(a, "a", x=0.03, y=0.95)
    si = slice(iif, None)
    b.axvspan(x_nm[0], 0.0, color=ps.tint(GREY, 0.18), lw=0, zorder=0)
    b.plot(x_nm[si], -cap.psi[si] + EG_SI / 2, color=GREY, label="$E_c$, $E_v$")
    b.plot(x_nm[si], -cap.psi[si] - EG_SI / 2, color=GREY)
    b.plot(x_nm[: iif + 1], -cap.psi[: iif + 1], color=VIOLET, lw=ps.LW_THIN, label="oxide")
    b.plot([x_nm[iif], xmax], [0, 0], color=GREEN, ls=ps.DASHES[2], label="$E_F$ (body)")
    pad = 0.05 * (xmax - x_nm[0])
    b.plot([x_nm[0] - pad, x_nm[0]], [-vg, -vg], color=BLUE, lw=2.0, label="$E_F$ (gate)")
    b.set_xlim(x_nm[0] - pad, xmax)
    b.set_xlabel(r"Position $x$ from the Si/SiO$_2$ interface (nm)")
    b.set_ylabel(ENERGY)
    e_all = np.r_[-cap.psi[si] + EG_SI / 2, -cap.psi[si] - EG_SI / 2, -cap.psi[: iif + 1], 0.0, -vg]
    e_lo, e_hi = float(e_all.min()), float(e_all.max())
    b.set_ylim(e_lo - 0.36 * (e_hi - e_lo), e_hi + 0.14 * (e_hi - e_lo))   # room for the legend and the panel letter
    b.legend(fontsize=7, loc="lower center", ncol=2)
    ps.panel_label(b, "b", x=0.03, y=0.95)
    sim = cap.mesh.x >= 0
    d.semilogy(x_nm[sim], np.maximum(n[sim], 1e-10), color=BLUE, label="$n$")
    d.semilogy(x_nm[sim], np.maximum(p[sim], 1e-10), color=MAGENTA, ls=ps.DASHES[1], label="$p$")
    d.axhline(ns, color=GREY, ls=ps.DASHES[3], lw=ps.LW_THIN, label="$N_{sub}$")
    d.set_xlim(0, xmax)
    lo = max(1e-2, min(n[sim].min(), p[sim].min()) / 10.0)
    d.set_ylim(lo, max(n[sim].max(), p[sim].max(), ns) * 1e3)    # headroom for the legend and the letter
    d.set_xlabel(r"Depth $x$ (nm)")
    d.set_ylabel(DENS)
    d.legend(fontsize=7, loc="upper right", ncol=3)
    ps.panel_label(d, "c", x=0.03, y=0.95)
    fig.suptitle(TX(f"{sub}-type ${_sci(ns)}$ cm$^{{-3}}$, $t_{{ox}}$ = {tox:g} nm, $V_G$ = {vg:+.1f} V: "
                    f"{regime}; $V_{{FB}}$ = {cf['V_FB']:+.2f} V, $V_T$ = {cf['V_T']:+.2f} V"), fontsize=8)
    fig.data = {"V": cv.V, "C_lf": cv.C_lf, "C_hf": cv.C_hf, "C_ox": cv.C_ox, "regime": regime, "closed_forms": cf}
    fig.readout = [("Flat-band voltage", f"{cf['V_FB']:+.2f} V"), ("Threshold voltage", f"{cf['V_T']:+.2f} V"),
                   ("Oxide capacitance", f"{cv.C_ox * 1e6:.4f} µF/cm²"), ("Low-frequency minimum C/Cₒₓ", f"{float(np.min(cv.C_lf) / cv.C_ox):.3f}")]
    return fig


# ---------------------------------------------------------------------------------------------------- 3. mobility
@_styled
def mobility_models(*, carrier="n", dopant="phosphorus", temperature_k=300.0, doping_cm3=1e17):
    """Low-field mobility of the package's models. (a) Against total doping at the chosen temperature. (b) Against
    temperature at the chosen doping. Caughey-Thomas and Masetti are 300 K fits and are drawn only at 300 K
    (the package refuses them elsewhere); Arora (Selberherr 1984 form) and Klaassen carry temperature. Electrons
    take the donor species for Masetti and Klaassen; holes use boron. Closed-form evaluation (about 0.1 s)."""
    from .physics import mobility as mob

    car = _choice("carrier", carrier, CARRIERS)
    don = _choice("dopant", dopant, DONORS)
    temp = _number("temperature", temperature_k, 200.0, 500.0)
    n_ref = _number("doping", doping_cm3, 1e13, 1e21)
    at300 = abs(temp - 300.0) < 1e-9
    notes = [] if at300 else [f"Caughey-Thomas and Masetti are 300 K fits (refused at {temp:g} K); Arora and Klaassen drawn."]

    def klaassen_at(N, T):
        ni = get_constants(MODE, T).ni
        minority = ni ** 2 / N
        if car == "n":
            return mob.klaassen("n", N, 1.0, N, minority, T, donor=don)
        return mob.klaassen("p", 1.0, N, minority, N, T)

    N = np.logspace(14, 21, 141)
    fig, axs = _figure(1, 2, figsize=WIDE)
    a, b = axs[0]
    if at300:
        a.semilogx(N, mob.caughey_thomas(N, car), color=GREEN, ls=ps.DASHES[2], label="Caughey-Thomas 1967")
        a.semilogx(N, mob.masetti(N, car, don if car == "n" else "boron"), color=BLUE, label="Masetti 1983")
    a.semilogx(N, mob.arora(N, car, temp), color=VIOLET, ls=ps.DASHES[3], label="Arora 1982")
    a.semilogx(N, klaassen_at(N, temp), color=MAGENTA, ls=ps.DASHES[1], label="Klaassen 1992")
    a.axvline(n_ref, color=GREY, lw=ps.LW_THIN)
    a.set_xlabel(r"Total doping $N_D + N_A$ (cm$^{-3}$)")
    a.set_ylabel(r"Mobility $\mu$ (cm$^2$/V s)")
    a.set_xlim(1e14, 1e21)
    a.set_ylim(0, 1.2 * float(np.max(klaassen_at(N, temp))))
    a.legend(fontsize=7, loc="upper right")
    ps.panel_label(a, "a", x=0.03, y=0.95)
    T = np.linspace(250.0, 450.0, 81)
    arora_T = np.array([float(mob.arora(n_ref, car, t)) for t in T])
    kl_T = np.array([float(klaassen_at(np.array([n_ref]), t)[0]) for t in T])
    b.plot(T, arora_T, color=VIOLET, ls=ps.DASHES[3], label="Arora 1982")
    b.plot(T, kl_T, color=MAGENTA, ls=ps.DASHES[1], label="Klaassen 1992")
    b.plot([300.0], [float(mob.caughey_thomas(n_ref, car))], ls="none", marker="s", color=GREEN, mfc="white", ms=4,
           label="Caughey-Thomas (300 K)")
    b.plot([300.0], [float(mob.masetti(n_ref, car, don if car == "n" else "boron"))], ls="none", marker="o",
           color=BLUE, mfc="white", ms=4, label="Masetti (300 K)")
    b.axvline(temp, color=GREY, lw=ps.LW_THIN)
    b.set_xlabel(r"Temperature $T$ (K)")
    b.set_ylabel(r"Mobility $\mu$ (cm$^2$/V s)")
    b.set_xlim(250, 450)
    b.set_ylim(None, 1.25 * float(max(arora_T.max(), kl_T.max())))
    b.legend(fontsize=7, loc="upper right")
    ps.panel_label(b, "b", x=0.03, y=0.95)
    sp = f"{don} donors" if car == "n" else "boron"
    fig.suptitle(TX(f"{'Electrons' if car == 'n' else 'Holes'}, {sp}; (a) at {temp:g} K, (b) at "
                    f"$N$ = ${_sci(n_ref)}$ cm$^{{-3}}$"), fontsize=8)
    fig.notes = notes
    fig.data = {"N": N, "T": T, "klaassen_T": kl_T, "arora_T": arora_T}
    fig.readout = [(f"Klaassen, {temp:g} K", f"{float(klaassen_at(np.array([n_ref]), temp)[0]):.0f} cm²/V s"),
                   (f"Arora, {temp:g} K", f"{float(mob.arora(n_ref, car, temp)):.0f} cm²/V s"),
                   ("Masetti, 300 K", f"{float(mob.masetti(n_ref, car, don if car == 'n' else 'boron')):.0f} cm²/V s")]
    return fig


# ---------------------------------------------------------------------------------------------------- 4. C-V
@_styled
def junction_capacitance(*, na_cm3=1e16, nd_cm3=1e17, freq_hz=1.0):
    """Small-signal capacitance of an abrupt p-n diode from the AC solve (`ac.small_signal.linearize` and `admittance`
    on the drift-diffusion state at each bias; Masetti mobility, SRH lifetime 1e-5 s, 201 nodes, 300 K) at one
    frequency: C against bias from -3 to +0.5 V, and 1/C^2 against bias with the Mott-Schottky line fitted to the
    reverse points, which gives back N_A N_D / (N_A + N_D). About 0.5 s. The values equal those of
    `ac.small_signal.junction_capacitance` to 1e-12 (which solves its own dc state, 20 times slower)."""
    from .ac.small_signal import admittance, linearize
    from .dd import solve as dd_solve
    from .dd.devices import plan_diode

    na = _number("N_A", na_cm3, 1e13, 1e19)
    nd = _number("N_D", nd_cm3, 1e13, 1e19)
    f = _number("frequency", freq_hz, 1e-3, 1e10)
    c = get_constants(MODE)
    length = _diode_length(na, nd, c, 3.0)
    k = _diode_k(length, CAP_NODES, na, nd, c)
    dev = plan_diode(CAP_NODES, NA=na, ND=nd, length=length, k=k, junction="node")
    vr = np.array([-3.0, -2.5, -2.0, -1.5, -1.0, -0.5, 0.0])
    vf = np.array([0.1, 0.2, 0.3, 0.4, 0.5])

    def cap(volts, step):
        out = []
        for r in dd_solve.sweep(dev, "anode", [float(v) for v in volts], c, step=step):
            out.append(admittance(linearize(dev, r, c), [f], drive=["anode"]).C[("anode", "anode")][0])
        return np.array(out)

    cr = cap(vr[::-1], 0.25)[::-1]
    cf_ = cap(vf, 0.1)
    y = 1.0 / cr ** 2
    fit = vr <= -0.5
    slope, icpt = np.polyfit(vr[fit], y[fit], 1)
    n_fit = -2.0 / (c.q * c.eps_si_abs * slope)
    n_eff = na * nd / (na + nd)
    v0 = -icpt / slope
    fig, axs = _figure(1, 2, figsize=WIDE)
    a, b = axs[0]
    a.plot(vr, cr * 1e9, color=BLUE, marker="o", mfc="white", mew=0.6, ms=3.5, label="reverse")
    a.plot(vf, cf_ * 1e9, color=MAGENTA, ls=ps.DASHES[1], marker="s", mfc="white", mew=0.6, ms=3.5, label="forward")
    a.set_xlabel(VOLT)
    a.set_ylabel(r"Capacitance $C$ (nF/cm$^2$)")
    a.set_ylim(0, None)
    a.legend(fontsize=7, loc="upper left")
    ps.panel_label(a, "a", x=0.03, y=0.72)
    b.plot(vr, y / 1e15, ls="none", marker="o", color=BLUE, mfc="white", mew=0.6, ms=3.5, label="AC solve")
    b.plot(np.linspace(v0, vr[0], 30), np.polyval([slope, icpt], np.linspace(v0, vr[0], 30)) / 1e15, color=MAGENTA,
           ls=ps.DASHES[1], lw=ps.LW_THIN,
           label=TX(f"line: $N$ = ${_sci(n_fit, 3)}$ cm$^{{-3}}$ (exact ${_sci(n_eff, 3)}$)"))
    b.set_xlabel(VOLT)
    b.set_ylabel(r"$1/C^2$ ($10^{15}$ cm$^4$/F$^2$)")
    b.set_xlim(vr[0] - 0.2, max(v0, 0.0) + 0.3)
    b.set_ylim(0, None)
    b.legend(fontsize=7, loc="upper right")
    ps.panel_label(b, "b", x=0.03, y=0.12)
    fig.suptitle(TX(f"$N_A$ = ${_sci(na)}$, $N_D$ = ${_sci(nd)}$ cm$^{{-3}}$, $f$ = ${_sci(f)}$ Hz; line fitted over "
                    f"$V \\leq -0.5$ V, $V_0$ = {v0:.2f} V"), fontsize=8)
    fig.data = {"V_rev": vr, "C_rev": cr, "V_fwd": vf, "C_fwd": cf_, "N_fit": float(n_fit), "N_exact": float(n_eff)}
    fig.readout = [("Doping from slope", f"{_chip(n_fit)} cm⁻³"), ("Effective doping, exact", f"{_chip(n_eff)} cm⁻³"),
                   ("Voltage intercept", f"{v0:.3f} V")]
    return fig


# ---------------------------------------------------------------------------------------------------- 5. Canali
@_styled
def drift_velocity(*, carrier="n", temperature_k=300.0, doping_cm3=1e14, canali_set="eq2"):
    """Drift velocity and mobility against electric field with Canali's field dependence (`physics.mobility.canali`)
    on the Klaassen low-field mobility at the chosen temperature and doping. The dotted line is v = mu_L E, the
    dashed line the saturation velocity v_s. Set `eq2` uses Canali's temperature laws (eq. 2a, 2b);
    `tableI` has rows at 300, 370 and 430 K only and is refused at any other temperature. Closed form (about 0.1 s)."""
    from .physics import mobility as mob

    car = _choice("carrier", carrier, CARRIERS)
    temp = _number("temperature", temperature_k, 200.0, 500.0)
    n_ref = _number("doping", doping_cm3, 1e13, 1e19)
    cset = _choice("Canali set", canali_set, CANALI_SETS)
    beta, vs = mob.canali_parameters(car, temp, cset)          # refuses a Table I temperature without a row
    ni = get_constants(MODE, temp).ni
    mu_l = float(mob.klaassen("n", n_ref, 1.0, n_ref, ni ** 2 / n_ref, temp) if car == "n"
                 else mob.klaassen("p", 1.0, n_ref, ni ** 2 / n_ref, n_ref, temp))
    e = np.logspace(2, 6, 241)
    mu = np.asarray(mob.canali(np.full_like(e, mu_l), e, car, temp, cset), float)
    v = mu * e
    fig, axs = _figure(1, 2, figsize=WIDE)
    a, b = axs[0]
    a.loglog(e, v, color=BLUE if car == "n" else MAGENTA, label="Canali")
    a.loglog(e, mu_l * e, color=GREY, ls=ps.DASHES[3], label=r"$\mu_L E$")
    a.axhline(vs, color=GREY, ls=ps.DASHES[1], lw=ps.LW_THIN, label=TX(f"$v_s$ = ${_sci(vs, 3)}$ cm/s"))
    a.set_xlim(1e2, 1e6)
    a.set_ylim(1e4, 3e7)
    a.set_xlabel(r"Electric field $E$ (V/cm)")
    a.set_ylabel(r"Drift velocity $v$ (cm/s)")
    a.legend(fontsize=7, loc="lower right")
    ps.panel_label(a, "a", x=0.03, y=0.95)
    b.semilogx(e, mu, color=BLUE if car == "n" else MAGENTA)
    b.axhline(mu_l, color=GREY, ls=ps.DASHES[3], lw=ps.LW_THIN)
    b.set_xlim(1e2, 1e6)
    b.set_ylim(0, mu_l * 1.1)
    b.set_xlabel(r"Electric field $E$ (V/cm)")
    b.set_ylabel(r"Mobility $\mu$ (cm$^2$/V s)")
    ps.panel_label(b, "b", x=0.03, y=0.15)
    fig.suptitle(TX(f"{'Electrons' if car == 'n' else 'Holes'}, {temp:g} K, $N$ = ${_sci(n_ref)}$ cm$^{{-3}}$, set "
                    f"{SN(cset)}: $\\mu_L$ = {mu_l:.0f} cm$^2$/V s, $\\beta$ = {beta:.3g}"), fontsize=8)
    fig.data = {"E": e, "v": v, "mu": mu, "mu_low": mu_l, "beta": float(beta), "v_sat": float(vs)}
    fig.readout = [("Low-field mobility", f"{mu_l:.0f} cm²/V s"), ("Saturation velocity", f"{_chip(vs)} cm/s"),
                   ("Canali exponent β", f"{float(beta):.3g}")]
    return fig
