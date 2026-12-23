"""Playground: the one studio page that runs the solver live (every other page only reads result files).

p-n diode: drift-diffusion (dd.sweep on dd.plan_diode, constant mobility, SRH) -> bands with quasi-Fermi levels,
carriers, field, current split and the J-V point. MOS capacitor: equilibrium Poisson (mos.quasi_static) -> C-V with
the gate-voltage marker and the band bending. Solves are cached with st.cache_data on the slider values; meshes are
coarser than the figure scripts' (stated on the page). Every curve is computed by the package; none is entered by hand.
"""
import math

import numpy as np
import streamlit as st

from drift_diffusion_tcad import paperstyle as ps
from drift_diffusion_tcad.constants import get_constants
from drift_diffusion_tcad.materials import get_material
from drift_diffusion_tcad.studio.loader import explain, fig_ax, show

MODE = "codata2022"
DIODE_NODES = 401          # make_figures F13 uses 801
DIODE_LENGTH = 4e-4        # cm (the plan diode, 4 um)
V_GRID = np.round(np.arange(-2.0, 0.8 + 1e-9, 0.05), 4)
MOS_NSI, MOS_NOX = 250, 20  # mos_mesh defaults 400 / 40
VG_GRID = np.round(np.arange(-5.0, 5.0 + 1e-9, 0.05), 4)
TAUS = {"off (ideal diode)": None, "1 us": 1e-6, "10 ns": 1e-8, "1 ns": 1e-9}

c = get_constants(MODE)
Eg = get_material("Si", c).Eg.value
P_COL, N_COL = ps.PALETTE[1], ps.PALETTE[0]     # holes / p side magenta, electrons / n side blue


def sci(x, d=2):
    return f"{x:.{d}e}".replace("e+0", "e").replace("e-0", "e-").replace("e+", "e")


@st.cache_data(show_spinner="Solving the diode at every bias on the grid ...", max_entries=64)
def diode_run(log_na: float, log_nd: float, tau_key: str):
    """dd.sweep over V_GRID (forward from 0 V, then reverse from 0 V). Returns plain arrays."""
    from drift_diffusion_tcad.dd import constant_models, plan_diode, sweep
    from drift_diffusion_tcad.poisson.equilibrium1d import vbi

    NA, ND = 10.0 ** log_na, 10.0 ** log_nd
    k = np.arcsinh(DIODE_LENGTH / 2 / (2e-8 * DIODE_NODES / 2))
    dev = plan_diode(DIODE_NODES, NA=NA, ND=ND, length=DIODE_LENGTH, k=k, junction="node")
    models = constant_models(TAUS[tau_key])
    fwd = V_GRID[V_GRID >= 0]
    rev = V_GRID[V_GRID < 0][::-1]
    rs = sweep(dev, "anode", fwd, c, models=models, step=0.05)
    rs = sweep(dev, "anode", rev, c, models=models, step=0.05)[::-1] + rs
    return {"x": dev.mesh.x.copy(), "Nd": dev.Nd.copy(), "Na": dev.Na.copy(), "V": V_GRID.copy(),
            "J": np.array([r.current["anode"] for r in rs]),
            "psi": np.array([r.state.psi for r in rs]), "n": np.array([r.state.n for r in rs]),
            "p": np.array([r.state.p for r in rs]), "Jn": np.array([r.Jn for r in rs]),
            "Jp": np.array([r.Jp for r in rs]), "iters": np.array([r.iterations for r in rs]),
            "vbi": float(vbi(dev, c))}


def _stack(t_ox_nm, log_n, sub):
    from drift_diffusion_tcad.mos.analytic import MOSStack, closed_forms
    N = 10.0 ** log_n
    cf = closed_forms(MOSStack(t_ox=t_ox_nm * 1e-7, N_sub=N, sub_type=sub), c)
    t_body = max(1e-4, 3 * cf["W_max"] + 20 * cf["L_D"])     # body several L_D beyond W_max (MOSStack docstring)
    stack = MOSStack(t_ox=t_ox_nm * 1e-7, N_sub=N, sub_type=sub, t_body=t_body)
    return stack, closed_forms(stack, c)


@st.cache_data(show_spinner="Solving the C-V curve ...", max_entries=64)
def mos_run(t_ox_nm: float, log_n: float, sub: str):
    from drift_diffusion_tcad.mos.quasi_static import mos_cv
    stack, cf = _stack(t_ox_nm, log_n, sub)
    cv = mos_cv(stack, VG_GRID, c, n_si=MOS_NSI, n_ox=MOS_NOX)
    return {"V": np.asarray(cv.V), "lf": np.asarray(cv.C_lf) / cv.C_ox, "hf": np.asarray(cv.C_hf) / cv.C_ox,
            "psi_s": np.asarray(cv.psi_s), "Cox": float(cv.C_ox), "cf": {k: float(v) for k, v in cf.items()}}


@st.cache_data(show_spinner=False, max_entries=256)
def mos_state(t_ox_nm: float, log_n: float, sub: str, vg: float):
    """Potential profile at one gate voltage, continued from flat band in 0.1 V steps."""
    from drift_diffusion_tcad.mos.quasi_static import MOSCapacitor1D
    stack, cf = _stack(t_ox_nm, log_n, sub)
    cap = MOSCapacitor1D(stack, c, n_si=MOS_NSI, n_ox=MOS_NOX)
    v0 = cf["V_FB"]
    for vv in np.linspace(v0, vg, max(1, math.ceil(abs(vg - v0) / 0.1)) + 1):
        cap.solve(float(vv))
    n, p = cap._carriers(cap.psi)
    return {"x": cap.mesh.x.copy(), "psi": cap.psi.copy(), "iif": cap.iif, "n": n, "p": p, "psi_s": cap.psi_s,
            "psib": float(cap.psib)}


def shade_regions(ax, x_um):
    """Light tint behind the p side (magenta) and n side (blue)."""
    ax.axvspan(x_um[0], 0.0, color=ps.tint(P_COL, 0.08), zorder=0, lw=0)
    ax.axvspan(0.0, x_um[-1], color=ps.tint(N_COL, 0.08), zorder=0, lw=0)


st.title("Playground")
st.caption(f"constants mode: {c.mode} | n_i source: {c.sources.get('ni', '')} | live solver runs (the other pages read "
           "stored result files)")
explain(st, "Move a slider and the real solver in this package recomputes the device. Nothing here is a stored "
            "picture or a textbook formula: each curve is a fresh numerical solution.")
device = st.radio("device", ["p-n diode", "MOS capacitor"], horizontal=True, key="device",
                  label_visibility="collapsed")

# ---------------------------------------------------------------------------------------------- diode
if device == "p-n diode":
    explain(st, "A 4 um silicon diode: p-type on the left, n-type on the right. Forward voltage (positive) lowers the "
                "barrier between the sides and current rises exponentially; reverse voltage raises it and only a tiny "
                "leakage flows.")
    left, right = st.columns([1, 3])
    with left:
        log_na = st.slider("p side doping N_A, log10(cm^-3)", 14.0, 19.0, 16.0, 0.25, key="na",
                           help="acceptor atoms per cm^3 on the left side")
        log_nd = st.slider("n side doping N_D, log10(cm^-3)", 14.0, 19.0, 17.0, 0.25, key="nd",
                           help="donor atoms per cm^3 on the right side")
        V = st.select_slider("applied voltage V (V)", options=[float(v) for v in V_GRID], value=0.4, key="va",
                             help="voltage on the p side; the n side is grounded")
        tau_key = st.selectbox("carrier lifetime (SRH recombination)", list(TAUS), index=2, key="tau",
                               help="shorter lifetime = more recombination in the junction = more current at low V")
        zoom = st.checkbox("zoom on the junction (+-1 um)", value=False, key="zoom")
    d = diode_run(log_na, log_nd, tau_key)
    k = int(np.argmin(np.abs(d["V"] - V)))
    x_um = d["x"] * 1e4
    psi, n, p = d["psi"][k], d["n"][k], d["p"][k]
    phin = psi - c.Vt * np.log(n / c.ni)
    phip = psi + c.Vt * np.log(p / c.ni)
    xm = 0.5 * (d["x"][1:] + d["x"][:-1])
    E = -np.diff(psi) / np.diff(d["x"])
    net = d["Nd"] - d["Na"]
    rho = p - n + net
    dep = np.abs(rho) > 0.1 * np.maximum(np.abs(net), 1.0)
    J = d["J"][k]
    fwd = (d["V"] > 0.05) & (d["J"] > 0)
    slope = None
    if V >= 0.1 and k + 1 < d["V"].size and d["J"][k - 1] > 0 and d["J"][k + 1] > 0:
        slope = 1e3 * (d["V"][k + 1] - d["V"][k - 1]) / (math.log10(d["J"][k + 1]) - math.log10(d["J"][k - 1]))
    with right:
        m = st.columns(4)
        m[0].metric("current density J (A/cm^2)", sci(J, 3))
        m[1].metric("built-in potential V_bi (V)", f"{d['vbi']:.3f}")
        m[2].metric("peak field (kV/cm)", f"{np.max(np.abs(E)) / 1e3:.1f}")
        m[3].metric("local slope (mV/decade)", f"{slope:.1f}" if slope else "-",
                    help="59.5 = ideal diode (n = 1); 119 = recombination-dominated (n = 2)")
        r1 = st.columns(2)
        with r1[0]:
            fig, ax = fig_ax()
            shade_regions(ax, x_um)
            if dep.any():
                ax.axvspan(x_um[dep].min(), x_um[dep].max(), color=ps.tint(ps.PALETTE[5], 0.12), zorder=0, lw=0,
                           label="space-charge region")
            ax.plot(x_um, -psi + Eg / 2, color=ps.PALETTE[5], lw=1.4, label="$E_c$")
            ax.plot(x_um, -psi - Eg / 2, color=ps.PALETTE[5], lw=1.4, label="$E_v$")
            ax.plot(x_um, -psi, color=ps.PALETTE[5], ls=ps.DASHES[3], lw=ps.LW_THIN, label="$E_i$")
            ax.plot(x_um, -phin, color=N_COL, lw=1.2, label=r"$E_{Fn}$ (electrons)")
            ax.plot(x_um, -phip, color=P_COL, ls=ps.DASHES[1], lw=1.2, label=r"$E_{Fp}$ (holes)")
            ax.set_xlabel(r"position $x$ ($\mu$m)")
            ax.set_ylabel("energy (eV)")
            ax.set_title(f"Band diagram at V = {V:+.2f} V", fontsize=9)
            ax.legend(frameon=False, fontsize=6.5, ncol=2, loc="upper right")
            if zoom:
                ax.set_xlim(-1, 1)
            show(st, fig)
        with r1[1]:
            fig, ax = fig_ax()
            shade_regions(ax, x_um)
            ax.semilogy(x_um, n, color=N_COL, lw=1.2, label="electrons $n$")
            ax.semilogy(x_um, p, color=P_COL, ls=ps.DASHES[1], lw=1.2, label="holes $p$")
            ax.semilogy(x_um, np.maximum(np.abs(net), 1.0), color=ps.PALETTE[5], ls=ps.DASHES[3], lw=ps.LW_THIN,
                        label=r"$|N_D - N_A|$")
            ax.set_ylim(max(1.0, min(n.min(), p.min()) / 10), max(n.max(), p.max()) * 10)
            ax.set_xlabel(r"position $x$ ($\mu$m)")
            ax.set_ylabel(r"density (cm$^{-3}$)")
            ax.set_title("Carriers", fontsize=9)
            ax.legend(frameon=False, fontsize=6.5, loc="lower right")
            if zoom:
                ax.set_xlim(-1, 1)
            show(st, fig)
        r2 = st.columns(2)
        with r2[0]:
            fig, ax = fig_ax()
            shade_regions(ax, x_um)
            ax.plot(xm * 1e4, E / 1e3, color=ps.PALETTE[3], lw=1.2)
            ax.axhline(0, color=ps.PALETTE[5], lw=ps.LW_THIN)
            ax.set_xlabel(r"position $x$ ($\mu$m)")
            ax.set_ylabel("electric field (kV/cm)")
            ax.set_title("Electric field (peaks at the junction)", fontsize=9)
            if zoom:
                ax.set_xlim(-1, 1)
            show(st, fig)
        with r2[1]:
            fig, ax = fig_ax()
            shade_regions(ax, x_um)
            ax.plot(xm * 1e4, d["Jn"][k], color=N_COL, lw=1.2, label="electron current")
            ax.plot(xm * 1e4, d["Jp"][k], color=P_COL, ls=ps.DASHES[1], lw=1.2, label="hole current")
            ax.plot(xm * 1e4, d["Jn"][k] + d["Jp"][k], color=ps.PALETTE[5], lw=1.0, label="total")
            ax.set_xlabel(r"position $x$ ($\mu$m)")
            ax.set_ylabel(r"current density (A/cm$^2$)")
            ax.set_title("Who carries the current", fontsize=9)
            ax.legend(frameon=False, fontsize=6.5)
            if zoom:
                ax.set_xlim(-1, 1)
            show(st, fig)
    fig, ax = fig_ax()
    fig.set_size_inches(ps.DOUBLE, 2.4)
    ax.semilogy(d["V"], np.abs(d["J"]), color=ps.PALETTE[0], lw=1.2, label="|J| (simulated, this device)")
    if fwd.sum() >= 2:
        v0, j0 = d["V"][fwd][0], d["J"][fwd][0]
        vv = d["V"][d["V"] >= v0]
        ax.semilogy(vv, j0 * np.exp((vv - v0) / c.Vt), color=ps.PALETTE[2], ls=ps.DASHES[1], lw=ps.LW_THIN,
                    label=f"{math.log(10) * c.Vt * 1e3:.1f} mV/decade guide")
    ax.semilogy([d["V"][k]], [max(abs(J), 1e-30)], ls="none", marker="o", ms=7, color=ps.PALETTE[1],
                label=f"you are here: {V:+.2f} V")
    ax.set_ylim(max(np.abs(d["J"]).min() / 10, 1e-16), np.abs(d["J"]).max() * 10)
    ax.set_xlabel("applied voltage $V$ (V)")
    ax.set_ylabel(r"$|J|$ (A/cm$^2$)")
    ax.set_title("Current-voltage curve (log scale)", fontsize=9)
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    show(st, fig)
    with st.expander("How to read these plots"):
        st.markdown(
            "- **Band diagram**: electrons roll downhill on $E_c$, holes float uphill on $E_v$. At 0 V both "
            "quasi-Fermi levels are one flat line. Under bias they split, and the split equals the applied voltage.\n"
            "- **Carriers**: on each side the majority carrier equals the doping; the minority carrier is tiny. "
            "Forward bias injects minority carriers across the junction (the bump that decays away from it).\n"
            "- **Field**: the depletion region holds uncovered dopant charge, which makes a field peaked at the "
            "junction. Reverse bias widens it; heavier doping narrows it and makes it stronger.\n"
            "- **Current split**: far from the junction the majority carrier carries the current; the total is "
            "the same everywhere (charge is conserved).\n"
            "- **I-V**: a straight line on the log plot means exponential growth; 59.5 mV per decade is the ideal "
            "diode, 119 mV per decade means junction recombination dominates.")
    st.caption(f"Model: drift-diffusion, Boltzmann statistics, constant mobility 400/200 cm^2/Vs, SRH lifetime "
               f"{tau_key}, 300 K, {c.mode} constants. Mesh: {DIODE_NODES} sinh-graded nodes (coarser than the "
               f"801 of the figure scripts, for speed). E_c, E_v drawn at E_i +- E_g/2 with E_g = {Eg} eV from the "
               f"materials registry. Grid: {V_GRID[0]:g} to {V_GRID[-1]:g} V in 0.05 V steps, solved once per "
               f"doping and lifetime, then cached.")

# ---------------------------------------------------------------------------------------------- MOS
else:
    explain(st, "A metal gate on thin oxide on silicon. The gate voltage pushes or pulls charge at the silicon "
                "surface, and the capacitance tells you which: holes piled up (accumulation), surface emptied "
                "(depletion), or a thin electron layer formed (inversion; this is how a MOSFET channel turns on).")
    left, right = st.columns([1, 3])
    with left:
        t_ox = st.slider("oxide thickness (nm)", 2.0, 50.0, 10.0, 0.5, key="tox")
        log_n = st.slider("substrate doping, log10(cm^-3)", 14.0, 18.0, 17.0, 0.25, key="nsub")
        sub = st.radio("substrate type", ["p", "n"], horizontal=True, key="sub",
                       help="p-type inverts at positive gate voltage, n-type at negative")
        vg = st.select_slider("gate voltage V_G (V)", options=[float(v) for v in VG_GRID], value=1.0, key="vg")
    m = mos_run(t_ox, log_n, sub)
    s = mos_state(t_ox, log_n, sub, vg)
    cf = m["cf"]
    kg = int(np.argmin(np.abs(m["V"] - vg)))
    sgn = 1.0 if sub == "p" else -1.0
    u = sgn * s["psi_s"]
    if u < -c.Vt:
        regime = "accumulation"
    elif u < cf["phi_F"]:
        regime = "depletion"
    elif u < 2 * cf["phi_F"]:
        regime = "weak inversion"
    else:
        regime = "strong inversion"
    with right:
        mm = st.columns(5)
        mm[0].metric("regime at V_G", regime)
        mm[1].metric("C_ox (nF/cm^2)", f"{m['Cox'] * 1e9:.1f}")
        mm[2].metric("flat band V_FB (V)", f"{cf['V_FB']:.2f}")
        mm[3].metric("threshold V_T (V)", f"{cf['V_T']:.2f}", help="closed form (delta-depletion), mos.analytic")
        mm[4].metric("band bending psi_s (V)", f"{s['psi_s']:+.3f}")
        r = st.columns(2)
        with r[0]:
            fig, ax = fig_ax()
            if sub == "p":
                spans = ((-5, cf["V_FB"], "accumulation"), (cf["V_FB"], cf["V_T"], "depletion"),
                         (cf["V_T"], 5, "inversion"))
            else:
                spans = ((cf["V_FB"], 5, "accumulation"), (cf["V_T"], cf["V_FB"], "depletion"),
                         (-5, cf["V_T"], "inversion"))
            tints = {"accumulation": ps.PALETTE[4], "depletion": ps.PALETTE[5], "inversion": ps.PALETTE[2]}
            for a, b, lab in spans:
                a, b = max(a, -5), min(b, 5)
                if b > a:
                    ax.axvspan(a, b, color=ps.tint(tints[lab], 0.10), lw=0, zorder=0)
                    ax.text((a + b) / 2, 0.04, lab, ha="center", fontsize=6.5, color=ps.PALETTE[5])
            ax.plot(m["V"], m["lf"], color=ps.PALETTE[0], lw=1.2, label="low frequency")
            ax.plot(m["V"], m["hf"], color=ps.PALETTE[1], ls=ps.DASHES[1], lw=1.2, label="high frequency")
            ax.axvline(vg, color=ps.PALETTE[3], lw=ps.LW_THIN)
            ax.plot([m["V"][kg]] * 2, [m["lf"][kg], m["hf"][kg]], ls="none", marker="o", ms=6, color=ps.PALETTE[3])
            ax.set_xlim(-5, 5)
            ax.set_ylim(0, 1.08)
            ax.set_xlabel("gate voltage $V_G$ (V)")
            ax.set_ylabel(r"$C / C_{ox}$")
            ax.set_title(f"C-V curve (marker at V_G = {vg:+.2f} V)", fontsize=9)
            ax.legend(frameon=False, fontsize=6.5, loc="center left" if sub == "p" else "center right")
            show(st, fig)
            if not (-5 <= cf["V_T"] <= 5):
                st.caption(f"V_T = {cf['V_T']:.2f} V lies off this +-5 V window: thinner oxide or lighter doping "
                           "brings it back.")
        x_nm = s["x"] * 1e7
        iif = s["iif"]
        xmax = min(x_nm[-1], max(4 * cf["W_max"] * 1e7, 50.0))
        with r[1]:
            fig, ax = fig_ax()
            ax.axvspan(x_nm[0], 0.0, color=ps.tint(ps.PALETTE[5], 0.18), lw=0, zorder=0)
            ax.text(x_nm[0] / 2, 0.9, "oxide", transform=ax.get_xaxis_transform(), ha="center", fontsize=7,
                    color=ps.PALETTE[5])
            si = slice(iif, None)
            ax.plot(x_nm[si], -s["psi"][si] + Eg / 2, color=ps.PALETTE[5], lw=1.4, label="$E_c$")
            ax.plot(x_nm[si], -s["psi"][si] - Eg / 2, color=ps.PALETTE[5], lw=1.4, label="$E_v$")
            ax.plot(x_nm[si], -s["psi"][si], color=ps.PALETTE[5], ls=ps.DASHES[3], lw=ps.LW_THIN, label="$E_i$")
            ax.plot(x_nm[: iif + 1], -s["psi"][: iif + 1], color=ps.PALETTE[3], lw=1.0,
                    label="potential in oxide")
            ax.plot([x_nm[si][0], xmax], [0, 0], color=ps.PALETTE[2], ls=ps.DASHES[2], lw=1.0, label="$E_F$ (body)")
            pad = 0.04 * (xmax - x_nm[0])
            ax.plot([x_nm[0] - pad, x_nm[0]], [-vg, -vg], color=ps.PALETTE[0], lw=2.5, label="gate Fermi level")
            ax.set_xlim(x_nm[0] - pad, xmax)
            ax.set_xlabel("depth from the Si/SiO$_2$ interface (nm)")
            ax.set_ylabel("energy (eV)")
            ax.set_title(f"Band bending: {regime}", fontsize=9)
            ax.legend(frameon=False, fontsize=6, loc="best")
            show(st, fig)
        fig, ax = fig_ax()
        fig.set_size_inches(ps.DOUBLE, 2.2)
        sim = s["x"] >= 0
        ax.semilogy(x_nm[sim], np.maximum(s["n"][sim], 1e-10), color=N_COL, lw=1.2, label="electrons $n$")
        ax.semilogy(x_nm[sim], np.maximum(s["p"][sim], 1e-10), color=P_COL, ls=ps.DASHES[1], lw=1.2,
                    label="holes $p$")
        ax.axhline(10 ** log_n, color=ps.PALETTE[5], ls=ps.DASHES[3], lw=ps.LW_THIN, label="substrate doping")
        ax.set_xlim(0, xmax)
        lo = max(1e-2, min(s["n"][sim].min(), s["p"][sim].min()) / 10)
        ax.set_ylim(lo, max(s["n"][sim].max(), s["p"][sim].max(), 10 ** log_n) * 10)
        ax.set_xlabel("depth from the Si/SiO$_2$ interface (nm)")
        ax.set_ylabel(r"density (cm$^{-3}$)")
        ax.set_title("Carriers near the surface", fontsize=9)
        ax.legend(frameon=False, fontsize=7, loc="lower right")
        show(st, fig)
    with st.expander("How to read these plots"):
        st.markdown(
            "- **C-V**: the oxide and the silicon surface act like two capacitors in series. In accumulation the "
            "surface charge sits right at the oxide, so C = C_ox. In depletion a layer of silicon empties and adds a "
            "second, smaller capacitor in series, so C drops. In inversion electrons (p-type) gather at the surface: "
            "at low frequency they follow the signal and C returns to C_ox; at high frequency they cannot, and C "
            "stays at its minimum.\n"
            "- **Band bending**: the bands bend near the surface by psi_s. When they bend so far that the surface "
            "looks like the opposite doping type (psi_s past 2 phi_F), the surface is inverted.\n"
            "- **Carriers**: the inversion layer is a few nm thick; that thin sheet is the channel of a MOSFET.")
    st.caption(f"Model: equilibrium Poisson-Boltzmann MOS (D5), ideal gate (phi_ms = 0, no oxide charge), HF = "
               f"Brews, {c.mode} constants, 300 K. Mesh: {MOS_NOX} oxide cells and {MOS_NSI} silicon nodes "
               f"(coarser than the 40 / 400 default, for speed). C-V on {VG_GRID[0]:g} to {VG_GRID[-1]:g} V in 0.05 V "
               f"steps, cached per stack. V_FB and V_T are the delta-depletion closed forms (mos.analytic).")
