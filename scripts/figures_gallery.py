"""
scripts/figures_gallery.py

The README gallery figures F15-F24, added in the 2026-12-20 polish pass on top of the plan's F10-F14. They are drawn by
scripts/make_figures.py (same paper style, same report, same caption checks); this file only holds the drawing
functions. Every curve comes from the package's public functions or from the stored DEVSIM and measured data in
tests/data; caption numbers are recomputed and checked on each run, against the value and tolerance the matching test
in tests/ uses.

  F15  a p-n junction at 0.6 V forward bias: bands with quasi-Fermi levels, carriers, field, current split
  F16  diode current vs DEVSIM on DEVSIM's own 465 nodes (fixture b1_diode_f128), with the relative difference
  F17  agreement with DEVSIM over every 1D drift-diffusion golden table and the AC capacitance (one picture)
  F18  MOS capacitor: HF C-V vs Berman and Kerr's measured gate, and the charge in accumulation, depletion, inversion
  F19  MOS C-V vs frequency (AC small-signal solve): the LF to HF change as minority carriers stop following
  F20  mobility in depth: Klaassen vs Sproul and Green's measured minority-electron mobility 275-375 K, and the drift
       velocity saturating at high field (Canali)
  F21  junction capacitance vs reverse bias and the Mott-Schottky line that gives the doping back
  F22  2D: potential in the implant-repo masked structure, and the difference from DEVSIM on the same 12960 nodes
  F23  process file to device: an implant-repo structure file, the device built from it, and its I-V
  F24  mesh convergence: second-order error for Poisson and coupled drift-diffusion (manufactured solutions)
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for _p in (ROOT / "src", ROOT / "tests"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from drift_diffusion_tcad import paperstyle as ps
from drift_diffusion_tcad.figures import Check

DATA = ROOT / "tests" / "data"
EG = 1.12          # textbook band gap, used only to draw E_c and E_v (as in F11)
P = ps.PALETTE


def _fill_regions(ax, xp_um, xn_um, alpha=1.0):
    """Shade the depletion region between -xp and xn."""
    ax.axvspan(xp_um, xn_um, color=ps.tint(P[4], 0.18 * alpha), lw=0, zorder=0)


# ------------------------------------------------------------------------------------------------- F15
def f15():
    from drift_diffusion_tcad.constants import get_constants
    from drift_diffusion_tcad.dd import constant_models, plan_diode, sweep

    c = get_constants("codata2022")
    k = np.arcsinh(4e-4 / 2 / (2e-8 * 400))
    dev = plan_diode(801, length=4e-4, k=k, junction="node")
    V = [0.0, 0.3, 0.6]
    rs = sweep(dev, "anode", V, c, models=constant_models(1e-8), step=0.02)
    r = rs[-1]
    x = dev.mesh.x * 1e4
    psi, n, p = r.state.psi, r.state.n, r.state.p
    phin, phip = r.state.quasi_fermi(c)
    xm = 0.5 * (x[1:] + x[:-1])
    E = -np.diff(psi) / np.diff(dev.mesh.x)
    # depletion edges at 0.6 V from the abrupt-junction formula (shading only)
    NA, ND = 1e16, 1e17
    Vb = c.Vt * math.log(NA * ND / c.ni ** 2)
    W = math.sqrt(2 * c.eps_si_abs * (Vb - 0.6) / c.q * (1 / NA + 1 / ND)) * 1e4
    xp, xn = -W * ND / (NA + ND), W * NA / (NA + ND)

    fig, axs = plt.subplots(2, 2, figsize=ps.figsize(ps.DOUBLE, 0.62), sharex=True, layout="constrained")
    (a, b), (cc, d) = axs
    for ax in axs.ravel():
        _fill_regions(ax, xp, xn)
        ax.set_xlim(-1.0, 1.0)
    a.plot(x, -psi + EG / 2, color=P[0], label="$E_c$, $E_v$")
    a.plot(x, -psi - EG / 2, color=P[0])
    a.plot(x, -phin, color=P[1], ls=ps.DASHES[1], label="$E_{Fn}$ (electrons)")
    a.plot(x, -phip, color=P[2], ls=ps.DASHES[2], label="$E_{Fp}$ (holes)")
    a.fill_between([], [], [], color=ps.tint(P[4], 0.18), label="depletion region")
    a.set_ylabel("Energy $E$ (eV)")
    a.set_ylim(-1.1, 0.7)
    a.legend(frameon=False, fontsize=7, loc="center", ncol=2, bbox_to_anchor=(0.5, 0.40))
    a.text(0.03, 0.52, "p side", fontsize=8, transform=a.transAxes)
    a.text(0.85, 0.52, "n side", fontsize=8, transform=a.transAxes)
    ps.panel_label(a, "a")
    b.semilogy(x, n, color=P[1], label="electrons $n$")
    b.semilogy(x, p, color=P[2], ls=ps.DASHES[1], label="holes $p$")
    b.semilogy(x, np.abs(dev.net), color=P[5], ls=ps.DASHES[3], lw=ps.LW_THIN, label=r"$|N_D-N_A|$")
    b.set_ylim(1e3, 1e20)
    b.set_ylabel(r"Density $n$, $p$ (cm$^{-3}$)")
    b.legend(frameon=False, fontsize=7, loc="lower left")
    ps.panel_label(b, "b")
    cc.plot(xm, np.abs(E) / 1e3, color=P[0])
    cc.set_ylabel(r"Field $|E|$ (kV/cm)")
    cc.set_xlabel(r"Position $x$ ($\mu$m)")
    ps.panel_label(cc, "c")
    Jn, Jp = np.asarray(r.Jn), np.asarray(r.Jp)
    Jt = r.current["anode"]
    d.plot(xm, np.abs(Jn) / abs(Jt), color=P[1], label="electron current")
    d.plot(xm, np.abs(Jp) / abs(Jt), color=P[2], ls=ps.DASHES[1], label="hole current")
    d.plot(xm, np.abs(Jn + Jp) / abs(Jt), color=P[5], ls=ps.DASHES[3], lw=ps.LW_THIN, label="total")
    d.set_ylim(0, 1.3)
    d.set_ylabel(r"Share $|J|/J_{total}$")
    d.set_xlabel(r"Position $x$ ($\mu$m)")
    d.legend(frameon=False, fontsize=7, loc="center right", bbox_to_anchor=(1.0, 0.45))
    ps.panel_label(d, "d")
    split = float(phip[0] - phin[-1])
    tot = np.abs(Jn + Jp)
    checks = [Check("quasi-Fermi split across the device (V)", split, 0.6, 1e-9, absolute=True,
                    source="contacts: phi_p(anode) - phi_n(cathode) = applied bias"),
              Check("total current constant along x (max rel dev)", float(np.max(np.abs(tot / abs(Jt) - 1))), 0.0,
                    1e-6, absolute=True, source="continuity in steady state (D3 face-current test, 1e-10 class)")]
    return fig, checks, (f"plan diode 1e16/1e17, 4 um, 801 sinh nodes, mu 400/200, tau 1e-8 s, 0.6 V, codata2022; "
                         f"J = {Jt:.4e} A/cm^2")


# ------------------------------------------------------------------------------------------------- F16
def _devsim_package_sweep(variant, fx):
    from drift_diffusion_tcad import dd
    from drift_diffusion_tcad.constants import get_constants
    from drift_diffusion_tcad.devsim_mesh import devsim_diode_device, devsim_step_doping, mesh_points
    from drift_diffusion_tcad.mesh.grid1d import Mesh1D
    from drift_diffusion_tcad.physics.models import ModelSet
    from drift_diffusion_tcad.structure import Contact, Device1D

    c = get_constants("devsim_parity")
    if variant == "diode_1d":
        dev = devsim_diode_device(variant)
    else:                                   # 1 um diode: DEVSIM's own line list from the fixture
        x = mesh_points([ln for ln in fx["mesh"]["lines"]])
        Nd, Na = devsim_step_doping(x, xj=1e-4 / 2)
        dev = Device1D(Mesh1D(x), Nd, Na, contacts=[Contact("top", 0), Contact("bot", x.size - 1)])
    models = ModelSet(mobility="constant", recombination=("srh",), tau_n=1e-8, tau_p=1e-8)
    out, guess = [], None
    for V in fx["bias"]:
        r = dd.solve_bias_1d(dev, {"top": V, "bot": 0.0}, c, models=models, guess=guess)
        guess = r
        out.append(r.current["top"])
    return dev, np.array(out)


def f16():
    from golden import load_fixture

    fig, (a, b) = plt.subplots(1, 2, figsize=ps.figsize(ps.DOUBLE, 0.4), layout="constrained")
    worst = {}
    for i, (name, variant, lab) in enumerate((("b1_diode_f128", "diode_1d", r"0.1 $\mu$m diode (465 nodes)"),
                                              ("b1_diode_1um_f128", "diode_1d_1um", r"1 $\mu$m diode (4651 nodes)"))):
        fx = load_fixture(name, "devsim_parity")
        _, J = _devsim_package_sweep(variant, fx)
        V = np.asarray(fx["bias"], float)
        Jd = np.array([cur["top"] for cur in fx["current"]], float)
        ok = V > 0
        a.semilogy(V[ok], J[ok], color=P[i], ls=ps.DASHES[i], label=f"this package, {lab}")
        a.semilogy(V[ok], Jd[ok], ls="none", marker=ps.MARKERS[i], color=P[i], markerfacecolor="white",
                   markeredgewidth=0.7, markersize=5, label="DEVSIM 2.13" if i == 0 else None)
        rel = np.abs(J[ok] / Jd[ok] - 1)
        b.semilogy(V[ok], np.maximum(rel, 1e-17), color=P[i], ls=ps.DASHES[i], marker=ps.MARKERS[i],
                   markerfacecolor="white", markeredgewidth=0.7, label=lab)
        low = rel < 1e-17
        if low.any():
            b.plot(V[ok][low], np.full(int(low.sum()), 1e-17), ls="none", marker="v", color=P[i], markersize=4,
                   label=r"below $10^{-17}$ (drawn at $10^{-17}$)")
        worst[name] = float(rel.max())
    b.axhline(1e-9, color=P[5], ls=ps.DASHES[1], lw=ps.LW_THIN, label=r"test gate $10^{-9}$")
    b.axhline(2.2e-16, color=P[5], ls=ps.DASHES[3], lw=ps.LW_THIN, label="double-precision rounding")
    b.set_ylim(4e-18, 1e-4)
    a.set_xlabel("Voltage $V$ (V)")
    a.set_ylabel(r"Current density $J$ (A/cm$^2$)")
    a.legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(0.0, 0.92))
    ps.panel_label(a, "a")
    b.set_xlabel("Voltage $V$ (V)")
    b.set_ylabel(r"Relative difference $|J/J_{\mathrm{DEVSIM}}-1|$")
    b.legend(frameon=False, fontsize=7, loc="upper right")
    ps.panel_label(b, "b")
    checks = [Check(f"worst rel diff {k}", v, 0.0, 1e-9, absolute=True, source="test_dd_devsim_parity T9a (1e-9)")
              for k, v in worst.items()]
    return fig, checks, "DEVSIM diode_1d.py devices, devsim_parity constants, constant mobility, SRH tau 1e-8 s"


# ------------------------------------------------------------------------------------------------- F17
def f17():
    import importlib.util

    from golden import load_golden

    spec = importlib.util.spec_from_file_location("devsim_parity_report", ROOT / "scripts" / "devsim_parity_report.py")
    rep = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rep)
    groups = load_golden("g3_b1_const").meta["groups"]
    rows = []
    for name, gp in groups.items():
        if gp["prec"] != "ext":
            continue
        rr, _ = rep.run_group(name, gp, quick=True)
        kind = {"b1": "DEVSIM diode", "d3": "plan diode"}.get(gp["case"])
        if kind is None:
            kind = "n-type bar" if "resn" in name else ("p-type bar" if "resp" in name else "DEVSIM diode")
        mob = {"const": "constant", "masetti": "Masetti", "ct": "Caughey-Thomas"}.get(gp["mob"], gp["mob"])
        mob = mob.replace("masetti_canali_eq2", "Masetti + Canali (eq 2)").replace("masetti_canali_tableI",
                                                                                   "Masetti + Canali (Table I)")
        extra = []
        if int(gp["auger"]):
            extra.append("Auger")
        if gp["case"] == "d3":
            extra.append({1e30: "no SRH", 1e-8: r"$\tau$ 1e-8", 1e-5: r"$\tau$ 1e-5"}.get(float(gp["tau"]), ""))
            extra.append("CODATA" if gp["mode"] == "codata" else "DEVSIM constants")
        lab = f"{kind}: {mob}" + (f" ({', '.join(e for e in extra if e)})" if extra else "")
        rows.append((lab, rr[0][2], "current"))
    acr = rep.ac_group(quick=True)
    if acr is not None:
        rows.append(("AC: junction capacitance at 1 Hz", acr, "capacitance"))
    rows = rows[::-1]
    fig, ax = plt.subplots(figsize=(ps.DOUBLE, 0.19 * len(rows) + 0.7), layout="constrained")
    y = np.arange(len(rows))
    vals = np.array([r[1] for r in rows])
    cols = [P[1] if r[2] == "capacitance" else P[0] for r in rows]
    ax.hlines(y, 1e-17, vals, color=[ps.tint(cc, 0.45) for cc in cols], lw=1.6)
    ax.scatter(vals, y, color=cols, s=14, zorder=3)
    ax.axvline(1e-9, color=P[5], ls=ps.DASHES[1], lw=ps.LW_THIN)
    ax.axvline(2.2e-16, color=P[5], ls=ps.DASHES[3], lw=ps.LW_THIN)
    ax.text(1.3e-9, len(rows) - 0.1, "test gate", fontsize=7, color=P[5], va="bottom")
    ax.text(2.6e-16, len(rows) - 0.1, "double-precision rounding", fontsize=7, color=P[5], va="bottom")
    ax.set_xscale("log")
    ax.set_xlim(1e-17, 1e-7)
    ax.set_ylim(-0.6, len(rows) + 0.6)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=7)
    ax.tick_params(axis="y", which="minor", left=False, right=False)
    ax.set_xlabel("Worst relative difference from DEVSIM 2.13")
    worst = float(vals.max())
    checks = [Check("worst rel diff over all groups", worst, 0.0, 1e-9, absolute=True,
                    source="PARITY.md gate T9a (1e-9)"),
              Check("number of golden groups compared", len(rows) - (acr is not None), 20, 0, absolute=True,
                    source="research/1219/golden g3_meta.json, extended precision groups")]
    return fig, checks, f"{len(rows)} comparisons, coarsest DEVSIM mesh of each golden group; worst {worst:.2e}"


# ------------------------------------------------------------------------------------------------- F18
def _berman_kerr():
    """Measured HF C-V and the test's two stated calibrations (tests/test_mos_measured.py, same code path)."""
    from drift_diffusion_tcad.constants import get_constants
    from drift_diffusion_tcad.mos import quasi_static as qs
    from drift_diffusion_tcad.mos.analytic import MOSStack

    c = get_constants("codata2022")
    area = math.pi * (521e-4 / 2) ** 2
    rows = [ln for ln in (DATA / "measured" / "berman_kerr_1974_fig4_27.csv").read_text().splitlines()
            if ln and not ln.startswith("#")][1:]
    d = np.array([[float(v) for v in ln.split(",")] for ln in rows])
    Vm, Cm = d[:, 0], d[:, 1] * 1e-12

    def curve(tox, V, mode="brews"):
        st = MOSStack(t_ox=tox, N_sub=4.55e15, sub_type="n", phi_ms=0.0, t_body=4e-4)
        r = qs.mos_cv(st, np.atleast_1d(V), c, hf_mode=mode)
        return r.C_hf * area, r.C_lf * area

    tox = c.eps_ox_abs / 6.5e-8
    for _ in range(30):
        f0 = curve(tox, Vm[-1])[0][0] - Cm[-1]
        f1 = curve(tox * 1.001, Vm[-1])[0][0] - Cm[-1]
        step = f0 * tox * 0.001 / (f1 - f0)
        tox -= step
        if abs(step) < 1e-15:
            break
    cox = c.eps_ox_abs / tox * area
    vf = np.linspace(-6, 6, 241)
    cf, clf = curve(tox, vf)
    best = None
    for vfb in np.linspace(-0.8, 0.2, 1001):
        dev = (np.interp(Vm - vfb, vf, cf) - Cm) / cox
        e = float(np.max(np.abs(dev)))
        if best is None or e < best[0]:
            best = (e, float(vfb))
    return {"Vm": Vm, "Cm": Cm, "tox": tox, "cox": cox, "vf": vf, "cf": cf, "clf": clf, "err": best[0], "vfb": best[1]}


def f18():
    from drift_diffusion_tcad.constants import get_constants
    from drift_diffusion_tcad.mos.analytic import MOSStack
    from drift_diffusion_tcad.mos.quasi_static import MOSCapacitor1D

    bk = _berman_kerr()
    fig, axs = plt.subplots(1, 3, figsize=ps.figsize(ps.DOUBLE, 0.36), gridspec_kw={"width_ratios": [1.25, 1, 1]},
                            layout="constrained")
    a, b, cc = axs
    a.plot(bk["vf"] + bk["vfb"], bk["clf"] * 1e12, color=P[5], ls=ps.DASHES[3], lw=ps.LW_THIN,
           label="model, low frequency")
    a.plot(bk["vf"] + bk["vfb"], bk["cf"] * 1e12, color=P[0], label="model, high frequency")
    a.plot(bk["Vm"], bk["Cm"] * 1e12, ls="none", marker="o", color=P[1], markerfacecolor="white",
           markeredgewidth=0.6, markersize=3.2, label="Berman and Kerr 1974")
    a.set_xlim(-4.5, 4.5)
    a.set_ylim(0, 160)
    a.set_xlabel("Gate voltage $V_G$ (V)")
    a.set_ylabel("Capacitance $C$ (pF)")
    a.legend(frameon=False, fontsize=6, loc="lower right", handlelength=1.6)
    a.text(-4.3, 46, "inversion", fontsize=7, color=P[5])
    a.text(1.2, 146, "accumulation", fontsize=7, color=P[5])
    ps.panel_label(a, "a", y=0.98)

    c = get_constants("codata2022")
    stack = MOSStack(t_ox=10e-7, N_sub=1e17, sub_type="p", phi_ms=0.0, Qf=0.0)
    cap = MOSCapacitor1D(stack, c)
    names = (("accumulation", -1.5), ("depletion", 0.6), ("inversion", 2.5))
    for k, (nm, vg) in enumerate(names):
        cap.solve(vg)
        x = cap.mesh.x
        si = x >= 0
        n, p = cap._carriers(cap.psi)
        b.semilogy(x[si] * 1e7, n[si], color=P[k], ls=ps.DASHES[k], lw=ps.LW + 0.6, label=f"{nm}, {vg:+g} V")
        b.semilogy(x[si] * 1e7, p[si], color=P[k], ls=ps.DASHES[k], lw=ps.LW_THIN)
        cc.plot(x[si] * 1e7, -cap.psi[si] + EG / 2, color=P[k], ls=ps.DASHES[k], label=f"{nm}")
        cc.plot(x[si] * 1e7, -cap.psi[si] - EG / 2, color=P[k], ls=ps.DASHES[k])
    b.set_xlim(0, 60)
    b.set_ylim(1e2, 1e21)
    b.set_xlabel("Depth $x$ into Si (nm)")
    b.set_ylabel(r"Carrier density (cm$^{-3}$)")
    from matplotlib.lines import Line2D
    handles, labels = b.get_legend_handles_labels()
    handles += [Line2D([], [], color="k", lw=ps.LW + 0.6), Line2D([], [], color="k", lw=ps.LW_THIN)]
    labels += ["electrons $n$ (thick)", "holes $p$ (thin)"]
    b.legend(handles, labels, frameon=False, fontsize=6, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2,
             handlelength=1.6, columnspacing=1.0)
    ps.panel_label(b, "b", x=0.88, y=0.95)
    cc.axvspan(-10, 0, color=ps.tint(P[5], 0.12), lw=0)
    cc.text(-5, 0.7, "oxide", fontsize=7, color=P[5], ha="center", va="center", rotation=90)
    cc.axhline(0, color=P[5], lw=ps.LW_THIN, ls=ps.DASHES[3])
    cc.text(58, 0.06, "$E_F$ (body)", fontsize=7, color=P[5], ha="right")
    cc.set_xlim(-10, 60)
    cc.set_ylim(-1.4, 1.6)
    cc.set_xlabel("Depth $x$ (nm)")
    cc.set_ylabel(r"Band edges $E_c$, $E_v$ (eV)")
    ps.panel_label(cc, "c", x=0.86)
    checks = [Check("max |C_model - C_meas| / C_ox", bk["err"], 0.0, 0.03, absolute=True,
                    source="test_mos_measured T11 gate (3 %)"),
              Check("t_ox from the accumulation point (A)", bk["tox"] * 1e8, 532.7, 0.5, absolute=True,
                    source="test_bk_calibration")]
    return fig, checks, (f"(a) n 4.55e15, gate 521 um, t_ox {bk['tox'] * 1e8:.1f} A, V_FB shift {bk['vfb']:+.3f} V; "
                         f"(b,c) p 1e17, 10 nm, codata2022")


# ------------------------------------------------------------------------------------------------- F19
def f19():
    from drift_diffusion_tcad.ac.mos_ac import mos_ac_cv
    from drift_diffusion_tcad.constants import get_constants
    from drift_diffusion_tcad.mos.analytic import MOSStack
    from drift_diffusion_tcad.mos.quasi_static import mos_cv

    c = get_constants("codata2022")
    stack = MOSStack(t_ox=10e-7, N_sub=1e17, sub_type="p", phi_ms=0.0, Qf=0.0)
    V = np.linspace(-2.0, 3.0, 101)
    freqs = np.array([1e-6, 1e-4, 1e-3, 1e-2, 1e-1, 1e3])
    r = mos_ac_cv(stack, V, c, freqs, lifetime=(1e-6, 1e-6))
    qs = mos_cv(stack, V, c)
    cox = r.C_ox
    fig, ax = plt.subplots(figsize=ps.figsize(ps.ONEHALF, 0.62), layout="constrained")
    cmap = matplotlib.colormaps["viridis"]
    for j, f in enumerate(freqs):
        col = cmap(0.05 + 0.85 * j / (len(freqs) - 1))   # slow (dark violet) to fast (yellow-green), equal steps
        exp = round(math.log10(f))
        # the slowest curves overlap the quasi-static limit: draw them widest, so the faster ones stay visible on top
        ax.plot(V, r.C[:, j] / cox, color=col, lw=ps.LW + 1.3 * (1 - j / (len(freqs) - 1)), zorder=2 + j,
                label=f"$10^{{{exp}}}$ Hz")
    ax.plot(qs.V, qs.C_lf / cox, color="k", ls=ps.DASHES[3], lw=1.0, zorder=10, label="quasi-static limits")
    ax.plot(qs.V, qs.C_hf / cox, color="k", ls=ps.DASHES[3], lw=1.0, zorder=10)
    ax.set_xlabel("Gate voltage $V_G$ (V)")
    ax.set_ylabel(r"Capacitance ratio $C/C_\mathrm{ox}$")
    ax.set_ylim(0, 1.05)
    ax.legend(ncol=1, loc="lower left", title="AC solve, frequency")
    lo = float(np.max(np.abs(r.C[:, 0] - qs.C_lf)) / cox)
    hi = float(np.max(np.abs(r.C[:, -1] - qs.C_hf)) / cox)
    checks = [Check("lowest frequency vs quasi-static LF (max / C_ox)", lo, 0.0, 1e-3, absolute=True,
                    source="D8 limit gate (LF limit)"),
              Check("highest frequency vs Brews HF (max / C_ox)", hi, 0.0, 2e-2, absolute=True,
                    source="D8 limit gate (HF limit; Brews' rule vs full AC differ near onset)")]
    return fig, checks, "MOS p 1e17, 10 nm, tau 1e-6 s, constant mobility defaults, codata2022"


# ------------------------------------------------------------------------------------------------- F20
def f20():
    from drift_diffusion_tcad.physics import mobility as mob

    with open(DATA / "measured" / "sproul1991_tableI.csv") as fh:
        rows = [r for r in csv.reader(fh) if r and not r[0].startswith("#")]
    head, rows = rows[0], rows[1:]
    col = {k: i for i, k in enumerate(head)}
    get = lambda k: np.array([float(r[col[k]]) for r in rows])
    T, NA, D, uD = get("T_K"), get("NA_cm3"), get("Dn_cm2s"), get("u_Dn_cm2s")
    Vt = 1.380649e-23 * T / 1.602176634e-19
    mu_m, u_m = D / Vt, uD / Vt
    fig, (a, b) = plt.subplots(1, 2, figsize=ps.figsize(ps.DOUBLE, 0.4), layout="constrained")
    Ns = np.logspace(13.8, 16.8, 80)
    cmap = ps.ramp_cmap()
    temps = sorted(set(T))
    for k, t in enumerate(temps):
        colr = cmap(0.3 + 0.7 * k / (len(temps) - 1))
        a.semilogx(Ns, [mob.klaassen("n", 1.0, n, 1e3, n, t) for n in Ns], color=colr, label=f"{t:.0f} K")
        m = T == t
        a.errorbar(NA[m], mu_m[m], yerr=u_m[m], fmt="o", color=colr, markerfacecolor="white", markersize=3.2,
                   markeredgewidth=0.6, elinewidth=0.5, capsize=1.5)
    mu = np.array([mob.klaassen("n", 1.0, a_, 1e3, a_, t) for a_, t in zip(NA, T)])
    chi2 = float(np.mean(((mu - mu_m) / u_m) ** 2))
    a.set_xlabel(r"Acceptor doping $N_A$ (cm$^{-3}$)")
    a.set_ylabel(r"Minority-electron mobility $\mu_n$ (cm$^2$/V s)")
    a.legend(frameon=False, fontsize=7, ncol=1, loc="upper right", title="Klaassen (lines)", title_fontsize=7)
    a.text(0.03, 0.05, "points: Sproul and Green 1991", transform=a.transAxes, fontsize=7)
    ps.panel_label(a, "a", x=0.03, y=0.15)
    E = np.logspace(2, 6, 200)
    for k, (car, dop, lab) in enumerate((("n", "phosphorus", "electrons"), ("p", "boron", "holes"))):
        mu0 = float(np.ravel(mob.masetti(1e15, car, dop))[0])
        v = mob.drift_velocity(mu0, E, car)
        b.loglog(E, v, color=P[k], ls=ps.DASHES[k], label=f"{lab} (Canali)")
        b.loglog(E, mu0 * E, color=P[k], ls=ps.DASHES[3], lw=ps.LW_THIN)
    b.set_ylim(1e4, 3e7)
    b.set_xlabel(r"Electric field $E$ (V/cm)")
    b.set_ylabel(r"Drift velocity $v$ (cm/s)")
    b.text(3e3, 1.5e5, r"dotted: $v=\mu E$ (no saturation)", fontsize=7, color=P[5])
    b.legend(frameon=False, fontsize=7, loc="lower right")
    ps.panel_label(b, "b")
    vs = float(np.ravel(mob.drift_velocity(float(np.ravel(mob.masetti(1e15, "n", "phosphorus"))[0]), 1e6, "n"))[0])
    checks = [Check("Klaassen vs Sproul chi^2/N", chi2, 0.16, 0.01, absolute=True,
                    source="test_mobility_measured (models run 0.16; gate < 1)"),
              Check("electron velocity at 1 MV/cm (cm/s)", vs, 1.0e7, 0.1, source="Canali saturation ~1e7 cm/s")]
    return fig, checks, "Klaassen 'species' set; Canali eq 2 at 300 K with Masetti mu_low at 1e15"


# ------------------------------------------------------------------------------------------------- F21
def f21():
    from drift_diffusion_tcad.ac.small_signal import junction_capacitance
    from drift_diffusion_tcad.constants import get_constants
    from drift_diffusion_tcad.dd import plan_diode
    from drift_diffusion_tcad.poisson.equilibrium1d import vbi

    c = get_constants("codata2022")
    NA, ND = 1e16, 1e17
    dev = plan_diode(400, NA=NA, ND=ND, length=4e-4)
    Vr = np.linspace(0.0, -5.0, 11)
    Cr, _ = junction_capacitance(dev, c, Vr, f=1.0)
    Vf = np.round(np.arange(0.0, 0.551, 0.05), 3)
    Cf, _ = junction_capacitance(dev, c, Vf, f=1.0)
    y = 1.0 / Cr ** 2
    slope, icept = np.polyfit(Vr, y, 1)
    N_fit = -2.0 / (c.q * c.eps_si_abs * slope)
    V0 = -icept / slope
    fig, (a, b) = plt.subplots(1, 2, figsize=ps.figsize(ps.DOUBLE, 0.4), layout="constrained")
    a.plot(Vr, Cr * 1e9, color=P[0], marker="o", markerfacecolor="white", markeredgewidth=0.6,
               label="reverse: depletion charge")
    a.plot(Vf, Cf * 1e9, color=P[1], ls=ps.DASHES[1], marker="s", markerfacecolor="white", markeredgewidth=0.6,
               label="forward: stored minority carriers")
    a.set_xlabel("Voltage $V$ (V)")
    a.set_ylabel(r"Capacitance $C$ at 1 Hz (nF/cm$^2$)")
    a.set_ylim(0, None)
    a.legend(frameon=False, fontsize=7, loc="upper left")
    ps.panel_label(a, "a", x=0.9, y=0.12)
    Vl = np.linspace(V0, Vr[-1], 50)
    b.plot(Vr, y / 1e15, ls="none", marker="o", color=P[0], markerfacecolor="white", markeredgewidth=0.6,
           label="AC solve")
    b.plot(Vl, np.polyval([slope, icept], Vl) / 1e15, color=P[1], ls=ps.DASHES[1], lw=ps.LW_THIN,
           label=rf"straight line: $N$ = {N_fit / 1e15:.3f}$\times10^{{15}}$ cm$^{{-3}}$")
    b.set_xlabel("Voltage $V$ (V)")
    b.set_ylabel(r"Inverse square $1/C^2$ ($10^{15}$ cm$^4$/F$^2$)")
    b.set_xlim(-5.3, 1.0)
    b.set_ylim(0, None)
    b.legend(frameon=False, fontsize=7, loc="upper right")
    ps.panel_label(b, "b", y=0.12)
    N_eff = NA * ND / (NA + ND)
    checks = [Check("doping from 1/C^2 slope vs N_A N_D/(N_A+N_D)", N_fit, N_eff, 2e-3,
                    source="depletion approximation (example 03: -0.01 %)"),
              Check("intercept vs V_bi - 2U_T (V)", V0, vbi(dev, c) - 2 * c.Vt, 5e-3, absolute=True,
                    source="Mott-Schottky intercept with the majority-tail correction")]
    return fig, checks, "plan diode 1e16/1e17, 4 um, 400 nodes, AC small-signal at 1 Hz, codata2022"


# ------------------------------------------------------------------------------------------------- F22
def f22(tmpdir=None):
    import tempfile

    import integration2d_case as case

    from drift_diffusion_tcad.constants import get_constants
    from drift_diffusion_tcad.mesh.grid2d import Mesh2D
    from drift_diffusion_tcad.poisson.equilibrium2d import solve_equilibrium_2d
    from drift_diffusion_tcad.structure2d import Contact2D, Device2D

    c = get_constants("codata2022")
    fx = json.loads((DATA / "devsim" / "integration2d_same_mesh.json").read_text())
    with tempfile.TemporaryDirectory() as td:
        xd, yd, Nd, Na, info = case.device_doping(Path(td))
    m = Mesh2D(xd, yd)
    top = [m.index(i, 0) for i in range(len(xd)) if case.CONTACT_X[0] - 1e-12 <= xd[i] <= case.CONTACT_X[1] + 1e-12]
    sub = [m.index(i, len(yd) - 1) for i in range(len(xd))]
    dev = Device2D(m, Nd, Na, [Contact2D("n", top), Contact2D("sub", sub)])
    r = solve_equilibrium_2d(dev, c)
    ref = np.array(fx["psi_ij_flat"]).reshape(len(xd), len(yd))
    diff = np.abs(r.psi - ref)
    X, Y = np.meshgrid(xd * 1e4, yd * 1e4, indexing="ij")
    fig, (a, b) = plt.subplots(1, 2, figsize=ps.figsize(ps.DOUBLE, 0.38), layout="constrained")
    pm = a.pcolormesh(X, Y, r.psi, cmap=ps.ramp_cmap(), shading="gouraud", rasterized=True)
    fig.colorbar(pm, ax=a, label=r"Potential $\psi$ (V)", pad=0.02)
    net = Nd - Na
    a.contour(X, Y, net, levels=[0.0], colors="k", linewidths=0.6)
    a.contour(X, Y, r.psi, levels=8, colors="white", linewidths=0.3, alpha=0.8)
    a.axvline(0, color="k", lw=ps.LW_THIN, ls=ps.DASHES[3])
    a.set_ylim(0.3, 0)
    a.set_xlabel(r"Position $x$ ($\mu$m, mask edge at 0)")
    a.set_ylabel(r"Depth $y$ ($\mu$m)")
    a.text(0.03, 0.05, "black: junction\nwhite: equal potential", transform=a.transAxes,
           fontsize=6.5, va="bottom")
    ps.panel_label(a, "a", x=0.03, y=0.95)
    from matplotlib.colors import LogNorm
    pm2 = b.pcolormesh(X, Y, np.maximum(diff, 1e-18), cmap="viridis", shading="nearest",
                       norm=LogNorm(1e-17, 1e-13), rasterized=True)
    fig.colorbar(pm2, ax=b, label=r"Difference $|\psi - \psi_{\mathrm{DEVSIM}}|$ (V)", pad=0.02)
    b.set_ylim(Y.max(), 0)
    b.set_xlabel(r"Position $x$ ($\mu$m)")
    b.set_ylabel(r"Depth $y$ ($\mu$m)")
    b.text(0.02, 0.05, f"{len(xd) * len(yd)} nodes, worst {diff.max():.1e} V", transform=b.transAxes, fontsize=7,
           color="white")
    ps.panel_label(b, "b")
    for ax in (a, b):
        ax.tick_params(which="both", direction="out")
    checks = [Check("worst |psi - DEVSIM| on 12960 nodes (V)", diff.max(), 0.0, 1e-12, absolute=True,
                    source="test_integration_devsim_same_mesh (1e-12 V)"),
              Check("donor dose after remap / before", info["donor_dose_per_cm_dst"] / info["donor_dose_per_cm_src"],
                    1.0, 1e-12, source="test_integration_devsim_same_mesh (1e-12)")]
    return fig, checks, "arsenic 1e15 through a mask edge into p 1e16; 81 x 160 nodes; DEVSIM 2.13 same nodes, codata2022"


# ------------------------------------------------------------------------------------------------- F23
def f23():
    from drift_diffusion_tcad import read_structure
    from drift_diffusion_tcad.constants import get_constants
    from drift_diffusion_tcad.dd import sweep
    from drift_diffusion_tcad.mesh.grid1d import Mesh1D

    c = get_constants("devsim_parity")
    H = DATA / "handoff"
    sd = read_structure(H / "diode_B30k")
    xj = sd.junction_depths()[0]
    x = np.concatenate([np.arange(0, 0.6e-4 + 1e-12, 2e-7), 0.6e-4 + np.linspace(0, 1.4e-4, 300)[1:]])
    dev = sd.to_device1d(Mesh1D(x))
    V = np.round(np.arange(0.0, 0.5 + 1e-9, 0.05), 3)
    res = sweep(dev, "top", V, c, step=0.05)
    J = np.array([r.current["top"] for r in res])
    ref = json.loads((H / "devsim_diode_results.json").read_text())["file (nominal)"]
    psi0 = res[0].state.psi
    fig, (a, b, cc) = plt.subplots(1, 3, figsize=ps.figsize(ps.DOUBLE, 0.33), layout="constrained")
    a.semilogy(sd.x * 1e4, sd.species["boron"], color=P[1], label="boron, file")
    a.semilogy(sd.x * 1e4, np.maximum(sd.donors, 1), color=P[0], ls=ps.DASHES[1], label="donors, file")
    a.semilogy(dev.mesh.x * 1e4, np.abs(dev.net), color=P[5], ls=ps.DASHES[3], lw=ps.LW_THIN,
               label="net, device mesh")
    a.plot([xj * 1e4, xj * 1e4], [1e14, 1e20], color=P[5], lw=ps.LW_THIN)
    a.text(xj * 1e4 - 0.02, 3e14, "$x_j$", fontsize=7, ha="right", va="center")
    a.set_xlim(0, 1.0)
    a.set_ylim(1e14, 1e22)
    a.set_xlabel(r"Depth $x$ ($\mu$m)")
    a.set_ylabel(r"Doping (cm$^{-3}$)")
    a.legend(frameon=False, fontsize=6.5, loc="upper right")
    ps.panel_label(a, "a", x=0.03, y=0.95)
    b.plot(dev.mesh.x * 1e4, -psi0 + EG / 2, color=P[0], label="$E_c$")
    b.plot(dev.mesh.x * 1e4, -psi0 - EG / 2, color=P[0], ls=ps.DASHES[1], label="$E_v$")
    b.axhline(0, color=P[2], ls=ps.DASHES[2], label="$E_F$")
    b.set_xlim(0, 1.0)
    b.set_ylim(-1.1, 1.6)
    b.set_xlabel(r"Depth $x$ ($\mu$m)")
    b.set_ylabel("Energy $E$ at 0 V (eV)")
    b.legend(frameon=False, fontsize=6.5, loc="upper right", ncol=3, handlelength=1.5)
    ps.panel_label(b, "b", x=0.04, y=0.12)
    cc.semilogy(V[1:], J[1:], color=P[0], label="this package")
    cc.semilogy([0.5], [ref["I05_A_cm2"]], ls="none", marker="o", color=P[1], markerfacecolor="white",
                markersize=5, markeredgewidth=0.7, label="DEVSIM, same file")
    cc.set_xlabel("Voltage $V$ (V)")
    cc.set_ylabel(r"Current density $J$ (A/cm$^2$)")
    cc.legend(frameon=False, fontsize=6.5, loc="upper left")
    ps.panel_label(cc, "c", x=0.86, y=0.12)
    checks = [Check("x_j (nm) vs DEVSIM run", xj * 1e7, ref["xj_nm"], 0.05, absolute=True,
                    source="tests/data/handoff/devsim_diode_results.json"),
              Check("built-in drop (V) vs DEVSIM", psi0[-1] - psi0[0], ref["Vbi_V"], 1e-6, absolute=True,
                    source="devsim_diode_results.json (test_integration_handoff 1e-6)"),
              Check("J(0.5 V) vs DEVSIM", J[-1], ref["I05_A_cm2"], 1e-6,
                    source="devsim_diode_results.json (test_integration_handoff 1e-9 on DEVSIM nodes)")]
    return fig, checks, "implant repo file diode_B30k (B 30 keV), devsim_parity constants, constant mobility, SRH"


# ------------------------------------------------------------------------------------------------- F24
def f24():
    import sympy as sp
    import test_mms_dd as tdd
    import test_mms_poisson as tpo

    from drift_diffusion_tcad.dd.newton import newton_solve

    x = sp.symbols("x")
    psi = 4 * sp.tanh((x - sp.Rational(1, 2)) / sp.Rational(1, 10)) + sp.Rational(3, 10) * sp.sin(3 * x)
    C = sp.exp(psi) - sp.exp(-psi) - tpo.LAM ** 2 * sp.diff(psi, x, 2)
    mms = (sp.lambdify(x, psi, "numpy"), sp.lambdify(x, C, "numpy"))
    Ns = np.array([20, 40, 80, 160, 320, 640])
    ep = np.array([tpo.run(np.linspace(0, 1, N + 1), mms)[0] for N in Ns])
    fpsi, fn, fp, fC, fSpsi, fSn, fSp = tdd._coupled_mms()
    errs = []
    for N in Ns:
        xn = np.linspace(0, 1, N + 1)
        s = tdd._system(xn, fC(xn))
        s.source = (fSpsi(xn), fSn(xn), fSp(xn))
        ex = (fpsi(xn), fn(xn), fp(xn))
        pert = 1 + 0.05 * np.sin(7 * np.pi * xn)
        z = s.pack(ex[0] * pert, ex[1] * pert, ex[2] * pert)
        z, _ = newton_solve(s, z, *ex, tol=1e-12)
        u, n, p = s.unpack(z, *ex)
        errs.append([np.max(np.abs(u - ex[0])), np.max(np.abs(n / ex[1] - 1)), np.max(np.abs(p / ex[2] - 1))])
    errs = np.array(errs)
    h = 1.0 / Ns
    fig, ax = plt.subplots(figsize=ps.figsize(ps.ONEHALF, 0.62), layout="constrained")
    ax.loglog(h, ep, color=P[0], marker="o", markerfacecolor="white", markeredgewidth=0.6,
              label=r"Poisson: $\psi$")
    for k, (lab, ls) in enumerate(((r"drift-diffusion: $\psi$", 1), ("drift-diffusion: $n$ (relative)", 2),
                                   ("drift-diffusion: $p$ (relative)", 3))):
        ax.loglog(h, errs[:, k], color=P[k + 1], ls=ps.DASHES[ls], marker=ps.MARKERS[k + 1],
                  markerfacecolor="white", markeredgewidth=0.6, label=lab)
    ref = ep[-1] * (h / h[-1]) ** 2
    ax.loglog(h, ref * 0.3, color=P[5], ls=ps.DASHES[3], lw=ps.LW_THIN, label="slope 2")
    from matplotlib.ticker import NullFormatter
    ax.xaxis.set_minor_formatter(NullFormatter())
    from matplotlib.ticker import FixedLocator, FuncFormatter
    ax.xaxis.set_major_locator(FixedLocator([2e-3, 5e-3, 1e-2, 2e-2, 5e-2]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlabel("Cell size $h$ (scaled units)")
    ax.set_ylabel(r"Largest error $\epsilon$")
    ax.legend(loc="upper left")
    order = lambda e: float(np.polyfit(np.log(h[-3:]), np.log(e[-3:]), 1)[0])
    checks = [Check("Poisson order (last 3 meshes)", order(ep), 2.0, 0.1, absolute=True,
                    source="test_mms_poisson (>= 1.9)")]
    checks += [Check(f"drift-diffusion order, {nm}", order(errs[:, k]), 2.0, 0.1, absolute=True,
                     source="test_mms_dd (>= 1.9)") for k, nm in enumerate(("psi", "n", "p"))]
    return fig, checks, "manufactured solutions in scaled units, uniform meshes N = 20 ... 640"


GALLERY = {"F15_junction_forward_bias": f15, "F16_diode_vs_devsim": f16, "F17_devsim_agreement": f17,
           "F18_mos_measured_and_charge": f18, "F19_mos_cv_frequency": f19, "F20_mobility_measured_and_field": f20,
           "F21_junction_capacitance": f21, "F22_2d_potential_vs_devsim": f22, "F23_process_file_to_device": f23,
           "F24_mesh_convergence": f24}
