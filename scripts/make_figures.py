"""
scripts/make_figures.py

Regenerates the device figures F10-F14 (tcad-plan vol1 ch04, appB; gate V5) from the package's public functions,
in the process repos' paper style (`drift_diffusion_tcad.paperstyle`, an identical copy of theirs). Each figure is
written as a 300 dpi PNG and a PDF without creation date (pdf/), and each records its caption numbers as checks:
the value the package computes, the value the plan's caption quotes, and the tolerance. The text report (stdout,
and --report FILE) lists per figure the checks and, per curve, point count, x and y extent and the sum of y to six
significant digits, so V5 diffs numbers, not pixels (fonts rasterise differently across machines).

  F10  Bernoulli kernel vs a 110-digit mpmath reference (kernels.bernoulli)
  F11  abrupt p-n 1e16/1e17 equilibrium: bands and |E| with the depletion triangles (poisson.equilibrium1d)
  F12  MOS C-V, LF and HF (mos.quasi_static, D5): drawn when the module is present, else listed as skipped
  F13  diode ideality from the drift-diffusion solver (dd.sweep): SRH off and tau 1e-8 s, 4 um plan diode
  F14  low-field mobility vs doping: Masetti (P, As, B) and Caughey-Thomas (physics.mobility)
  F15-F24  the README gallery (scripts/figures_gallery.py): junction at forward bias, DEVSIM agreement, MOS vs
           measured data and vs frequency, mobility vs measured data and at high field, junction capacitance, 2D map
           vs DEVSIM, process file to device, mesh convergence

Run from a checkout:  python scripts/make_figures.py [--outdir DIR] [--report FILE] [--only F10,F14]
Exit status 1 when any caption check fails. Set PAPERSTYLE_USETEX=1 to typeset with LaTeX.
"""
from __future__ import annotations

import argparse
import math
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC = os.path.join(_ROOT, "src")
if os.path.isdir(_SRC) and _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from drift_diffusion_tcad import paperstyle as ps
from drift_diffusion_tcad.figures import Check, curve_report


# ------------------------------------------------------------------------------------------------- F10
def f10():
    import mpmath as mp

    from drift_diffusion_tcad.kernels.bernoulli import bernoulli_pair

    mags = np.logspace(-12, 4, 321)
    x = np.concatenate((-mags[::-1], [0.0], mags))
    B, D = bernoulli_pair(x)
    mp.mp.dps = 110
    Br, Dr = np.empty_like(x), np.empty_like(x)
    for i, v in enumerate(x):
        t = mp.mpf(float(v))
        if t == 0:
            Br[i], Dr[i] = 1.0, -0.5
            continue
        e = mp.expm1(t)
        b = t / e
        Br[i] = float(b)
        Dr[i] = float((e - t * mp.exp(t)) / e ** 2)
    with np.errstate(all="ignore"):
        relB = np.abs(B - Br) / np.maximum(np.abs(Br), 1e-300)
        relD = np.abs(D - Dr) / np.maximum(np.abs(Dr), 1e-300)
    okB, okD = Br > 1e-300, np.abs(Dr) > 1e-300
    Bm, _ = bernoulli_pair(-x)
    ident = np.abs(B - Bm + x)
    fig, ax = plt.subplots(1, 3, figsize=ps.figsize(ps.DOUBLE, 0.36), layout="constrained")
    xs = np.linspace(-40.0, 40.0, 1601)
    Bs, Ds = bernoulli_pair(xs)
    ax[0].semilogy(xs, Bs, color=ps.PALETTE[0], label="$B(x)$")
    ax[0].semilogy(xs, np.abs(Ds), color=ps.PALETTE[1], ls=ps.DASHES[1], label="$|B'(x)|$")
    for sx in (-37.0, 37.0):
        ax[0].axvline(sx, color=ps.PALETTE[5], ls=ps.DASHES[3], lw=ps.LW_THIN)
    ax[0].plot([], [], color=ps.PALETTE[5], ls=ps.DASHES[3], lw=ps.LW_THIN, label=r"branch seams $\pm 37$")
    ax[0].set_xlim(-40, 40)
    ax[0].set_ylim(1e-17, 1e4)
    ax[0].set_xlabel("Argument $x$")
    ax[0].set_ylabel("$B(x)$, $|B'(x)|$")
    ax[0].legend(loc="lower left", fontsize=7)
    ps.panel_label(ax[0], "a", x=0.03, y=0.95)
    floor = 4e-18                                  # exact (zero-error) points are drawn in a band at this height

    def error_panel(a, rel, ok, color, name, letter):
        keep = ok & (x != 0)
        xa, ra = np.abs(x[keep]), rel[keep]
        nz = ra > 0
        a.semilogx(xa[nz], ra[nz], color=color, ls="none", marker=".", markersize=2.0)
        a.semilogx(xa[~nz], np.full(int((~nz).sum()), floor), color=ps.PALETTE[5], ls="none", marker="|", markersize=3.0,
                   markeredgewidth=0.4)
        a.axhline(1.2e-17, color=ps.PALETTE[5], ls=ps.DASHES[3], lw=ps.LW_THIN)
        a.text(0.97, 0.19, "exact (0)", transform=a.transAxes, ha="right", va="bottom", fontsize=7, color=ps.PALETTE[5])
        a.set_yscale("log")
        a.set_ylim(2e-18, 3e-14)
        a.set_yticks([1e-17, 1e-16, 1e-15, 1e-14])
        a.set_xlabel("Magnitude $|x|$")
        a.set_ylabel(f"Relative error in ${name}$")
        ps.panel_label(a, letter, x=0.03, y=0.95)

    error_panel(ax[1], relB, okB, ps.PALETTE[0], "B", "b")
    error_panel(ax[2], relD, okD, ps.PALETTE[2], "B'", "c")
    checks = [
        Check("max rel err B", relB[okB].max(), 2.22e-16, 1.0, source="ch04 fig:F10 caption, appB (bound: <= 2x)"),
        Check("max rel err B'", relD[okD].max(), 8.38e-15, 1.0, source="ch04 fig:F10 caption (bound: <= 2x)"),
        Check("max identity err", ident.max(), 1.78e-15, 1.0, source="ch04 fig:F10 caption (bound: <= 2x)"),
        Check("non-finite values", float(np.sum(~np.isfinite(B)) + np.sum(~np.isfinite(D))), 0.0, 0.0,
              absolute=True, source="ch04 fig:F10: kernel raises no FP exception on the grid"),
    ]
    # bounds: the caption numbers are maxima; a kernel at most twice as large passes (tol 1.0 relative above),
    # and smaller is better, so replace the symmetric test by an upper bound
    for c in checks[:3]:
        c.ok = c.value <= 2.0 * c.quoted
    return fig, checks, "Bernoulli kernel vs 110-digit mpmath on [-1e4, 1e4] (643 points)"


# ------------------------------------------------------------------------------------------------- F11
def f11():
    from drift_diffusion_tcad.constants import get_constants
    from drift_diffusion_tcad.mesh.grid1d import Mesh1D, node_doping, plan_sinh_nodes
    from drift_diffusion_tcad.poisson.equilibrium1d import gauss_field, solve_equilibrium_1d, vbi
    from drift_diffusion_tcad.structure import Contact, Device1D

    c = get_constants("codata2022")
    NA, ND = 1e16, 1e17
    x = plan_sinh_nodes(4e-4, 1201, 0.70e-7, True)
    mesh = Mesh1D(x)
    Nd = node_doping(mesh, lambda s: np.where(s > 0, ND, 0.0))
    Na = node_doping(mesh, lambda s: np.where(s < 0, NA, 0.0))
    dev = Device1D(mesh, Nd, Na, [Contact("anode", 0), Contact("cathode", x.size - 1)])
    r = solve_equilibrium_1d(dev, c)
    j = int(np.argmin(np.abs(x)))
    Emax = abs(gauss_field(r, dev, c, j))
    Vb = vbi(dev, c)
    psi = r.state.psi
    Eg = 1.12
    E = np.abs(-np.diff(psi) / np.diff(x))
    xm = 0.5 * (x[1:] + x[:-1])

    def tri(V):
        W = math.sqrt(2 * c.eps_si_abs * V / c.q * (1 / NA + 1 / ND))
        xp, xn = W * ND / (NA + ND), W * NA / (NA + ND)
        Em = c.q * NA * xp / c.eps_si_abs
        return np.array([-xp, 0, xn]) * 1e4, np.array([0, Em, 0])

    fig, (a, b) = plt.subplots(1, 2, figsize=ps.figsize(ps.DOUBLE, 0.4), layout="constrained")
    a.plot(x * 1e4, -psi + Eg / 2, color=ps.PALETTE[0], label="$E_c$")
    a.plot(x * 1e4, -psi, color=ps.PALETTE[5], ls=ps.DASHES[3], lw=ps.LW_THIN, label="$E_i$")
    a.plot(x * 1e4, -psi - Eg / 2, color=ps.PALETTE[1], ls=ps.DASHES[1], label="$E_v$")
    a.plot(x * 1e4, 0 * x, color=ps.PALETTE[2], ls=ps.DASHES[2], label="$E_F$")
    a.set_xlim(-1, 1)
    a.set_xlabel(r"Position $x$ ($\mu$m)")
    a.set_ylabel("Energy $E$ (eV)")
    a.set_ylim(-1.15, 1.25)
    a.legend(frameon=False, ncol=2, loc="upper right", fontsize=7)
    ps.panel_label(a, "a")
    b.plot(xm * 1e4, E / 1e3, color=ps.PALETTE[0], label="numerical")
    tx, ty = tri(Vb)
    b.plot(tx, ty / 1e3, color=ps.PALETTE[1], ls=ps.DASHES[1], lw=ps.LW_THIN, label=r"depletion, $V_{bi}$")
    tx, ty = tri(Vb - 2 * c.Vt)
    b.plot(tx, ty / 1e3, color=ps.PALETTE[3], ls=ps.DASHES[3], lw=ps.LW_THIN, label=r"depletion, $V_{bi}-2kT/q$")
    b.set_xlim(-0.4, 0.55)
    b.set_ylim(0, 52)
    b.set_xlabel(r"Position $x$ ($\mu$m)")
    b.set_ylabel(r"Field $|E|$ (kV/cm)")
    b.legend(frameon=False, loc="upper right", fontsize=7)
    ps.panel_label(b, "b")
    checks = [Check("V_bi (V)", Vb, 0.77384, 0.5e-5, absolute=True, source="ch04 sec:dd-pn, appB (T2)"),
              Check("potential drop (V)", psi[-1] - psi[0], 0.77384, 0.5e-5, absolute=True,
                    source="ch04 sec:dd-pn: numerical drop equals V_bi to the printed digits"),
              Check("E_max Gauss (V/cm)", Emax, 45319.534, 1e-4, source="ch04 fig:F11, verify run (T10)")]
    return fig, checks, "abrupt p-n 1e16/1e17, 1201 sinh nodes, finest 0.70 nm, codata2022"


# ------------------------------------------------------------------------------------------------- F12
def f12():
    try:
        from drift_diffusion_tcad.mos.analytic import closed_forms, lf_minimum
        from drift_diffusion_tcad.mos.quasi_static import MOSStack, lf_minimum_numeric, mos_cv, threshold_voltage
    except ImportError:
        return None, [], "skipped: mos.quasi_static (D5) not in this build"
    from drift_diffusion_tcad.constants import get_constants
    c = get_constants("codata2022")
    stack = MOSStack(t_ox=10e-7, N_sub=1e17, sub_type="p", phi_ms=0.0, Qf=0.0)
    V = np.linspace(-2.0, 3.0, 101)
    cv = mos_cv(stack, V, c)
    cox = c.eps_ox_abs / 10e-7
    fig, ax = plt.subplots(figsize=ps.figsize(ps.SINGLE), layout="constrained")
    ax.plot(cv.V, np.asarray(cv.C_lf) / cox, color=ps.PALETTE[0], label="LF")
    ax.plot(cv.V, np.asarray(cv.C_hf) / cox, color=ps.PALETTE[1], ls=ps.DASHES[1], label="HF (Brews)")
    ax.set_xlabel("Gate voltage $V_G$ (V)")
    ax.set_ylabel(r"Capacitance ratio $C/C_\mathrm{ox}$")
    ax.set_ylim(0, 1.05)
    cmin, vmin = lf_minimum_numeric(stack, c)
    ax.plot([vmin], [cmin], ls="none", marker=ps.MARKERS[0], color=ps.PALETTE[0], **{k: v for k, v in
            ps.DATA_MARKER.items() if k != "linestyle"}, label="LF minimum")
    ax.legend(frameon=False)
    checks = [Check("C_ox (uF/cm^2)", cox * 1e6, 0.3453, 0.5e-4, absolute=True, source="appB (T2)"),
              Check("V_T closed form (V)", closed_forms(stack, c)["V_T"], 1.3150, 0.5e-4, absolute=True,
                    source="appB, D5 (T2)"),
              Check("V_T numerical (V)", threshold_voltage(stack, c), 1.3150, 2e-3, absolute=True,
                    source="D5 test_mos_cv (2e-3, mesh)"),
              Check("LF minimum / C_ox, exact-charge form", lf_minimum(stack, c)[0], 0.2424, 0.5e-4, absolute=True,
                    source="D5 guide, verify run (T2)"),
              Check("LF minimum / C_ox, numerical", cmin, 0.2424, 5e-4, absolute=True,
                    source="D5 test_mos_cv (5e-4, mesh)"),
              Check("LF minimum at V_G (V)", vmin, 1.1741, 5e-3, absolute=True, source="D5 test_mos_cv (5e-3)")]
    return fig, checks, "MOS p 1e17, 10 nm, phi_ms 0, Q_f 0, codata2022"


# ------------------------------------------------------------------------------------------------- F13
def f13():
    from drift_diffusion_tcad.constants import get_constants
    from drift_diffusion_tcad.dd import constant_models, plan_diode, sweep

    c = get_constants("codata2022")
    S1 = math.log(10) * c.Vt * 1e3
    k = np.arcsinh(4e-4 / 2 / (2e-8 * 400))
    dev = plan_diode(801, length=4e-4, k=k, junction="node")
    V = np.round(np.arange(0.0, 0.5 + 1e-9, 0.01), 4)
    out = {}
    for tau in (None, 1e-8):
        rs = sweep(dev, "anode", V, c, models=constant_models(tau), step=0.01)
        out[tau] = np.array([r.current["anode"] for r in rs])

    def slope(J):
        keep = J > 0
        v, j = V[keep], J[keep]
        return v[1:-1], 1e3 * (v[2:] - v[:-2]) / (np.log10(j[2:]) - np.log10(j[:-2]))

    fig, (a, b) = plt.subplots(1, 2, figsize=ps.figsize(ps.DOUBLE, 0.4), layout="constrained")
    for i, (tau, lab) in enumerate(((None, "SRH off"), (1e-8, r"SRH, $\tau=10^{-8}$ s"))):
        J = out[tau]
        m = J > 0
        a.semilogy(V[m], J[m], color=ps.PALETTE[i], ls=ps.DASHES[i], label=lab)
        vm, sl = slope(J)
        b.plot(vm, sl, color=ps.PALETTE[i], ls=ps.DASHES[i], label=lab)
    b.axhline(S1, color=ps.PALETTE[5], ls=ps.DASHES[3], lw=ps.LW_THIN)
    b.axhline(2 * S1, color=ps.PALETTE[5], ls=ps.DASHES[5], lw=ps.LW_THIN)
    a.set_xlabel("Voltage $V$ (V)")
    a.set_ylabel(r"Current density $J$ (A/cm$^2$)")
    a.legend(frameon=False, loc="lower right")
    ps.panel_label(a, "a")
    b.set_xlabel("Voltage $V$ (V)")
    b.set_ylabel(r"Slope $dV/d\log_{10}J$ (mV/dec)")
    b.set_ylim(40, 130)
    ps.panel_label(b, "b")
    vm, sl = slope(out[1e-8])
    pk = sl[vm >= 0.05].max()
    vm0, sl0 = slope(out[None])
    mid = sl0[(vm0 >= 0.2 - 1e-9) & (vm0 <= 0.5 + 1e-9)]
    checks = [Check("n=1 slope (mV/dec)", S1, 59.526, 0.5e-3, absolute=True, source="appB (T2)"),
              Check("n=2 slope (mV/dec)", 2 * S1, 119.053, 0.5e-3, absolute=True, source="appB (T2)"),
              Check("SRH-off local slope, worst in 0.2-0.5 V (mV/dec)", mid[np.argmax(np.abs(mid - S1))], S1, 0.02,
                    source="D3 test_ideality_srh_off (2 %)"),
              Check("tau 1e-8 peak local slope (mV/dec)", pk, 109.1, 0.01, source="D3 guide sec. 6 (1 %)")]
    return fig, checks, "plan diode 1e16/1e17, 4 um, 801 sinh nodes, mu 400/200, codata2022"


# ------------------------------------------------------------------------------------------------- F14
def f14():
    from drift_diffusion_tcad.physics.mobility import caughey_thomas, masetti

    N = np.logspace(14, 21, 281)
    fig, ax = plt.subplots(figsize=ps.figsize(ps.ONEHALF), layout="constrained")
    ax.semilogx(N, masetti(N, "n", "phosphorus"), color=ps.PALETTE[0], label="Masetti, electrons (P)")
    ax.semilogx(N, masetti(N, "n", "arsenic"), color=ps.PALETTE[4], ls=ps.DASHES[1], label="Masetti, electrons (As)")
    ax.semilogx(N, masetti(N, "p", "boron"), color=ps.PALETTE[1], label="Masetti, holes (B)")
    ax.semilogx(N, caughey_thomas(N, "n"), color=ps.PALETTE[2], ls=ps.DASHES[2], label="Caughey-Thomas, electrons")
    ax.semilogx(N, caughey_thomas(N, "p"), color=ps.PALETTE[3], ls=ps.DASHES[3], label="Caughey-Thomas, holes")
    ax.set_xlabel(r"Total doping $N_D+N_A$ (cm$^{-3}$)")
    ax.set_ylabel(r"Mobility $\mu$ (cm$^2$/V s)")
    ax.legend()
    f = lambda v: float(np.asarray(v).ravel()[0])
    checks = [Check("CT n at 1e15", f(caughey_thomas(1e15, "n")), 1280.4, 0.05, absolute=True, source="appB"),
              Check("CT p at 1e15", f(caughey_thomas(1e15, "p")), 476.6, 0.05, absolute=True, source="appB"),
              Check("CT p at 1e18", f(caughey_thomas(1e18, "p")), 96.5, 0.05, absolute=True, source="appB"),
              Check("CT n at 1e18", f(caughey_thomas(1e18, "n")), 248.3, 0.05, absolute=True, source="appB"),
              Check("Masetti p at 1e18", f(masetti(1e18, "p", "boron")), 160.31, 0.005, absolute=True,
                    source="ch03 (own calc F14)"),
              Check("Masetti n (P) at 1e18", f(masetti(1e18, "n", "phosphorus")), 277.0, 0.05, absolute=True,
                    source="ch03"),
              Check("Masetti n (As) at 1e18", f(masetti(1e18, "n", "arsenic")), 283.8, 0.05, absolute=True,
                    source="ch03")]
    return fig, checks, "low-field mobility at 300 K vs total doping"


FIGS = {"F10_bernoulli": f10, "F11_pn_equilibrium": f11, "F12_mos_cv": f12, "F13_ideality": f13,
        "F14_mobility": f14}
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figures_gallery import GALLERY

FIGS.update(GALLERY)


def make(outdir, only=None, usetex=None):
    """Draw the figures; return (report lines, all checks passed)."""
    ps.apply(usetex=usetex)
    lines, ok = [], True
    for stem, fn in FIGS.items():
        if only and stem.split("_")[0] not in only:
            continue
        print(f"[make_figures] {stem}", file=sys.stderr)
        fig, checks, caption = fn()
        lines.append(f"{stem}: {caption}")
        if fig is None:
            continue
        for c in checks:
            lines.append(c.line())
            ok &= c.ok
        for k, ax in enumerate(fig.axes):
            lines.append(f"  axes {k}: x '{ax.get_xlabel()}' ({ax.get_xscale()}), y '{ax.get_ylabel()}' "
                         f"({ax.get_yscale()})")
            for cr in curve_report(ax):
                lines.append(f"    curve '{cr['label']}': n {cr['n']}, x {cr['x']}, y {cr['y']}, sum_y {cr['sum_y']}")
        ps.save(fig, stem, outdir)
        plt.close(fig)
    return lines, ok


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1].strip().split("\n")[0])
    ap.add_argument("--outdir", default=os.path.join(_ROOT, "docs", "figures"))
    ap.add_argument("--report")
    ap.add_argument("--only", help="comma list, e.g. F10,F14")
    a = ap.parse_args(argv)
    only = set(a.only.split(",")) if a.only else None
    env = os.environ.get("PAPERSTYLE_USETEX")
    lines, ok = make(a.outdir, only, usetex=None if env is None else env == "1")
    text = "\n".join(lines) + "\n"
    sys.stdout.write(text)
    if a.report:
        with open(a.report, "w", encoding="utf-8") as f:
            f.write(text)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
