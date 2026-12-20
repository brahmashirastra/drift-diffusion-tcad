"""
scripts/make_demos.py

Writes three animated demos into docs/figures/ as GIFs, in the figure style of scripts/make_figures.py, as the
oxidation and implant repositories do. Frames are 1000 px wide (DOUBLE width at 143 dpi), 80 ms each, with one
256-colour palette fitted to the whole animation (each file is under 2.5 MB; the script checks the width and size).
Every frame is computed by the package; a small label in each frame gives the bias. The README captions name the
devices and models.

  demo_diode_bias.gif   the 1e16/1e17 plan diode swept from -1 V to +0.65 V (dd.sweep, constant mobility 400/200,
                        SRH tau 1e-8 s): band edges and the two quasi-Fermi levels splitting by the applied bias, the
                        carrier densities, and the point moving along the J-V curve.
  demo_mos_gate.gif     a 10 nm oxide on p 1e17 silicon, gate swept from -2 V to +3 V (mos.quasi_static): band
                        bending through accumulation, depletion and inversion, the electron and hole densities at
                        the surface, and the point moving along the LF and HF C-V curves.
  demo_2d_gate.gif      the implant repo's 2D file mask2d_B (boron through a mask edge, 47 nm gate oxide) with the
                        gate swept from 0 to 1.5 V (poisson.equilibrium2d): the potential map, and the surface band
                        bending along x reaching inversion on the masked side first.

Run from a checkout:  python scripts/make_demos.py [--outdir DIR] [--frames N] [--only diode,mos,2d]
--frames N renders N frames per demo (default 40; the test suite uses a few).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from drift_diffusion_tcad import paperstyle as ps

OUT = ROOT / "docs" / "figures"
WIDTH_PX = 1000      # suite rule: 1000 px wide frames
DPI = 143            # DOUBLE (7 in) at 143 dpi is 1000 px
FRAME_MS = 80        # suite rule: 80 ms per frame
MAX_BYTES = 2_500_000
HOLD = 10            # frames the last picture is held before the loop restarts
EG = 1.12            # textbook band gap, only to draw E_c and E_v
P = ps.PALETTE


def _figsize(height_in):
    """Figure size whose canvas is exactly WIDTH_PX wide at DPI."""
    return ((WIDTH_PX + 0.01) / DPI, height_in)


def _write(fig, update, n_frames, path):
    """Render every frame, fit one 256-colour palette to the whole animation and write the GIF."""
    frames = list(range(n_frames)) + [n_frames - 1] * min(HOLD, n_frames)
    rgb = []
    for i in frames:
        update(i)
        fig.canvas.draw()
        rgb.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
    plt.close(fig)
    assert rgb[0].shape[1] == WIDTH_PX, f"{path.name}: frame is {rgb[0].shape[1]} px wide, not {WIDTH_PX}"
    # one palette from a mosaic of evenly spaced frames, so colours that only appear late are not lost
    pick = sorted({int(k) for k in np.linspace(0, n_frames - 1, min(n_frames, 8))})
    mosaic = Image.fromarray(np.concatenate([rgb[k] for k in pick], axis=0))
    pal = mosaic.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    colours = np.array(pal.getpalette()[:768], dtype=int).reshape(-1, 3)
    for ref in ((255, 255, 255), (0, 0, 0)):          # median cut averages white and black into their neighbours
        k = int(np.argmin(np.abs(colours - ref).sum(axis=1)))
        if np.abs(colours[k] - ref).max() <= 12:
            colours[k] = ref
    flat_palette = colours.astype(np.uint8).ravel().tolist()

    def indexed(frame):
        """Nearest palette colour per pixel (exact search over the frame's distinct colours)."""
        uniq, inv = np.unique(frame.reshape(-1, 3), axis=0, return_inverse=True)
        d = ((uniq[:, None, :].astype(int) - colours[None, :, :]) ** 2).sum(axis=2)
        out = Image.fromarray(d.argmin(axis=1).astype(np.uint8)[inv.reshape(-1)].reshape(frame.shape[:2]), mode="P")
        out.putpalette(flat_palette)
        return out

    imgs = [indexed(f) for f in rgb]
    imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=FRAME_MS, loop=0, optimize=True, disposal=1)
    size = path.stat().st_size
    assert size < MAX_BYTES, f"{path.name} is {size / 1e6:.2f} MB, over the 2.5 MB limit"
    print(f"saved {path.name} ({size / 1e3:.0f} kB, {len(imgs)} frames, {WIDTH_PX} px wide, {FRAME_MS} ms)")
    return path


def _label(ax, text, x=0.03):
    return ax.text(x, 0.95, text, transform=ax.transAxes, ha="left", va="top", fontsize=8,
                   bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})


# ---------------------------------------------------------------- 1 diode bias sweep
def demo_diode_bias(outdir, n_frames=40):
    from drift_diffusion_tcad.constants import get_constants
    from drift_diffusion_tcad.dd import constant_models, plan_diode, sweep

    c = get_constants("codata2022")
    k = np.arcsinh(4e-4 / 2 / (2e-8 * 400))
    dev = plan_diode(801, length=4e-4, k=k, junction="node")
    models = constant_models(1e-8)
    Vs = np.round(np.linspace(-1.0, 0.65, n_frames), 4)
    rev = sweep(dev, "anode", sorted([v for v in Vs if v < 0], reverse=True), c, models=models, step=0.05)
    fwd = sweep(dev, "anode", [v for v in Vs if v >= 0], c, models=models, step=0.02)
    res = rev[::-1] + fwd
    J = np.array([r.current["anode"] for r in res])
    x = dev.mesh.x * 1e4

    fig, (a, b, cc) = plt.subplots(1, 3, figsize=_figsize(2.5), dpi=DPI, layout="constrained",
                                   gridspec_kw={"width_ratios": [1.2, 1.2, 1]})
    l_ec, = a.plot([], [], color=P[0], label="$E_c$, $E_v$")
    l_ev, = a.plot([], [], color=P[0])
    l_fn, = a.plot([], [], color=P[1], ls=ps.DASHES[1], label="$E_{Fn}$")
    l_fp, = a.plot([], [], color=P[2], ls=ps.DASHES[2], label="$E_{Fp}$")
    a.set(xlim=(-1, 1), ylim=(-1.9, 2.0), xlabel=r"Position $x$ ($\mu$m)", ylabel="Energy $E$ (eV)")
    a.legend(frameon=False, fontsize=7, loc="lower right")
    a.text(0.03, 0.03, "p side", fontsize=7, transform=a.transAxes)
    lab = _label(a, "")
    l_n, = b.semilogy([], [], color=P[1], label="electrons")
    l_p, = b.semilogy([], [], color=P[2], ls=ps.DASHES[1], label="holes")
    b.set(xlim=(-1, 1), ylim=(1e2, 1e20), xlabel=r"Position $x$ ($\mu$m)", ylabel=r"Density $n$, $p$ (cm$^{-3}$)")
    b.legend(frameon=False, fontsize=7, loc="upper center", ncol=2)
    cc.semilogy(Vs, np.abs(J), color=P[5], lw=ps.LW_THIN)
    dot, = cc.semilogy([], [], "o", color=P[1], markersize=5)
    cc.set(xlabel="Voltage $V$ (V)", ylabel=r"Current density $|J|$ (A/cm$^2$)")

    def update(i):
        r = res[i]
        psi = r.state.psi
        phin, phip = r.state.quasi_fermi(c)
        l_ec.set_data(x, -psi + EG / 2)
        l_ev.set_data(x, -psi - EG / 2)
        l_fn.set_data(x, -phin)
        l_fp.set_data(x, -phip)
        l_n.set_data(x, r.state.n)
        l_p.set_data(x, r.state.p)
        dot.set_data([Vs[i]], [abs(J[i])])
        word = "reverse" if Vs[i] < 0 else ("forward" if Vs[i] > 0 else "zero")
        lab.set_text(f"$V$ = {Vs[i]:+.2f} V ({word})")
        return ()

    return _write(fig, update, len(res), Path(outdir) / "demo_diode_bias.gif")


# ---------------------------------------------------------------- 2 MOS gate sweep
def demo_mos_gate(outdir, n_frames=40):
    from drift_diffusion_tcad.constants import get_constants
    from drift_diffusion_tcad.mos.analytic import MOSStack, closed_forms
    from drift_diffusion_tcad.mos.quasi_static import MOSCapacitor1D, mos_cv

    c = get_constants("codata2022")
    stack = MOSStack(t_ox=10e-7, N_sub=1e17, sub_type="p", phi_ms=0.0, Qf=0.0)
    VT = closed_forms(stack, c)["V_T"]
    cv = mos_cv(stack, np.linspace(-2, 3, 201), c)
    cap = MOSCapacitor1D(stack, c)
    Vs = np.linspace(-2.0, 3.0, n_frames)
    states = []
    for vg in Vs:
        cap.solve(vg, psi0=None if not states else states[-1])
        states.append(cap.psi.copy())
    x = cap.mesh.x * 1e7
    si = x >= 0

    fig, (a, b, cc) = plt.subplots(1, 3, figsize=_figsize(2.5), dpi=DPI, layout="constrained",
                                   gridspec_kw={"width_ratios": [1.2, 1.1, 1]})
    a.axvspan(-10, 0, color=ps.tint(P[5], 0.12), lw=0)
    a.text(-5, 1.45, "ox", fontsize=7, color=P[5], ha="center")
    a.axhline(0, color=P[5], lw=ps.LW_THIN, ls=ps.DASHES[3])
    a.text(52, 0.06, "$E_F$", fontsize=7, color=P[5])
    l_ec, = a.plot([], [], color=P[0])
    l_ev, = a.plot([], [], color=P[0])
    a.set(xlim=(-10, 70), ylim=(-1.8, 1.8), xlabel="Depth $x$ (nm)", ylabel="Band edges $E_c$, $E_v$ (eV)")
    lab = _label(a, "", x=0.15)
    l_n, = b.semilogy([], [], color=P[1], label="electrons")
    l_p, = b.semilogy([], [], color=P[2], ls=ps.DASHES[1], label="holes")
    b.set(xlim=(0, 70), ylim=(1e2, 1e20), xlabel="Depth $x$ into Si (nm)", ylabel=r"Density $n$, $p$ (cm$^{-3}$)")
    b.legend(frameon=False, fontsize=7, loc="upper right")
    cox = cv.C_ox
    cc.plot(cv.V, cv.C_lf / cox, color=P[5], lw=ps.LW_THIN, label="LF")
    cc.plot(cv.V, cv.C_hf / cox, color=P[5], lw=ps.LW_THIN, ls=ps.DASHES[1], label="HF")
    cc.axvline(VT, color=P[5], lw=ps.LW_THIN, ls=ps.DASHES[3])
    cc.text(VT + 0.05, 0.05, "$V_T$", fontsize=7, color=P[5])
    dot, = cc.plot([], [], "o", color=P[1], markersize=5)
    cc.set(xlabel="Gate voltage $V_G$ (V)", ylabel=r"Capacitance ratio $C/C_\mathrm{ox}$", ylim=(0, 1.05))
    cc.legend(frameon=False, fontsize=7, loc="lower left")

    def regime(vg, psis):
        phiF = c.Vt * np.log(1e17 / c.ni)
        if psis < -c.Vt:
            return "accumulation"
        if psis < phiF:
            return "depletion"
        return "weak inversion" if psis < 2 * phiF else "strong inversion"

    def update(i):
        psi = states[i]
        cap_n = np.where(si, c.ni * np.exp(psi / c.Vt), np.nan)
        cap_p = np.where(si, c.ni * np.exp(-psi / c.Vt), np.nan)
        l_ec.set_data(x[si], -psi[si] + EG / 2)
        l_ev.set_data(x[si], -psi[si] - EG / 2)
        l_n.set_data(x[si], cap_n[si])
        l_p.set_data(x[si], cap_p[si])
        dot.set_data([Vs[i]], [np.interp(Vs[i], cv.V, cv.C_lf / cox)])
        psis = psi[np.argmin(np.abs(x))] - psi[-1]
        lab.set_text(f"$V_G$ = {Vs[i]:+.2f} V: {regime(Vs[i], psis)}")
        return ()

    return _write(fig, update, len(Vs), Path(outdir) / "demo_mos_gate.gif")


# ---------------------------------------------------------------- 3 2D gate sweep on a process file
def demo_2d_gate(outdir, n_frames=40):
    from drift_diffusion_tcad import read_structure
    from drift_diffusion_tcad.constants import get_constants
    from drift_diffusion_tcad.poisson.equilibrium2d import solve_equilibrium_2d
    from drift_diffusion_tcad.structure2d import device2d_from_structure

    c = get_constants("codata2022")
    st = read_structure(ROOT / "tests" / "data" / "handoff" / "mask2d_B")
    dev = device2d_from_structure(st, contacts={"gate": {"y": -st.t_ox, "kind": "gate"}, "body": {"y": st.y[-1]}})
    mx, my = dev.mesh.x * 1e4, dev.mesh.y * 1e4
    js = int(np.argmin(np.abs(my)))
    Vs = np.linspace(0.0, 1.5, max(2, (3 * n_frames) // 4))      # fewer frames: the colour map is heavy
    res, guess = [], None
    for vg in Vs:
        r = solve_equilibrium_2d(dev, c, gate_bias={"gate": vg}, psi0=guess)
        guess = r.psi
        res.append(r)
    phiF = c.Vt * np.log(st.acceptors[-1, 0] / c.ni)
    bends = [r.psi[:, js] - r.psi[:, -1] for r in res]
    vmin = min(float(r.psi[:, js:].min()) for r in res)
    vmax = max(float(r.psi[:, js:].max()) for r in res)

    X, Y = np.meshgrid(mx, my[js:], indexing="ij")
    fig, (a, b) = plt.subplots(1, 2, figsize=_figsize(2.6), dpi=DPI, layout="constrained",
                               gridspec_kw={"width_ratios": [1.25, 1]})
    pm = a.pcolormesh(X, Y, res[0].psi[:, js:], cmap=ps.ramp_cmap(), shading="gouraud", vmin=vmin, vmax=vmax)
    fig.colorbar(pm, ax=a, label=r"Potential $\psi$ (V)", pad=0.02)
    Na = np.where(dev.Na[:, js:] > 0, dev.Na[:, js:], np.nan)
    a.contour(X, Y, np.log10(Na), levels=[16, 17], colors="0.15", linewidths=0.4)
    a.set(ylim=(0.6, 0), xlabel=r"Position $x$ ($\mu$m, mask edge at 0)", ylabel=r"Depth $y$ ($\mu$m)")
    a.tick_params(which="both", direction="out")
    lab = _label(a, "")
    b.axhline(2 * phiF, color=P[5], lw=ps.LW_THIN, ls=ps.DASHES[3])
    b.text(mx.max() - 0.03, 2 * phiF + 0.03, r"inversion ($2\phi_F$)", fontsize=7, color=P[5], ha="right")
    b.axvline(0, color=P[5], lw=ps.LW_THIN)
    line, = b.plot(mx, bends[0], color=P[1])
    b.set(xlim=(mx.min(), mx.max()), ylim=(min(b_.min() for b_ in bends) - 0.05, max(b_.max() for b_ in bends) + 0.1),
          xlabel=r"Position $x$ ($\mu$m)", ylabel=r"Surface band bending $\psi_s$ (V)")

    def update(i):
        pm.set_array(res[i].psi[:, js:].ravel())
        line.set_ydata(bends[i])
        lab.set_text(f"$V_G$ = {Vs[i]:.2f} V")
        return ()

    return _write(fig, update, len(Vs), Path(outdir) / "demo_2d_gate.gif")


DEMOS = {"diode": demo_diode_bias, "mos": demo_mos_gate, "2d": demo_2d_gate}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Write the README demo GIFs.")
    ap.add_argument("--outdir", default=str(OUT))
    ap.add_argument("--frames", type=int, default=40)
    ap.add_argument("--only", help="comma list of diode, mos, 2d")
    a = ap.parse_args(argv)
    ps.apply(usetex=False)
    os.makedirs(a.outdir, exist_ok=True)
    only = set(a.only.split(",")) if a.only else set(DEMOS)
    for name, fn in DEMOS.items():
        if name in only:
            fn(a.outdir, a.frames)
    return 0


if __name__ == "__main__":
    sys.exit(main())
