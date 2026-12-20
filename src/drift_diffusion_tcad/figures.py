"""Paper-style figures of a device result file (D9; same look as the oxidation and implant repos' figures).

Settings come from `paperstyle.py`, an identical copy of the process repos' file (Computer Modern text; palette
blue, magenta, green, violet, sky, grey; lines also differ in dash pattern). Every figure is saved with
`paperstyle.save` (PNG 300 dpi + PDF without creation date, so the PNG bytes repeat on the same machine and the
PDF repeats without LaTeX). Each figure function returns the figure and a plain report dict (curve point counts,
extents and sums to six significant digits) that tests and V5 diff instead of pixels.

Figures from a result file (`figures_from_result`):
  doping   |N_D|, |N_A| and |net| against depth (log)
  bands    E_c, E_i, E_v and E_F at equilibrium (E_g from materials, 1.12 eV textbook, no BGN)
  iv       J(V) semilog with 59.5 / 119 mV per decade guides, and the local slope dV/dlog10 J
  cj       C_j(V) and 1/C^2
  cv       C_lf / C_ox and C_hf / C_ox against V_G
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from . import paperstyle as ps


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _sig(v):
    v = float(v)
    if not math.isfinite(v) or abs(v) < 1e-100:
        return 0.0 if math.isfinite(v) else v
    return float(f"{v:.6g}")


class Check:
    """One caption number: computed value vs quoted value with a tolerance (relative unless absolute=True).

    Used by scripts/make_figures.py so every number a figure's caption states is recomputed on each run."""

    def __init__(self, name, value, quoted, tol, absolute=False, source=""):
        self.name, self.value, self.quoted, self.tol, self.absolute, self.source = (name, float(value), float(quoted),
                                                                                   float(tol), absolute, source)
        err = abs(self.value - self.quoted)
        self.err = err if absolute else err / abs(self.quoted)
        self.ok = self.err <= self.tol

    def line(self):
        kind = "abs" if self.absolute else "rel"
        return (f"  check {self.name}: {self.value:.10g} vs {self.quoted:.10g} ({kind} err {self.err:.3g} <= "
                f"{self.tol:g}) {'PASS' if self.ok else 'FAIL'}  [{self.source}]")


def curve_report(ax) -> list:
    """Point count, x and y extent and the sum of y per line, to six significant digits."""
    out = []
    for ln in ax.get_lines():
        x, y = np.asarray(ln.get_xdata(), float), np.asarray(ln.get_ydata(), float)
        if x.size == 0:
            continue
        ok = np.isfinite(x) & np.isfinite(y)
        out.append({"label": ln.get_label(), "n": int(x.size), "x": [_sig(x[ok].min()), _sig(x[ok].max())],
                    "y": [_sig(y[ok].min()), _sig(y[ok].max())], "sum_y": _sig(y[ok].sum())})
    return out


def _provenance_line(side) -> str:
    c = side.get("constants", {})
    st = side.get("structure", {})
    prod = (st.get("producer") or {}).get("repo", "?")
    return ps.text(f"constants mode: {c.get('constants_mode')}; n_i source: {c.get('ni_source', '')[:40]}; "
                   f"structure: {prod} schema {st.get('structure_schema')}")


def fig_doping(arrays, side):
    plt = _plt()
    x = arrays["/equilibrium/x"] * 1e4
    nd, na = arrays["/equilibrium/Nd"], arrays["/equilibrium/Na"]
    fig, ax = plt.subplots(figsize=ps.figsize(ps.SINGLE))
    si = nd + na > 0
    ax.semilogy(x[si], nd[si], color=ps.PALETTE[0], ls=ps.DASHES[0], label="$N_D$")
    ax.semilogy(x[si], na[si], color=ps.PALETTE[1], ls=ps.DASHES[1], label="$N_A$")
    ax.semilogy(x[si], np.abs(nd - na)[si], color=ps.PALETTE[5], ls=ps.DASHES[3], lw=ps.LW_THIN, label="$|N_D-N_A|$")
    ax.set_xlabel(r"depth $x$ ($\mu$m)")
    ax.set_ylabel(r"concentration (cm$^{-3}$)")
    lo = max(1e12, np.min((nd + na)[si]) / 10)
    ax.set_ylim(lo, None)
    ax.legend(frameon=False)
    return fig, {"axes": [curve_report(ax)]}


def fig_bands(arrays, side, Eg=1.12):
    plt = _plt()
    x = arrays["/equilibrium/x"] * 1e4
    psi = arrays["/equilibrium/psi"]
    Ei = -psi
    fig, ax = plt.subplots(figsize=ps.figsize(ps.SINGLE))
    ax.plot(x, Ei + Eg / 2, color=ps.PALETTE[0], ls=ps.DASHES[0], label="$E_c$")
    ax.plot(x, Ei, color=ps.PALETTE[5], ls=ps.DASHES[3], lw=ps.LW_THIN, label="$E_i$")
    ax.plot(x, Ei - Eg / 2, color=ps.PALETTE[1], ls=ps.DASHES[1], label="$E_v$")
    ax.plot(x, np.zeros_like(x), color=ps.PALETTE[2], ls=ps.DASHES[2], label="$E_F$")
    ax.set_xlabel(r"depth $x$ ($\mu$m)")
    ax.set_ylabel("energy (eV)")
    ax.legend(frameon=False, ncol=2)
    return fig, {"axes": [curve_report(ax)], "Eg_eV": Eg}


def fig_iv(arrays, side, Vt=0.025852):
    plt = _plt()
    V, J = arrays["/iv/V"], np.abs(arrays["/iv/J"])
    fig, (a, b) = plt.subplots(1, 2, figsize=ps.figsize(ps.DOUBLE, 0.4))
    ok = (V > 0) & (J > 0)
    a.semilogy(V[ok], J[ok], color=ps.PALETTE[0], marker=ps.MARKERS[0], **{**ps.DATA_MARKER, "linestyle": "-"},
               label="simulated")
    if ok.sum() >= 2:
        v0, j0 = V[ok][0], J[ok][0]
        vv = np.linspace(V[ok].min(), V[ok].max(), 50)
        a.semilogy(vv, j0 * np.exp((vv - v0) / Vt), color=ps.PALETTE[1], ls=ps.DASHES[1], lw=ps.LW_THIN,
                   label="59.5 mV/dec")
        a.semilogy(vv, j0 * np.exp((vv - v0) / (2 * Vt)), color=ps.PALETTE[2], ls=ps.DASHES[2], lw=ps.LW_THIN,
                   label="119 mV/dec")
    a.set_xlabel("$V$ (V)")
    a.set_ylabel(r"$|J|$ (A/cm$^2$)")
    a.legend(frameon=False)
    ps.panel_label(a, "a")
    slope = None
    if ok.sum() >= 3:
        slope = np.gradient(V[ok], np.log10(J[ok])) * 1e3
        b.plot(V[ok], slope, color=ps.PALETTE[0], label="local slope")
        b.axhline(math.log(10) * Vt * 1e3, color=ps.PALETTE[1], ls=ps.DASHES[1], lw=ps.LW_THIN)
        b.axhline(2 * math.log(10) * Vt * 1e3, color=ps.PALETTE[2], ls=ps.DASHES[2], lw=ps.LW_THIN)
    b.set_xlabel("$V$ (V)")
    b.set_ylabel(r"$dV/d\log_{10}J$ (mV/dec)")
    ps.panel_label(b, "b")
    return fig, {"axes": [curve_report(a), curve_report(b)]}


def fig_cj(arrays, side):
    plt = _plt()
    V, C = arrays["/cj/V"], arrays["/cj/C"]
    fig, (a, b) = plt.subplots(1, 2, figsize=ps.figsize(ps.DOUBLE, 0.4))
    a.plot(V, C * 1e9, color=ps.PALETTE[0], marker=ps.MARKERS[1], **{**ps.DATA_MARKER, "linestyle": "-"})
    a.set_xlabel("$V$ (V)")
    a.set_ylabel(r"$C_j$ (nF/cm$^2$)")
    ps.panel_label(a, "a")
    b.plot(V, 1.0 / C ** 2, color=ps.PALETTE[3], marker=ps.MARKERS[2], **{**ps.DATA_MARKER, "linestyle": "-"})
    b.set_xlabel("$V$ (V)")
    b.set_ylabel(r"$1/C_j^2$ (cm$^4$/F$^2$)")
    ps.panel_label(b, "b")
    return fig, {"axes": [curve_report(a), curve_report(b)]}


def fig_cv(arrays, side):
    plt = _plt()
    V = arrays["/cv/V"]
    cox = side.get("summary", {}).get("cv", {}).get("C_ox_F_cm2", 1.0)
    fig, ax = plt.subplots(figsize=ps.figsize(ps.SINGLE))
    ax.plot(V, arrays["/cv/C_lf"] / cox, color=ps.PALETTE[0], ls=ps.DASHES[0], label="LF")
    ax.plot(V, arrays["/cv/C_hf"] / cox, color=ps.PALETTE[1], ls=ps.DASHES[1], label="HF (Brews)")
    ax.set_xlabel("$V_G$ (V)")
    ax.set_ylabel(r"$C/C_{ox}$")
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False)
    return fig, {"axes": [curve_report(ax)]}


FIGURES = {"doping": ("/equilibrium/Nd", fig_doping), "bands": ("/equilibrium/psi", fig_bands),
           "iv": ("/iv/J", fig_iv), "cj": ("/cj/C", fig_cj), "cv": ("/cv/C_lf", fig_cv)}


def figures_from_result(path, outdir=None, usetex: bool | None = False) -> dict:
    """Draw every figure the result file has data for. Returns {name: {"paths": [...], "report": dict}}."""
    from .io.results import read_results
    r = read_results(path)
    arrays, side = r["arrays"], r["sidecar"]
    outdir = Path(outdir) if outdir else Path(str(path)).with_suffix("").parent / "figures"
    ps.apply(usetex=usetex)
    plt = _plt()
    stem = Path(str(path)).with_suffix("").name
    out = {}
    Vt = side.get("constants", {}).get("T", 300.0) * 8.617333262e-5
    for name, (need, fn) in FIGURES.items():
        if need not in arrays:
            continue
        fig, rep = fn(arrays, side, Vt=Vt) if name == "iv" else fn(arrays, side)
        rep["provenance"] = _provenance_line(side)
        out[name] = {"paths": [str(p) for p in ps.save(fig, f"{stem}_{name}", outdir)], "report": rep}
        plt.close(fig)
    return out
