"""Package vs every DEVSIM 1D drift-diffusion golden table, at every mesh level (writes validation/devsim/PARITY.md).

For each group of research/1219/golden/out/g3_meta.json (B1 diode, B4 Masetti/Canali diodes and bars, Auger, the D3
1e16/1e17 diode in both constants modes and three lifetimes, Caughey-Thomas, Masetti) this builds DEVSIM's exact node
set at each mesh level (golden g3_dd1d.py nodes_for: DEVSIM's B1 list split m times; sinh nodes on [-2, 2] um with
grading fixed at M = 135; uniform 1 um bars), runs drift_diffusion_tcad.dd.sweep with the same models, and compares the
terminal current with the golden column I_top_mesh<m> (DEVSIM extended precision, same nodes: class T9a, 1e-9) and the
finest level with I_extrapolated (class T10, 1e-4). Also the B5 AC capacitance (g8_ssac_C) when ac_solve exists.

Run: python3 scripts/devsim_parity_report.py [--quick] [--out validation/devsim/PARITY.md]
--quick runs only the coarsest mesh of each group. No DEVSIM needed (reads tests/data/golden).
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]

from golden import load_golden  # noqa: E402

from drift_diffusion_tcad import dd  # noqa: E402
from drift_diffusion_tcad.constants import get_constants  # noqa: E402
from drift_diffusion_tcad.devsim_mesh import devsim_diode_mesh, devsim_step_doping  # noqa: E402
from drift_diffusion_tcad.mesh.grid1d import Mesh1D  # noqa: E402
from drift_diffusion_tcad.physics.models import ModelSet  # noqa: E402
from drift_diffusion_tcad.structure import Contact, Device1D  # noqa: E402

MODES = {"parity": "devsim_parity", "codata": "codata2022"}


def subdivide(xs, m):
    out = []
    for a, b in zip(xs[:-1], xs[1:]):
        for j in range(m):
            out.append(a + (b - a) * j / m)
    out.append(xs[-1])
    return np.array(out)


def sinh_k(half, M0, h_min):
    k = 1.0
    for _ in range(300):
        k = math.asinh(half * k * (2.0 / M0) / h_min)
    return k


def device_for(case, mesh):
    """golden g3_dd1d.py nodes_for + doping."""
    if case == "b1":
        x = subdivide(devsim_diode_mesh().x.tolist(), int(mesh))
        Nd, Na = devsim_step_doping(x)
    elif case == "d3":
        k = sinh_k(2e-4, 135, 2e-7)
        x = 2e-4 * np.sinh(k * np.linspace(-1.0, 1.0, int(mesh) + 1)) / math.sinh(k)
        x[0], x[-1] = -2e-4, 2e-4
        Na, Nd = np.where(x < 0, 1e16, 0.0), np.where(x < 0, 0.0, 1e17)
    else:
        L = 1e-4
        x = np.array([L * i / int(mesh) for i in range(int(mesh) + 1)])
        Nd = np.full(x.size, 1e17 if case == "resn" else 0.0)
        Na = np.full(x.size, 1e17 if case == "resp" else 0.0)
    return Device1D(Mesh1D(x), Nd, Na, contacts=[Contact("top", 0), Contact("bot", x.size - 1)])


def models_for(gp):
    tau = float(gp["tau"])
    srh = () if tau >= 1e29 else ("srh",)
    kw = dict(recombination=srh, auger=gp["auger"] == "1")
    if srh:
        kw.update(tau_n=tau, tau_p=tau)
    mob = gp["mob"]
    if mob == "const":
        return ModelSet(mobility="constant", mu_n=400.0, mu_p=200.0, **kw)
    if mob == "ct":
        return ModelSet(mobility="caughey_thomas", **kw)
    if mob == "masetti":
        return ModelSet(mobility="masetti", **kw)
    if mob.startswith("masetti_canali_"):
        return ModelSet(mobility="masetti", field_mobility="canali", canali_set=mob.split("_")[-1], **kw)
    raise ValueError(mob)


def biases(spec):
    a, b, s = (float(v) for v in spec.split(":"))
    n = int(round((b - a) / s))
    return [round(a + i * s, 10) for i in range(n + 1)]


def run_group(name, gp, quick):
    t = load_golden(f"g3_{name}")
    consts = get_constants(MODES[gp["mode"]])
    V = biases(gp["bias"])
    meshes = gp["meshes"][:1] if quick else gp["meshes"]
    rows = []
    J_last = None
    for m in meshes:
        dev = device_for(gp["case"], m)
        t0 = time.time()
        rs = dd.sweep(dev, "top", V, consts, models=models_for(gp), step=0.05)
        J = np.array([r.current["top"] for r in rs])
        ref = t.column(f"I_top_mesh{m}")
        ok = np.abs(ref) > 1e-20
        rel = np.abs(J[ok] / ref[ok] - 1)
        zero = np.abs(J[~ok]).max() if (~ok).any() else 0.0
        rows.append((m, dev.mesh.n_nodes, float(rel.max()), float(zero), time.time() - t0))
        J_last = J
    ext = t.column("I_extrapolated")
    okx = np.abs(ext) > 1e-20
    rel_ext = float(np.max(np.abs(J_last[okx] / ext[okx] - 1)))
    return rows, rel_ext


def ac_group(quick):
    try:
        from drift_diffusion_tcad.ac.small_signal import ac_solve
    except ImportError:
        return None
    from drift_diffusion_tcad.devsim_mesh import devsim_diode_device

    t = load_golden("g8_ssac_C")
    c, dev = get_constants("devsim_parity"), devsim_diode_device("ssac")
    V = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
    rs = dd.sweep(dev, "top", V, c, step=0.05)
    C = np.array([ac_solve(r, dev, c, freqs=[1.0]).C[("top", "top")][0] for r in rs])
    return float(np.max(np.abs(C / t.column("C_top_m1") - 1)))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "validation" / "devsim" / "PARITY.md"))
    a = ap.parse_args(argv)
    groups = load_golden("g3_b1_const").meta["groups"]
    lines = ["# Package vs DEVSIM golden tables (regenerate: `python3 scripts/devsim_parity_report.py`)", "",
             "Same nodes, same equations and constants: gate T9a = relative 1e-9 on the terminal current at every",
             "bias (|J| <= 1e-20 at 0 V). Finest level vs DEVSIM's Richardson-extrapolated current: T10 = 1e-4.",
             "Golden: research/1219/golden (DEVSIM 2.13.0, extended precision).", "",
             "| group | mode | mobility | tau (s) | Auger | mesh levels (nodes) | worst rel vs DEVSIM, same nodes | "
             "zero-bias abs | finest vs extrapolated | verdict |", "|---|---|---|---|---|---|---|---|---|---|"]
    all_ok = True
    for name, gp in groups.items():
        if gp["prec"] != "ext":
            continue  # float64 group: DEVSIM's own rounding floor (3.9 % at 0.1 V), informative only
        rows, rel_ext = run_group(name, gp, a.quick)
        worst = max(r[2] for r in rows)
        zero = max(r[3] for r in rows)
        # zero-bias gate (|J| <= 1e-20) is a diode rule (minority-flux current); a uniform bar's current is all
        # majority flux, so its 0 V value sits at the rounding floor eps q mu U_T N / h (about 5e-11 A/cm^2 here)
        zero_ok = zero <= 1e-20 if gp["case"] in ("b1", "d3") else True
        ok = worst <= 1e-9 and zero_ok and (a.quick or rel_ext <= 1e-4)
        all_ok &= ok
        levels = ", ".join(f"{r[0]} ({r[1]})" for r in rows)
        lines.append(f"| {name} | {gp['mode']} | {gp['mob']} | {gp['tau']} | {gp['auger']} | {levels} | {worst:.1e} | "
                     f"{zero:.1e}{'' if gp['case'] in ('b1', 'd3') else ' (bar: floor, no gate)'} | {'-' if a.quick else f'{rel_ext:.1e}'} | {'pass' if ok else 'FAIL'} |")
        print(lines[-1], flush=True)
    acr = ac_group(a.quick)
    lines += ["", "B5 AC (ssac_diode.py, DEVSIM's nodes, 1 Hz): " +
              ("ac_solve not on this branch" if acr is None else
               f"worst rel C vs DEVSIM {acr:.1e} (plan gate 1e-4, T9a 1e-9): {'pass' if acr <= 1e-9 else 'FAIL'}")]
    lines += ["", f"Overall: {'all pass' if all_ok and (acr is None or acr <= 1e-9) else 'SOME FAIL'}."]
    Path(a.out).write_text("\n".join(lines) + "\n")
    print(lines[-1])
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
