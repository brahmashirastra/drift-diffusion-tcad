"""Example 5: a 2D electrostatics map of a masked implant under a gate.

The implant repo's 2D file mask2d_B is boron implanted into p-type 1e15 silicon through a mask whose edge sits at
x = 0: the opening (x > 0) gets a ~2e17 boron peak, the masked side (x < 0) keeps the light background. A 47.4 nm
oxide and a gate cover the top; the body contact is at the bottom. device2d_from_structure moves the file's doping
onto a 2D mesh (dose kept), and poisson.equilibrium2d solves the nonlinear Poisson equation at gate voltages 0 and
1 V. The map shows how the lightly doped side bends strongly under the gate while the implanted side resists, with
a lateral transition at the mask edge that a 1D simulation cannot show.

Run:  python examples/05_2d_potential.py [--outdir DIR]      (about 2 s; writes 05_2d_potential.png)
"""
import argparse
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from drift_diffusion_tcad import get_constants, read_structure
from drift_diffusion_tcad import paperstyle as ps
from drift_diffusion_tcad.poisson.equilibrium2d import gate_charge, solve_equilibrium_2d
from drift_diffusion_tcad.structure2d import device2d_from_structure

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("--outdir", default="example_out")
args = ap.parse_args()
DATA = Path(__file__).resolve().parent.parent / "tests" / "data" / "handoff"
c = get_constants("codata2022")

st = read_structure(DATA / "mask2d_B")               # 2D file: x lateral, y depth (cm), arrays [n_y, n_x]
# gate on the top oxide line, ohmic body along the bottom; Q_f comes from the file's interface block
dev = device2d_from_structure(st, contacts={"gate": {"y": -st.t_ox, "kind": "gate"}, "body": {"y": st.y[-1]}})
mx, my = dev.mesh.x, dev.mesh.y                      # mesh lines (cm); device arrays are [x, y]
print(f"mesh {mx.size} x {my.size} nodes, oxide {st.t_ox * 1e7:.1f} nm, Q_f {dev.Qf:.1e} cm^-2, "
      f"peak boron {st.species['boron'].max():.3e} cm^-3")

i_mask, i_open = 0, mx.size - 1                      # left edge (masked) and right edge (opening) columns
j_s = int(np.argmin(np.abs(my)))                     # the Si/SiO2 interface line y = 0
res = {}
for vg in (0.0, 1.0):
    r = solve_equilibrium_2d(dev, c, gate_bias={"gate": vg})
    res[vg] = r
    bend = r.psi[:, j_s] - r.psi[:, -1]              # surface band bending: surface minus bulk potential (V)
    print(f"V_G = {vg:.1f} V: {r.iterations} Newton steps, Gauss balance {r.gauss_residual / r.gauss_scale:.1e} "
          f"(relative); band bending masked {bend[i_mask]:.3f} V, opening {bend[i_open]:.3f} V; "
          f"gate charge {gate_charge(r, 'gate'):.3e} C/cm")
phiF = c.Vt * np.log(st.acceptors[-1, 0] / c.ni)     # Fermi potential of the body doping (bottom of the file)
print(f"2 phi_F of the body = {2 * phiF:.3f} V: band bending above this means an inverted (electron) surface")

# ---- figure: potential map at V_G = 1 V with doping contours, and the surface potential along x ----------------
ps.apply(usetex=False)
fig, (a, b) = plt.subplots(1, 2, figsize=(ps.DOUBLE, 2.8), gridspec_kw={"width_ratios": [1.3, 1]})
X, Y = np.meshgrid(mx * 1e4, my * 1e4, indexing="ij")
pm = a.pcolormesh(X, Y, res[1.0].psi, cmap=ps.ramp_cmap(), shading="gouraud")
fig.colorbar(pm, ax=a, label=r"$\psi$ (V)")
Na_um = np.where(dev.Na > 0, dev.Na, np.nan)
cs = a.contour(X, Y, np.log10(Na_um), levels=[15.5, 16, 16.5, 17], colors="0.15", linewidths=0.4)
a.clabel(cs, fmt=lambda v: f"$10^{{{v:g}}}$", fontsize=5)
a.axhline(0, color="k", lw=ps.LW_THIN)
a.set(ylim=(0.6, -st.t_ox * 1e4), xlabel=r"$x$ ($\mu$m, mask edge at 0)", ylabel=r"depth $y$ ($\mu$m)",
      title=r"potential at $V_G$ = 1 V (lines: boron)")
for k, vg in enumerate((0.0, 1.0)):
    b.plot(mx * 1e4, res[vg].psi[:, j_s] - res[vg].psi[:, -1], color=ps.PALETTE[k], ls=ps.DASHES[k],
           label=f"$V_G$ = {vg:g} V")
b.axhline(2 * phiF, color="0.4", lw=ps.LW_THIN, ls=":", label=r"$2\phi_F$ (inversion)")
b.axvline(0, color="0.6", lw=ps.LW_THIN)
b.set(xlabel=r"$x$ ($\mu$m)", ylabel=r"band bending $\psi_s - \psi_{bulk}$ (V)", title="along the surface")
b.legend(frameon=False, fontsize=7)
fig.tight_layout()
os.makedirs(args.outdir, exist_ok=True)
out = os.path.join(args.outdir, "05_2d_potential.png")
fig.savefig(out, dpi=150)
print("saved", out)
