"""Example 2: a MOS capacitor, 10 nm SiO2 on p-type silicon (N_A = 1e17 cm^-3), ideal gate (phi_ms = 0, Q_f = 0).

The gate voltage V_G sweeps the silicon surface from accumulation (V_G < 0, holes pile up, C = C_ox) through
depletion (C falls) to inversion (V_G > V_T, an electron layer forms). Two C-V curves come out of one quasi-static
solve: low frequency (LF), where the electron layer follows the signal and C climbs back to C_ox, and high frequency
(HF, Brews' method), where it cannot and C stays at its minimum. V_T is where the surface band bending reaches twice
the Fermi potential, 2 phi_F. The textbook delta-depletion formulas (mos.analytic.closed_forms) are printed beside
the numerical values.

Run:  python examples/02_mos_capacitor.py [--outdir DIR]      (about 2 s; writes 02_mos_capacitor.png)
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from drift_diffusion_tcad import get_constants, mos_cv
from drift_diffusion_tcad import paperstyle as ps
from drift_diffusion_tcad.mos.analytic import MOSStack, closed_forms
from drift_diffusion_tcad.mos.quasi_static import lf_minimum_numeric, threshold_voltage

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("--outdir", default="example_out")
args = ap.parse_args()

c = get_constants("codata2022")
stack = MOSStack(t_ox=10e-7, N_sub=1e17, sub_type="p", phi_ms=0.0, Qf=0.0)   # lengths in cm
cf = closed_forms(stack, c)                       # delta-depletion closed forms (dict)

VG = np.linspace(-2.0, 3.0, 101)
cv = mos_cv(stack, VG, c)                         # C_lf, C_hf in F/cm^2 at each V_G
VT = threshold_voltage(stack, c)                  # numerical: V_G where psi_s = 2 phi_F
cmin, vmin = lf_minimum_numeric(stack, c)         # bottom of the LF curve (C/C_ox, V_G)

print(f"C_ox            = {cv.C_ox * 1e6:.4f} uF/cm^2  (eps_ox / t_ox)")
print(f"phi_F           = {cf['phi_F']:.4f} V,  max depletion width W_max = {cf['W_max'] * 1e4:.4f} um")
print(f"V_FB            = {cf['V_FB']:.4f} V   (flat band; 0 for this ideal stack)")
print(f"V_T             = {VT:.4f} V numerical,  {cf['V_T']:.4f} V delta-depletion formula")
print(f"LF minimum      = {cmin:.4f} C_ox at V_G = {vmin:.4f} V")
print(f"HF in inversion = {cv.C_hf[-1] / cv.C_ox:.4f} C_ox at V_G = {VG[-1]:.1f} V "
      f"(delta-depletion C_min {cf['C_min_over_Cox']:.4f} C_ox)")

# ---- figure: C/C_ox vs V_G, with the three regions shaded -----------------------------------------------------
ps.apply(usetex=False)
fig, (a, b) = plt.subplots(1, 2, figsize=(ps.DOUBLE, 2.6))
a.axvspan(VG[0], cf["V_FB"], color=ps.PALETTE[1], alpha=0.08)
a.axvspan(cf["V_FB"], VT, color=ps.SKY, alpha=0.15)
a.axvspan(VT, VG[-1], color=ps.PALETTE[2], alpha=0.10)
for xpos, name in ((-1.0, "accumulation"), (0.65, "depletion"), (2.2, "inversion")):
    a.text(xpos, 0.08, name, ha="center", fontsize=7)
a.plot(cv.V, cv.C_lf / cv.C_ox, color=ps.PALETTE[0], label="low frequency")
a.plot(cv.V, cv.C_hf / cv.C_ox, color=ps.PALETTE[1], ls="--", label="high frequency")
a.plot([vmin], [cmin], "o", mfc="white", color=ps.PALETTE[0], ms=4)
a.axvline(VT, color="0.4", lw=ps.LW_THIN, ls=":")
a.text(VT + 0.05, 1.0, "$V_T$", fontsize=7, va="top")
a.set(ylim=(0, 1.05), xlabel="$V_G$ (V)", ylabel=r"$C / C_{ox}$", title="C-V")
a.legend(frameon=False, fontsize=7, loc="center left")
b.plot(cv.V, cv.psi_s, color=ps.PALETTE[3])       # surface band bending, the variable that drives everything
b.axhline(2 * cf["phi_F"], color="0.4", lw=ps.LW_THIN, ls=":")
b.text(VG[0] + 0.1, 2 * cf["phi_F"] + 0.03, r"$2\phi_F$", fontsize=7)
b.set(xlabel="$V_G$ (V)", ylabel=r"$\psi_s$ (V)", title="surface band bending")
fig.tight_layout()
os.makedirs(args.outdir, exist_ok=True)
out = os.path.join(args.outdir, "02_mos_capacitor.png")
fig.savefig(out, dpi=150)
print("saved", out)
