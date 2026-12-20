"""Example 3: junction capacitance from a small-signal (AC) solve, and the doping read back from a 1/C^2 plot.

Device: the abrupt p-n diode of example 1 (N_A = 1e16, N_D = 1e17 cm^-3). At each reverse bias V the code solves the
dc drift-diffusion state, linearises it, applies a tiny 1 Hz signal and reads C = Im(Y)/omega from the admittance Y
(ac.small_signal.junction_capacitance). Nothing about depletion layers is assumed. The depletion picture then
predicts a straight Mott-Schottky line,

    1/C^2 = 2 (V_0 - V) / (q eps_Si N_eff),   N_eff = N_A N_D / (N_A + N_D),   V_0 = V_bi - 2 U_T,

so the slope gives the (lighter-side) doping back and the intercept gives the built-in voltage. This is how doping
is measured on real wafers with a C-V meter.

Run:  python examples/03_ac_capacitance.py [--outdir DIR]      (about 3 s; writes 03_ac_capacitance.png)
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from drift_diffusion_tcad import get_constants
from drift_diffusion_tcad import paperstyle as ps
from drift_diffusion_tcad.ac.small_signal import junction_capacitance
from drift_diffusion_tcad.dd import plan_diode
from drift_diffusion_tcad.poisson.equilibrium1d import vbi

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("--outdir", default="example_out")
args = ap.parse_args()

c = get_constants("codata2022")
NA, ND = 1e16, 1e17
dev = plan_diode(400, NA=NA, ND=ND, length=4e-4)        # contacts "anode" (p side, x = -2 um) and "cathode"
V = np.linspace(0.0, -5.0, 11)                          # reverse bias on the anode (V)
C, G = junction_capacitance(dev, c, V, f=1.0)           # F/cm^2 and S/cm^2 per bias point

# ---- Mott-Schottky fit: a straight line through (V, 1/C^2) ----------------------------------------------------
y = 1.0 / C**2
slope, icept = np.polyfit(V, y, 1)
N_fit = -2.0 / (c.q * c.eps_si_abs * slope)             # doping from the slope (cm^-3)
V0_fit = -icept / slope                                 # where the line crosses 1/C^2 = 0 (V)
N_eff = NA * ND / (NA + ND)
for v, cc in zip(V[::2], C[::2]):
    print(f"V = {v:5.1f} V: C_j = {cc * 1e9:7.3f} nF/cm^2")
print(f"N_eff from slope  = {N_fit:.4e} cm^-3  (N_A N_D/(N_A+N_D) = {N_eff:.4e}, "
      f"error {100 * (N_fit / N_eff - 1):+.2f} %)")
print(f"intercept V_0     = {V0_fit:.4f} V  (V_bi - 2U_T = {vbi(dev, c) - 2 * c.Vt:.4f} V)")
print(f"largest |fit residual| = {np.max(np.abs(y - np.polyval([slope, icept], V)) / y) * 100:.3f} % of 1/C^2")

# ---- figure ----------------------------------------------------------------------------------------------------
ps.apply(usetex=False)
fig, (a, b) = plt.subplots(1, 2, figsize=(ps.DOUBLE, 2.6))
a.plot(-V, C * 1e9, "o-", color=ps.PALETTE[0], mfc="white", ms=4)
a.set(xlabel="reverse bias $-V$ (V)", ylabel=r"$C_j$ (nF/cm$^2$)", title="junction capacitance")
Vline = np.linspace(V0_fit, V[-1], 50)
b.plot(-V, y, "o", color=ps.PALETTE[0], mfc="white", ms=4, label="AC solve")
b.plot(-Vline, np.polyval([slope, icept], Vline), color=ps.PALETTE[1], ls="--", lw=ps.LW_THIN,
       label=f"fit: $N$ = {N_fit / 1e15:.3f}e15 cm$^{{-3}}$")
b.axvline(-V0_fit, color="0.5", lw=ps.LW_THIN, ls=":")
b.text(-V0_fit + 0.1, 0.9 * y.max(), "$V = V_0$", fontsize=7)
b.set(xlabel="reverse bias $-V$ (V)", ylabel=r"$1/C^2$ (cm$^4$/F$^2$)", title="Mott-Schottky plot")
b.legend(frameon=False, fontsize=7, loc="lower right")
fig.tight_layout()
os.makedirs(args.outdir, exist_ok=True)
out = os.path.join(args.outdir, "03_ac_capacitance.png")
fig.savefig(out, dpi=150)
print("saved", out)
