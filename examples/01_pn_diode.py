"""Example 1: an abrupt silicon p-n diode, from equilibrium to a forward I-V curve.

Device: p side N_A = 1e16 cm^-3, n side N_D = 1e17 cm^-3, 4 um long, junction at x = 0 (the plan's test diode).
Step 1 solves Poisson's equation with no applied bias and reads off the built-in voltage V_bi, the peak electric
field and the depletion width. Step 2 solves the full drift-diffusion equations at forward biases 0 to 0.5 V and
turns the current into an ideality factor n = (1/U_T) dV/d(ln J): n = 1 means diffusion current, n = 2 means
recombination in the depletion region (SRH, carrier lifetime tau = 1e-8 s here).

Run:  python examples/01_pn_diode.py [--outdir DIR]      (about 2 s; writes 01_pn_diode.png)
"""
import argparse
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from drift_diffusion_tcad import get_constants, solve_equilibrium
from drift_diffusion_tcad import paperstyle as ps
from drift_diffusion_tcad.dd import constant_models, plan_diode, sweep
from drift_diffusion_tcad.poisson.equilibrium1d import gauss_field, vbi

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("--outdir", default="example_out")
args = ap.parse_args()

c = get_constants("codata2022")          # CODATA 2022 constants, n_i = 1e10 cm^-3, eps_Si = 11.7, 300 K
NA, ND = 1e16, 1e17
k = math.asinh(4e-4 / 2 / (2e-8 * 400))  # mesh grading: nodes crowd at the junction (finest cell ~0.2 nm)
dev = plan_diode(801, NA=NA, ND=ND, length=4e-4, k=k, junction="node")
x = dev.mesh.x                           # cm, junction at x = 0

# ---- step 1: equilibrium ---------------------------------------------------------------------------------------
eq = solve_equilibrium(dev, c)
psi = eq.state.psi                       # electrostatic potential (V)
j = int(np.argmin(np.abs(x)))            # the junction node
Vbi = vbi(dev, c)                        # U_T ln(N_A N_D / n_i^2)
Emax = abs(gauss_field(eq, dev, c, j))   # field at the junction from Gauss's law on the solved charge
rho = eq.state.p - eq.state.n + dev.Nd - dev.Na          # net charge / q (cm^-3)
xp = -np.sum((rho * dev.mesh.vol)[x < 0]) / NA            # depleted length on the p side = |charge| / N_A
xn = np.sum((rho * dev.mesh.vol)[x > 0]) / ND
# textbook depletion approximation; the 2 U_T correction accounts for the majority-carrier tails at the edges
W_dep = math.sqrt(2 * c.eps_si_abs * (Vbi - 2 * c.Vt) / c.q * (1 / NA + 1 / ND))
print(f"V_bi            = {Vbi:.5f} V   (numerical potential drop {psi[-1] - psi[0]:.5f} V)")
print(f"peak |E|        = {Emax:.1f} V/cm")
print(f"depletion width = {(xp + xn) * 1e4:.4f} um from the solved charge "
      f"(x_p {xp * 1e4:.4f}, x_n {xn * 1e4:.4f}); depletion approximation (V_bi - 2U_T) {W_dep * 1e4:.4f} um")

# ---- step 2: forward I-V ---------------------------------------------------------------------------------------
V = np.round(np.arange(0.0, 0.5 + 1e-9, 0.01), 4)
res = sweep(dev, "anode", V, c, models=constant_models(tau=1e-8), step=0.01)   # mu_n 400, mu_p 200 cm^2/Vs
J = np.array([r.current["anode"] for r in res])          # A/cm^2, conventional current into the anode
ok = J > 0                                               # J = 0 exactly at V = 0
n_ideal = np.gradient(V[ok], np.log(J[ok])) / c.Vt       # ideality factor along the curve
for v in (0.1, 0.2, 0.3, 0.4, 0.5):
    i = int(np.argmin(np.abs(V[ok] - v)))
    print(f"V = {v:.1f} V: J = {J[ok][i]:.3e} A/cm^2, ideality n = {n_ideal[i]:.3f}")

# ---- figure ----------------------------------------------------------------------------------------------------
ps.apply(usetex=False)
fig, ax = plt.subplots(1, 3, figsize=(ps.DOUBLE, 2.4))
um = x * 1e4
ax[0].plot(um, -psi + 0.56, color=ps.PALETTE[0], label="$E_c$")   # bands drawn with E_g = 1.12 eV
ax[0].plot(um, -psi - 0.56, color=ps.PALETTE[1], label="$E_v$")
ax[0].axhline(0, color=ps.PALETTE[2], ls="--", lw=ps.LW_THIN, label="$E_F$")
ax[0].set(xlim=(-1, 1), xlabel=r"$x$ ($\mu$m)", ylabel="energy (eV)", title="equilibrium bands")
ax[0].legend(frameon=False, fontsize=7)
E = np.abs(np.diff(psi) / np.diff(x))
ax[1].plot(0.5 * (um[1:] + um[:-1]), E / 1e3, color=ps.PALETTE[0])
ax[1].axvspan(-xp * 1e4, xn * 1e4, color=ps.SKY, alpha=0.25, label="depleted")
ax[1].set(xlim=(-0.5, 0.25), xlabel=r"$x$ ($\mu$m)", ylabel=r"$|E|$ (kV/cm)", title="electric field")
ax[1].legend(frameon=False, fontsize=7)
ax[2].semilogy(V[ok], J[ok], color=ps.PALETTE[0])
ax[2].set(xlabel="$V$ (V)", ylabel=r"$J$ (A/cm$^2$)", title="forward I-V")
tw = ax[2].twinx()
tw.plot(V[ok], n_ideal, color=ps.PALETTE[1], ls="--")
tw.set_ylabel("ideality $n$", color=ps.PALETTE[1])
tw.set_ylim(0.9, 2.1)
fig.tight_layout()
os.makedirs(args.outdir, exist_ok=True)
out = os.path.join(args.outdir, "01_pn_diode.png")
fig.savefig(out, dpi=150)
print("saved", out)
