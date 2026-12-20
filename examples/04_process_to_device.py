"""Example 4: from a process simulation to a device: read the implant repo's structure files and solve them.

The process repo (ion-implantation-ted-simulator) writes each simulated wafer as structure.h5 plus a JSON sidecar.
read_structure checks the pair (hashes, units, doses) and converts to cm; to_device1d turns it into a device on a
mesh we choose. Two files from tests/data/handoff are used:
  diode_B30k  boron implant (30 keV) into n-type 1e16 silicon -> a p-n diode: junction depth, V_bi, current at 0.5 V
  chan_B      boron channel implant under a 47.4 nm gate oxide, p-type 1e15 body -> a MOS gate: threshold voltage
The constants are the 'devsim_parity' set (eps_Si 11.1, n_i 1e10) so the results can be compared with the DEVSIM
runs stored next to the files (devsim_*_results.json): the same structures solved by an independent simulator.

Run:  python examples/04_process_to_device.py [--outdir DIR]      (about 2 s; writes 04_process_to_device.png)
"""
import argparse
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from drift_diffusion_tcad import get_constants, read_structure
from drift_diffusion_tcad import paperstyle as ps
from drift_diffusion_tcad.dd import sweep
from drift_diffusion_tcad.devsim_mesh import mesh_points
from drift_diffusion_tcad.mesh.grid1d import Mesh1D
from drift_diffusion_tcad.mos.quasi_static import mos_cv_device, threshold_voltage_device

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("--outdir", default="example_out")
args = ap.parse_args()
DATA = Path(__file__).resolve().parent.parent / "tests" / "data" / "handoff"
c = get_constants("devsim_parity")

# ---- the diode file -------------------------------------------------------------------------------------------
sd = read_structure(DATA / "diode_B30k")
print(f"diode_B30k: made by {sd.provenance['producer']['repo']} {sd.provenance['producer']['version']}, "
      f"boron dose {sd.doses['boron']:.3e} cm^-2, background {sd.background['type']} {sd.background['concentration_cm3']:.0e}")
xj = sd.junction_depths()[0]                          # depth where net doping changes sign (cm)
# device mesh: 2 nm cells through the junction region, coarser below; the profile is remapped dose-conserving
x = np.concatenate([np.arange(0, 0.6e-4 + 1e-12, 2e-7), 0.6e-4 + np.linspace(0, 1.4e-4, 300)[1:]])
dd = sd.to_device1d(Mesh1D(x))                        # contacts "top" (surface, p side) and "bottom"
V = np.round(np.arange(0.0, 0.5 + 1e-9, 0.05), 3)
res = sweep(dd, "top", V, c, step=0.05)
J = np.array([r.current["top"] for r in res])
psi0 = res[0].state.psi
ref = json.loads((DATA / "devsim_diode_results.json").read_text())["file (nominal)"]
print(f"  junction depth x_j = {xj * 1e7:.1f} nm         (DEVSIM run: {ref['xj_nm']:.1f} nm)")
print(f"  built-in drop      = {psi0[-1] - psi0[0]:.6f} V    (DEVSIM: {ref['Vbi_V']:.6f} V)")
print(f"  J at 0.5 V         = {J[-1]:.6e} A/cm^2 (DEVSIM: {ref['I05_A_cm2']:.6e})")

# ---- the MOS gate file ----------------------------------------------------------------------------------------
sm = read_structure(DATA / "chan_B")
tox = sm.t_ox
# DEVSIM's own node set: oxide cells t_ox/20, 0.1 nm at the interface, growing to 50 nm at 3 um depth
xm = mesh_points([(-tox, tox / 20), (0.0, 1e-8), (3e-4, 5e-6)])
mat = np.where(0.5 * (xm[1:] + xm[:-1]) < 0, "SiO2", "Si").astype(object)
dm = sm.to_device1d(Mesh1D(xm, mat), gate=True, phi_ms=0.0, Qf=0.0)   # ideal gate, no oxide charge
VT = threshold_voltage_device(dm, c)
cv = mos_cv_device(dm, np.linspace(-3.0, 6.0, 61), c)
refm = json.loads((DATA / "devsim_mos_results.json").read_text())["file: 47.4 nm oxide, B 2e12 (Si 1.97e12)"]
print(f"chan_B: oxide {tox * 1e7:.2f} nm, boron dose in Si {sm.doses['boron']:.3e} cm^-2")
print(f"  C_ox = {cv.C_ox * 1e9:.2f} nF/cm^2,  V_T = {VT:.6f} V   (DEVSIM: {refm['V_T_V']:.6f} V)")

# ---- figure ---------------------------------------------------------------------------------------------------
ps.apply(usetex=False)
fig, ax = plt.subplots(1, 3, figsize=(ps.DOUBLE, 2.4))
ax[0].semilogy(sd.x * 1e4, sd.species["boron"], color=ps.PALETTE[1], label="boron (implant)")
ax[0].semilogy(sd.x * 1e4, sd.donors, color=ps.PALETTE[0], ls="--", label="donors (background)")
ax[0].axvline(xj * 1e4, color="0.4", lw=ps.LW_THIN, ls=":")
ax[0].text(xj * 1e4 + 0.02, 3e18, "$x_j$", fontsize=7)
ax[0].set(xlim=(0, 1.0), ylim=(1e14, 1e19), xlabel=r"depth ($\mu$m)", ylabel=r"cm$^{-3}$", title=ps.setname("diode_B30k"))
ax[0].legend(frameon=False, fontsize=6, loc="lower left")
ax[1].semilogy(V[1:], J[1:], "o-", color=ps.PALETTE[0], mfc="white", ms=3)
ax[1].set(xlabel="$V$ (V)", ylabel=r"$J$ (A/cm$^2$)", title="its forward I-V")
ax[2].plot(cv.V, cv.C_lf / cv.C_ox, color=ps.PALETTE[0], label="LF")
ax[2].plot(cv.V, cv.C_hf / cv.C_ox, color=ps.PALETTE[1], ls="--", label="HF")
ax[2].axvline(VT, color="0.4", lw=ps.LW_THIN, ls=":")
ax[2].text(VT + 0.1, 0.1, "$V_T$", fontsize=7)
ax[2].set(ylim=(0, 1.05), xlabel="$V_G$ (V)", ylabel=r"$C/C_{ox}$", title=ps.setname("chan_B") + " gate C-V")
ax[2].legend(frameon=False, fontsize=7)
fig.tight_layout()
os.makedirs(args.outdir, exist_ok=True)
out = os.path.join(args.outdir, "04_process_to_device.png")
fig.savefig(out, dpi=150)
print("saved", out)
