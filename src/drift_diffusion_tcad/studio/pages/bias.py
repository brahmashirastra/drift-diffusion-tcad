"""Bias sweep: I-V with 59.5 and 119 mV/dec guides, local slope, and the band diagram at the chosen bias."""
import math

import numpy as np
import streamlit as st

from drift_diffusion_tcad import paperstyle as ps
from drift_diffusion_tcad.studio.loader import caption, explain, fig_ax, models_line, need_result

st.title("Bias sweep")
explain(st, "Forward-bias current of a stored run. On a log scale an ideal diode is a straight line rising one decade every 59.5 mV (dashed); recombination in the junction bends it toward 119 mV per decade. Move the slider to see the band diagram at that voltage: the gap between the electron and hole quasi-Fermi levels is the applied voltage.")
arrays, side = need_result(st)
st.caption(caption(side))
st.caption(models_line(side))
if "/iv/V" not in arrays:
    st.warning("This result has no bias sweep (recipe analyses: iv).")
    st.stop()
V, J = arrays["/iv/V"], arrays["/iv/J"]
v = st.select_slider("bias (V)", options=[float(a) for a in V], value=float(V[0]))
k = int(np.argmin(np.abs(V - v)))
st.metric("J (A/cm^2)", f"{J[k]:.4e}")
T = side.get("constants", {}).get("T", 300.0)
Vt = T * 8.617333262e-5
fig, ax = fig_ax()
ok = (V > 0) & (np.abs(J) > 0)
ax.semilogy(V[ok], np.abs(J[ok]), color=ps.PALETTE[0], marker=ps.MARKERS[0], label="simulated")
if ok.sum() >= 2:
    v0, j0 = V[ok][0], abs(J[ok][0])
    ax.semilogy(V[ok], j0 * np.exp((V[ok] - v0) / Vt), color=ps.PALETTE[1], ls=ps.DASHES[1],
                label=f"{math.log(10) * Vt * 1e3:.1f} mV/dec")
    ax.semilogy(V[ok], j0 * np.exp((V[ok] - v0) / (2 * Vt)), color=ps.PALETTE[2], ls=ps.DASHES[2],
                label=f"{2 * math.log(10) * Vt * 1e3:.0f} mV/dec")
ax.set_xlabel("$V$ (V)")
ax.set_ylabel(r"$|J|$ (A/cm$^2$)")
ax.legend(frameon=False)
st.pyplot(fig)
if ok.sum() >= 3:
    sl = np.gradient(V[ok], np.log10(np.abs(J[ok]))) * 1e3
    st.line_chart({"V": V[ok], "local slope (mV/dec)": sl}, x="V")
if "/iv/states/psi" in arrays:
    x = arrays["/iv/states/x"] if "/iv/states/x" in arrays else arrays.get("/equilibrium/x")
    if x is not None:
        psi = arrays["/iv/states/psi"][k]
        n, p = arrays["/iv/states/n"][k], arrays["/iv/states/p"][k]
        phin, phip = psi - Vt * np.log(n / 1e10), psi + Vt * np.log(p / 1e10)
        fig2, ax2 = fig_ax()
        ax2.plot(x * 1e4, -psi, color=ps.PALETTE[5], ls=ps.DASHES[3], label="$E_i$")
        ax2.plot(x * 1e4, -phin, color=ps.PALETTE[0], label=r"$E_{Fn}$")
        ax2.plot(x * 1e4, -phip, color=ps.PALETTE[1], ls=ps.DASHES[1], label=r"$E_{Fp}$")
        ax2.set_xlabel(r"$x$ ($\mu$m)")
        ax2.set_ylabel("energy (eV)")
        ax2.legend(frameon=False)
        st.pyplot(fig2)
