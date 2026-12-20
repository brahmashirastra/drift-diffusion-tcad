"""Equilibrium: bands, field and space charge from the stored zero-bias state; optional depletion estimate."""
import numpy as np
import streamlit as st

from drift_diffusion_tcad import paperstyle as ps
from drift_diffusion_tcad.studio.loader import caption, explain, fig_ax, models_line, need_result

st.title("Equilibrium")
explain(st, "The device with no voltage applied. The Fermi level is flat; the bands bend across the junction by the built-in potential, and that bend is where the electric field and the fixed charge of the depletion region sit.")
arrays, side = need_result(st)
st.caption(caption(side))
st.caption(models_line(side))
if "/equilibrium/psi" not in arrays:
    st.warning("This result has no equilibrium state (recipe analyses: equilibrium).")
    st.stop()
x, psi = arrays["/equilibrium/x"], arrays["/equilibrium/psi"]
view = st.radio("show", ["bands", "field", "space charge"], horizontal=True)
est = st.checkbox("depletion estimate (abrupt, from the contact doping)", value=False)
fig, ax = fig_ax()
if view == "bands":
    Eg = 1.12
    ax.plot(x * 1e4, -psi + Eg / 2, color=ps.PALETTE[0], label="$E_c$")
    ax.plot(x * 1e4, -psi, color=ps.PALETTE[5], ls=ps.DASHES[3], lw=ps.LW_THIN, label="$E_i$")
    ax.plot(x * 1e4, -psi - Eg / 2, color=ps.PALETTE[1], ls=ps.DASHES[1], label="$E_v$")
    ax.axhline(0.0, color=ps.PALETTE[2], ls=ps.DASHES[2], label="$E_F$")
    ax.set_ylabel("energy (eV)")
elif view == "field":
    E = -np.diff(psi) / np.diff(x)
    ax.plot(0.5 * (x[1:] + x[:-1]) * 1e4, np.abs(E), color=ps.PALETTE[0], label="numerical")
    ax.set_ylabel(r"$|E|$ (V/cm)")
    if est:
        c = side.get("constants", {})
        eps = c.get("eps_si", 11.7) * 8.8541878188e-14
        net = arrays["/equilibrium/Nd"] - arrays["/equilibrium/Na"]
        NA, ND = abs(min(net[0], net[-1])), abs(max(net[0], net[-1]))
        Vbi = psi[-1] - psi[0]
        if NA > 0 and ND > 0 and Vbi > 0:
            q = 1.602176634e-19
            W = np.sqrt(2 * eps * abs(Vbi) / q * (1 / NA + 1 / ND))
            st.metric("depletion estimate E_max (V/cm)", f"{q * NA * ND / (NA + ND) * W / eps:.4e}")
else:
    rho = arrays["/equilibrium/p"] - arrays["/equilibrium/n"] + arrays["/equilibrium/Nd"] - arrays["/equilibrium/Na"]
    ax.plot(x * 1e4, rho, color=ps.PALETTE[3])
    ax.set_ylabel(r"$\rho/q$ (cm$^{-3}$)")
ax.set_xlabel(r"$x$ ($\mu$m)")
st.pyplot(fig)
st.metric("potential drop (V)", f"{psi[-1] - psi[0]:.6f}")
