"""Mobility explorer: evaluates the low-field mobility functions directly (no solver, no result file needed)."""
import numpy as np
import streamlit as st

from drift_diffusion_tcad import paperstyle as ps
from drift_diffusion_tcad.constants import get_constants
from drift_diffusion_tcad.physics.mobility import caughey_thomas, masetti
from drift_diffusion_tcad.studio.loader import fig_ax

mode = st.session_state.get("constants_mode", "codata2022")
c = get_constants(mode)
st.title("Mobility explorer")
st.caption(f"constants mode: {c.mode} | n_i source: {c.sources.get('ni', '')} | parameter sets: Masetti 1983 "
           "Table I (C-07), Caughey-Thomas 1967 Table I; 300 K only (C-40d for field dependence)")
donor = st.selectbox("donor species (Masetti electrons)", ["phosphorus", "arsenic"])
N = st.number_input("total doping N_D + N_A (cm^-3)", min_value=1e12, max_value=1e21, value=1e17, format="%.3e")
cols = st.columns(4)
cols[0].metric("Masetti mu_n", f"{float(np.ravel(masetti(N, 'n', donor))[0]):.1f}")
cols[1].metric("Masetti mu_p", f"{float(np.ravel(masetti(N, 'p', 'boron'))[0]):.1f}")
cols[2].metric("CT mu_n", f"{float(np.ravel(caughey_thomas(N, 'n'))[0]):.1f}")
cols[3].metric("CT mu_p", f"{float(np.ravel(caughey_thomas(N, 'p'))[0]):.1f}")
Ns = np.logspace(14, 21, 200)
fig, ax = fig_ax()
ax.semilogx(Ns, masetti(Ns, "n", donor), color=ps.PALETTE[0], label=f"Masetti n ({donor})")
ax.semilogx(Ns, masetti(Ns, "p", "boron"), color=ps.PALETTE[1], label="Masetti p (B)")
ax.semilogx(Ns, caughey_thomas(Ns, "n"), color=ps.PALETTE[2], ls=ps.DASHES[2], label="CT n")
ax.semilogx(Ns, caughey_thomas(Ns, "p"), color=ps.PALETTE[3], ls=ps.DASHES[3], label="CT p")
ax.axvline(N, color=ps.PALETTE[5], lw=ps.LW_THIN)
ax.set_xlabel(r"total doping (cm$^{-3}$)")
ax.set_ylabel(r"mobility (cm$^2$/V s)")
ax.legend(frameon=False, fontsize=7)
st.pyplot(fig)
