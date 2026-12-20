"""Mobility explorer: evaluates the low-field mobility functions directly (no solver, no result file needed)."""
import numpy as np
import streamlit as st

from drift_diffusion_tcad import paperstyle as ps
from drift_diffusion_tcad.constants import get_constants
from drift_diffusion_tcad.physics.mobility import caughey_thomas, drift_velocity, masetti
from drift_diffusion_tcad.studio.loader import explain, fig_ax

mode = st.session_state.get("constants_mode", "codata2022")
c = get_constants(mode)
st.title("Mobility explorer")
explain(st, "How fast carriers move per volt per cm. More dopant atoms scatter carriers, so mobility falls with doping (low-field tab); at high fields the speed saturates near 1e7 cm/s (high-field tab). Computed directly from the model formulas.")
st.caption(f"constants mode: {c.mode} | n_i source: {c.sources.get('ni', '')} | parameter sets: Masetti 1983 "
           "Table I (C-07), Caughey-Thomas 1967 Table I; Canali 1975 eq. 2 and Table I (C-40d); 300 K")
low, high = st.tabs(["low field", "high field (Canali)"])
with low:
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

with high:
    carrier = st.radio("carrier", ["n", "p"], horizontal=True)
    Nh = st.number_input("total doping for mu_low (cm^-3)", min_value=1e12, max_value=1e21, value=1e16, format="%.3e",
                         key="Nh")
    mu0 = float(np.ravel(masetti(Nh, carrier, "phosphorus" if carrier == "n" else "boron"))[0])
    E = np.logspace(2, 6, 200)
    fig2, ax2 = fig_ax()
    ax2.loglog(E, drift_velocity(mu0, E, carrier, canali_set="eq2"), color=ps.PALETTE[0], label="Canali eq. 2")
    ax2.loglog(E, drift_velocity(mu0, E, carrier, canali_set="tableI"), color=ps.PALETTE[1], ls=ps.DASHES[1],
               label="Canali Table I")
    ax2.loglog(E, mu0 * E, color=ps.PALETTE[5], ls=ps.DASHES[3], lw=ps.LW_THIN, label=r"$\mu_{low} E$")
    ax2.set_xlabel("field $E$ (V/cm)")
    ax2.set_ylabel("drift velocity (cm/s)")
    ax2.legend(frameon=False, fontsize=7)
    st.pyplot(fig2)
    st.metric("v at 1e5 V/cm, eq. 2 (cm/s)", f"{float(np.ravel(drift_velocity(mu0, 1e5, carrier))[0]):.4e}")
