"""C-V: low- and high-frequency curves with V_FB, C_min and V_T marked."""
import numpy as np
import streamlit as st

from drift_diffusion_tcad import paperstyle as ps
from drift_diffusion_tcad.studio.loader import caption, explain, fig_ax, need_result

st.title("C-V")
explain(st, "Capacitance of a MOS capacitor against gate voltage, divided by the oxide capacitance. Left: holes pile up at the surface (accumulation, C = C_ox). Middle: the surface empties (depletion, C drops). Right: electrons form an inversion layer; at low frequency (LF) they follow the signal and C climbs back, at high frequency (HF) they cannot.")
arrays, side = need_result(st, kind="mos")
st.caption(caption(side))
cvs = (side.get("summary") or {}).get("cv") or {}
st.caption(f"HF definition: {cvs.get('hf_mode', '?')} | Q_f: {(side.get('device') or {}).get('Qf_cm2')} cm^-2 "
           f"({(side.get('device') or {}).get('Qf_rule')})")
if "/ac/f" in arrays:
    st.subheader("Small-signal C and G against frequency")
    Vs, fs = arrays["/ac/V"], arrays["/ac/f"]
    kv = st.selectbox("dc bias (V)", list(range(len(Vs))), format_func=lambda i: f"{Vs[i]:g}")
    figa, axa = fig_ax()
    axa.semilogx(fs, arrays["/ac/C"][kv] * 1e9, color=ps.PALETTE[0], marker="o", label="C (nF/cm$^2$)")
    axa.set_xlabel("$f$ (Hz)")
    axa.set_ylabel(r"$C$ (nF/cm$^2$)")
    st.pyplot(figa)
    st.metric("C at the lowest f (nF/cm^2)", f"{arrays['/ac/C'][kv][0] * 1e9:.5g}")
    st.dataframe({"f (Hz)": fs, "C (F/cm^2)": arrays["/ac/C"][kv], "G (S/cm^2)": arrays["/ac/G"][kv]})
if "/cv/V" not in arrays:
    if "/ac/f" not in arrays:
        st.warning("This result has no C-V (recipe analyses: cv) and no AC sweep (ac).")
    st.stop()
V = arrays["/cv/V"]
cox = cvs.get("C_ox_F_cm2", 1.0)
lf, hf = arrays["/cv/C_lf"] / cox, arrays["/cv/C_hf"] / cox
cols = st.columns(3)
cols[0].metric("V_FB (V)", f"{cvs.get('V_FB_V', float('nan')):.4f}")
cols[1].metric("V_T (V)", f"{cvs.get('V_T_V', float('nan')):.4f}")
cols[2].metric("C_min/C_ox (LF, on this grid)", f"{lf.min():.4f}")
fig, ax = fig_ax()
ax.plot(V, lf, color=ps.PALETTE[0], label="LF")
ax.plot(V, hf, color=ps.PALETTE[1], ls=ps.DASHES[1], label="HF")
for key, col in (("V_FB_V", ps.PALETTE[5]), ("V_T_V", ps.PALETTE[3])):
    if key in cvs:
        ax.axvline(cvs[key], color=col, ls=ps.DASHES[3], lw=ps.LW_THIN)
ax.plot([V[int(np.argmin(lf))]], [lf.min()], ls="none", marker="o", color=ps.PALETTE[0])
ax.set_xlabel("$V_G$ (V)")
ax.set_ylabel(r"$C/C_{ox}$")
ax.set_ylim(0, 1.05)
ax.legend(frameon=False)
st.pyplot(fig)
