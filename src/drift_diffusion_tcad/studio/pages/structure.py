"""Structure browser: the process structure file as the device reads it (doping, regions, provenance)."""
import numpy as np
import streamlit as st

from drift_diffusion_tcad import paperstyle as ps
from drift_diffusion_tcad.studio.loader import fig_ax, load_structure, structure_path

st.title("Structure browser")
p = structure_path(st)
if not p:
    st.caption("constants mode: not applicable (process file) | n_i source: not used")
    st.info("No structure file: pass --structure STEM or set DDTCAD_STRUCTURE.")
    st.stop()
s = load_structure(st, p)
pc = (s.provenance.get("process_constants") or {}).get("mode", "?")
st.caption(f"constants mode: not applicable (process file; process constants {pc}) | n_i source: not used | "
           f"producer: {(s.provenance.get('producer') or {}).get('repo')} "
           f"{(s.provenance.get('producer') or {}).get('version')} | schema {s.schema_version} | parameter sets: "
           f"{', '.join(sorted((s.provenance.get('parameter_sets') or {}).keys()))}")
cols = st.columns(3)
cols[0].metric("oxide (nm)", f"{s.t_ox * 1e7:.4g}")
cols[1].metric("dimension", str(s.dimension))
xj = s.junction_depths()
cols[2].metric("junction depth (nm)", f"{xj[0] * 1e7:.4g}" if xj else "none")
fig, ax = fig_ax()
d = s.depth * 1e4
nd = s.donors if s.dimension == 1 else s.donors[:, -1]
na = s.acceptors if s.dimension == 1 else s.acceptors[:, -1]
ax.semilogy(d, np.maximum(nd, 1.0), color=ps.PALETTE[0], label="$N_D$")
ax.semilogy(d, np.maximum(na, 1.0), color=ps.PALETTE[1], ls=ps.DASHES[1], label="$N_A$")
ax.set_ylim(max(1e12, min(nd.max(), na.max(), 1e30) / 1e6), None)
ax.set_xlabel(r"depth ($\mu$m)")
ax.set_ylabel(r"concentration (cm$^{-3}$)")
ax.legend(frameon=False)
st.pyplot(fig)
st.write({"species": {k: {"type": s.dopant_types[k], "dose_cm2": s.doses[k]} for k in s.species},
          "background": s.background, "regions": f"Si [0, {s.depth[-1] * 1e4:.4g}] um" +
          (f"; SiO2 [-{s.t_ox * 1e7:.4g} nm, 0)" if s.t_ox > 0 else ""), "warnings": s.warnings})
