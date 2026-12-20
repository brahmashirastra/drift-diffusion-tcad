"""Convergence: Newton iterations and the stopping-gate values stored with every bias point."""
import streamlit as st

from drift_diffusion_tcad.studio.loader import caption, explain, need_result

st.title("Convergence")
explain(st, "How hard the solver worked at each bias point: the number of Newton iterations and the leftover error when it stopped. Small, steady numbers mean every point is converged.")
arrays, side = need_result(st)
st.caption(caption(side))
sv = side.get("solver") or {}
st.caption(f"solver stop: continuity/J0 <= 1e-12 after a 1e-10 scaled update (dd.solve DDOptions) | "
           f"last point: continuity/J0 {sv.get('stop_continuity_over_J0', '?')}, Poisson {sv.get('stop_poisson_rel', '?')}")
if "/iv/history/iterations" not in arrays:
    st.warning("This result stores no per-bias history (recipe analyses: iv).")
    st.stop()
data = {"V": arrays["/iv/V"], "Newton iterations": arrays["/iv/history/iterations"]}
for k in ("stop_continuity_over_J0", "stop_poisson_rel"):
    if f"/iv/history/{k}" in arrays:
        data[k] = arrays[f"/iv/history/{k}"]
st.dataframe(data)
st.bar_chart({"V": data["V"], "Newton iterations": data["Newton iterations"]}, x="V")
