"""Studio entry point: `streamlit run app.py` (or `python -m drift_diffusion_tcad studio RESULT`).

Opens with no file: the Playground solves live, and the result pages fall back to the bundled example results in
studio/example/ when no RESULT is given."""
from pathlib import Path

import streamlit as st

HERE = Path(__file__).parent / "pages"
st.set_page_config(page_title="drift-diffusion-tcad studio", layout="wide")
pages = {
    "Try it live": [st.Page(str(HERE / "playground.py"), title="Playground", default=True)],
    "Stored results": [st.Page(str(HERE / f), title=t) for f, t in (
        ("structure.py", "Structure browser"), ("equilibrium.py", "Equilibrium"), ("bias.py", "Bias sweep"),
        ("cv.py", "C-V"), ("convergence.py", "Convergence"))],
    "Models": [st.Page(str(HERE / "mobility.py"), title="Mobility explorer")],
}
with st.sidebar:
    st.markdown("**drift-diffusion-tcad studio**")
    st.markdown("<small>Playground runs the solver as you move the sliders. Stored-result pages show your result "
                "file, or the bundled example when none is given.</small>", unsafe_allow_html=True)
st.navigation(pages).run()
