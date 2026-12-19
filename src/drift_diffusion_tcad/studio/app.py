"""Studio entry point: `streamlit run app.py` (or `python -m drift_diffusion_tcad studio RESULT`)."""
from pathlib import Path

import streamlit as st

HERE = Path(__file__).parent / "pages"
st.set_page_config(page_title="drift-diffusion-tcad studio", layout="wide")
pages = [st.Page(str(HERE / f), title=t) for f, t in (
    ("structure.py", "Structure browser"), ("equilibrium.py", "Equilibrium"), ("bias.py", "Bias sweep"),
    ("cv.py", "C-V"), ("mobility.py", "Mobility explorer"), ("convergence.py", "Convergence"))]
st.navigation(pages).run()
