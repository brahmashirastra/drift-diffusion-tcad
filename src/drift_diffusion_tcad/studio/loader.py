"""Studio data layer: read result / structure files (cached on path and modification time) and format the provenance
caption. Imports no solver entry point (a test greps studio/ for the solver prefix; the Playground page is the one
declared exception). With no file given, pages open the bundled example results in studio/example/ (made by
studio/example/make_example.py with the package's own recipe runner)."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

RESULT_ENV = "DDTCAD_RESULT"
STRUCTURE_ENV = "DDTCAD_STRUCTURE"
EXAMPLE_DIR = Path(__file__).parent / "example"
EXAMPLES = {"diode": EXAMPLE_DIR / "result_diode", "mos": EXAMPLE_DIR / "result_mos"}
EXAMPLE_STRUCTURE = EXAMPLE_DIR / "diode_B30k"
EXAMPLE_TEXT = {
    "diode": "p+/n diode made from the implant repo's handoff file (boron 30 keV, 1e14 cm^-2 into n-type 1e16, "
             "annealed), DEVSIM-parity physics",
    "mos": "MOS capacitor made from the oxidation repo's handoff file (grown oxide on a uniform boron substrate)",
}


def _mtime(path) -> float:
    from ..io.schema import stem_paths
    h5, js = stem_paths(path)
    return max(Path(h5).stat().st_mtime, Path(js).stat().st_mtime)


def result_path(st) -> str | None:
    """Result stem from session state, then the environment."""
    return st.session_state.get("result_path") or os.environ.get(RESULT_ENV)


def structure_path(st) -> str | None:
    return st.session_state.get("structure_path") or os.environ.get(STRUCTURE_ENV)


def load_result(st, path):
    """read_results behind st.cache_data keyed on (path, mtime)."""
    from ..io.results import read_results

    @st.cache_data(show_spinner=False)
    def _load(p, mtime):
        r = read_results(p)
        return {k: np.asarray(v) for k, v in r["arrays"].items()}, r["sidecar"]
    return _load(str(path), _mtime(path))


def load_structure(st, path):
    from ..io.structure_reader import read_structure

    @st.cache_data(show_spinner=False)
    def _load(p, mtime):
        s = read_structure(p)
        return s
    return _load(str(path), _mtime(path))


def caption(side: dict) -> str:
    """First caption of a result page: constants mode, n_i source, structure producer and schema."""
    c = side.get("constants", {})
    s = side.get("structure") or {}
    prod = (s.get("producer") or {})
    return (f"constants mode: {c.get('constants_mode', '?')} | n_i source: {c.get('ni_source', '?')} | "
            f"structure: {prod.get('repo', 'none')} {prod.get('version', '')} schema {s.get('structure_schema', '-')}")


def models_line(side: dict) -> str:
    sv = side.get("solver") or {}
    return (f"mobility model: {sv.get('mobility_model', '?')} | recombination: {sv.get('recombination', '?')} | "
            f"dopants: {sv.get('dopant_n', '?')}, {sv.get('dopant_p', '?')}")


def example_banner(st, kind: str) -> None:
    st.info(f"Showing the bundled example: {EXAMPLE_TEXT[kind]}. To open your own run: "
            f"`python -m drift_diffusion_tcad studio RESULT` (or set {RESULT_ENV}). "
            "To change the device live, use the Playground page.")


def need_result(st, kind: str = "diode"):
    """Return (arrays, sidecar). With no result file given, fall back to the bundled example of ``kind`` ("diode"
    or "mos") and say so on the page; stop with a message only if the example files are missing too."""
    p = result_path(st)
    if not p:
        ex = EXAMPLES[kind]
        if not (ex.with_suffix(".h5").exists() and ex.with_suffix(".json").exists()):
            st.caption("constants mode: none loaded | n_i source: none loaded")
            st.info(f"No result file: run `python -m drift_diffusion_tcad studio RESULT` or set {RESULT_ENV}.")
            st.stop()
        example_banner(st, kind)
        p = ex
    return load_result(st, p)


def need_structure(st):
    """Structure stem from session state / environment, else the bundled example structure (None if missing)."""
    p = structure_path(st)
    if p:
        return p, False
    if EXAMPLE_STRUCTURE.with_suffix(".h5").exists():
        return EXAMPLE_STRUCTURE, True
    return None, False


def explain(st, text: str) -> None:
    """One or two plain sentences under the title: what the page shows."""
    st.markdown(f"<div style='font-size:1.02rem;opacity:0.85;margin-bottom:0.4rem'>{text}</div>",
                unsafe_allow_html=True)


def show(st, fig) -> None:
    """st.pyplot, then close the figure so long sessions do not pile up open matplotlib figures."""
    import matplotlib.pyplot as plt
    st.pyplot(fig)
    plt.close(fig)


def fig_ax(**kw):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .. import paperstyle as ps
    ps.apply(usetex=False)
    return plt.subplots(figsize=ps.figsize(ps.ONEHALF), **kw)
