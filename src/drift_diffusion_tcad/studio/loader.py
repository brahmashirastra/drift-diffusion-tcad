"""Studio data layer: read result / structure files (cached on path and modification time) and format the provenance
caption. Imports no solver entry point (a test greps studio/ for the solver prefix)."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

RESULT_ENV = "DDTCAD_RESULT"
STRUCTURE_ENV = "DDTCAD_STRUCTURE"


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


def need_result(st):
    """Return (arrays, sidecar) or stop the page with a message naming how to give a result file."""
    p = result_path(st)
    if not p:
        st.caption("constants mode: none loaded | n_i source: none loaded")
        st.info(f"No result file: run `python -m drift_diffusion_tcad studio RESULT` or set {RESULT_ENV}.")
        st.stop()
    return load_result(st, p)


def fig_ax(**kw):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .. import paperstyle as ps
    ps.apply(usetex=False)
    return plt.subplots(figsize=ps.figsize(ps.ONEHALF), **kw)
