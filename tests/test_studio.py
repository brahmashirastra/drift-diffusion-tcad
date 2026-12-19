"""D9 studio (specs D9; SPEC.md D9 rows): Streamlit pages driven headless with streamlit.testing.v1.AppTest.

SPEC rows: test_studio_pages_smoke (T8: every page runs without exception and its first caption contains
"constants mode:" and "n_i source:"), test_studio_b1_metric (exact string: B1 diode, slider to 0.5 V, metric
1.8155e-02, DEVSIM's float128 1.8155154839e-02 A/cm^2, guide D4/D9; the result file is made here by the package on
DEVSIM's node set), the "never calls the solver" rule (grep of studio/ for the solver prefix, guide D9 pitfalls).
Skipped when streamlit is not installed (optional extra).
"""
from pathlib import Path

import pytest

st_testing = pytest.importorskip("streamlit.testing.v1")
AppTest = st_testing.AppTest

ROOT = Path(__file__).resolve().parent.parent
STUDIO = ROOT / "src" / "drift_diffusion_tcad" / "studio"
PAGES = ["structure", "equilibrium", "bias", "cv", "mobility", "convergence"]
DATA = Path(__file__).parent / "data" / "handoff"


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    from drift_diffusion_tcad.constants import get_constants
    from drift_diffusion_tcad.devsim_mesh import devsim_diode_device
    from drift_diffusion_tcad.io.results import write_results
    from drift_diffusion_tcad.physics.models import ModelSet
    from drift_diffusion_tcad.recipe import run_device, run_recipe

    d = tmp_path_factory.mktemp("studio")
    c = get_constants("devsim_parity")
    dev = devsim_diode_device()
    models = ModelSet(mobility="constant", recombination=("srh",), tau_n=1e-8, tau_p=1e-8)   # diode_1d.py l.24-25
    arrays, summary, prov = run_device(dev, c, {"equilibrium": True, "iv": {"contact": "top", "V": [0.3, 0.4, 0.5]}},
                                       models)
    write_results(d / "b1", arrays, {"constants": c.provenance(), "solver": prov, "summary": summary,
                                     "structure": {}, "device": {"n_nodes": dev.mesh.n_nodes}})
    import json
    rec = {"recipe_version": "1.0", "name": "ox", "structure": str(DATA / "ox_structure"),
           "analyses": {"cv": {"V": [-2.0, 0.0, 1.0, 3.0]}}, "output": str(d / "ox")}
    (d / "ox.json").write_text(json.dumps(rec))
    run_recipe(d / "ox.json")
    return {"b1": str(d / "b1"), "cv": str(d / "ox")}


def _page(name, results, result="b1"):
    at = AppTest.from_file(str(STUDIO / "pages" / f"{name}.py"), default_timeout=60)
    at.session_state["result_path"] = results["cv" if name == "cv" else result]
    at.session_state["structure_path"] = str(DATA / "diode_B30k")
    return at.run()


@pytest.mark.medium
@pytest.mark.parametrize("name", PAGES)
def test_studio_pages_smoke(results, name):
    at = _page(name, results)
    assert not at.exception, at.exception
    first = at.caption[0].value
    assert "constants mode:" in first and "n_i source:" in first, first


def test_studio_b1_metric(results):
    at = _page("bias", results)
    at.select_slider[0].set_value(0.5).run()
    assert not at.exception
    assert at.metric[0].value == "1.8155e-02"


def test_studio_pages_need_a_result():
    at = AppTest.from_file(str(STUDIO / "pages" / "bias.py"), default_timeout=30).run()
    assert not at.exception
    assert "constants mode:" in at.caption[0].value


def test_studio_never_calls_solver():
    """Guide D9 pitfalls: no page or loader imports a solver entry point (grep for the solver prefix)."""
    hits = [f"{p.name}:{i}" for p in STUDIO.rglob("*.py") for i, ln in enumerate(p.read_text().splitlines(), 1)
            if "solve" + "_" in ln]
    assert not hits, hits


def test_studio_app_navigation(results, monkeypatch):
    monkeypatch.setenv("DDTCAD_RESULT", results["b1"])
    at = AppTest.from_file(str(STUDIO / "app.py"), default_timeout=60).run()
    assert not at.exception, at.exception
    assert "constants mode:" in at.caption[0].value


def test_cli_studio_command(capsys):
    from drift_diffusion_tcad.cli import main
    assert main(["studio", "x", "--print-command"]) == 0
    assert "streamlit run" in capsys.readouterr().out


def test_studio_mobility_values():
    """The explorer shows the package's own numbers: Masetti holes 160.3 and CT holes 96.5 cm^2/Vs at 1e18 (F14
    caption values); the high-field tab draws without error."""
    at = AppTest.from_file(str(STUDIO / "pages" / "mobility.py"), default_timeout=60).run()
    at.number_input[0].set_value(1e18).run()
    assert not at.exception
    vals = {m.label: m.value for m in at.metric}
    assert vals["Masetti mu_p"] == "160.3" and vals["CT mu_p"] == "96.5"
    assert "v at 1e5 V/cm, eq. 2 (cm/s)" in vals


def test_studio_ac_table(tmp_path):
    """C-V page shows the small-signal table of an ac result (D8; skipped until ac.small_signal is in the build)."""
    pytest.importorskip("drift_diffusion_tcad.ac.small_signal")
    import json

    from drift_diffusion_tcad.recipe import run_recipe
    rec = {"recipe_version": "1.0", "name": "a", "structure": str(DATA / "diode_B30k"), "constants": "devsim_parity",
           "analyses": {"ac": {"V": [-2.0], "f_Hz": [0.0, 1e6]}}, "output": str(tmp_path / "a")}
    (tmp_path / "a.json").write_text(json.dumps(rec))
    out = run_recipe(tmp_path / "a.json")
    at = AppTest.from_file(str(STUDIO / "pages" / "cv.py"), default_timeout=60)
    at.session_state["result_path"] = str(out["result"])
    at.run()
    assert not at.exception, at.exception
    assert "constants mode: devsim_parity" in at.caption[0].value
    assert at.metric[0].value == f"{out['arrays']['/ac/C'][0, 0] * 1e9:.5g}"
