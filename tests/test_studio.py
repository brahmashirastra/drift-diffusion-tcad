"""D9 studio (specs D9; SPEC.md D9 rows): Streamlit pages driven headless with streamlit.testing.v1.AppTest.

SPEC rows: test_studio_pages_smoke (T8: every page runs without exception and its first caption contains
"constants mode:" and "n_i source:"), test_studio_b1_metric (exact string: B1 diode, slider to 0.5 V, metric
1.8155e-02, DEVSIM's float128 1.8155154839e-02 A/cm^2, guide D4/D9; the result file is made here by the package on
DEVSIM's node set), the "never calls the solver" rule (grep of studio/ for the solver prefix, guide D9 pitfalls; the
Playground page is the one declared exception: it exists to solve live). Pages with no file open the bundled example
(studio/example/). Skipped when streamlit is not installed (optional extra).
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


@pytest.mark.parametrize("name", PAGES)
def test_studio_pages_open_bundled_example(name):
    """No result file: every page still draws, from the bundled example, and says so."""
    at = AppTest.from_file(str(STUDIO / "pages" / f"{name}.py"), default_timeout=60).run()
    assert not at.exception, at.exception
    assert "constants mode:" in at.caption[0].value
    if name != "mobility":
        assert any("bundled example" in i.value for i in at.info), [i.value for i in at.info]
    if name == "bias":
        assert at.metric[0].value                      # J at the first bias of the example sweep
    if name == "cv":
        assert "constants mode: codata2022" in at.caption[0].value   # the MOS example, not the diode


def test_studio_example_is_reproducible(tmp_path):
    """The bundled example equals a fresh run of its own recipe (make_example.py) to 1e-12."""
    import json
    import shutil

    import numpy as np

    from drift_diffusion_tcad.io.results import read_results
    from drift_diffusion_tcad.recipe import run_recipe
    ex = STUDIO / "example"
    for name, out in (("diode_B30k", "result_diode"), ("mos_ox", "result_mos")):
        rec = json.loads((ex / f"recipe_{name}.json").read_text())
        for suf in (".h5", ".json"):
            shutil.copy(ex / f"{rec['structure']}{suf}", tmp_path / f"{rec['structure']}{suf}")
        (tmp_path / f"recipe_{name}.json").write_text(json.dumps(rec))
        fresh = run_recipe(tmp_path / f"recipe_{name}.json")["arrays"]
        stored = read_results(ex / out)["arrays"]
        assert set(stored) == set(fresh)
        for k, v in fresh.items():
            np.testing.assert_allclose(np.asarray(stored[k]), v, rtol=1e-12, atol=0, err_msg=k)


@pytest.mark.medium
def test_studio_playground():
    """Playground solves live: the diode metric equals dd.sweep on the same device; the MOS regime label follows the
    gate voltage (p-type: accumulation at -3 V, depletion at +0.3 V, strong inversion at +3 V; V_T = 1.32 V)."""
    import numpy as np

    from drift_diffusion_tcad.constants import get_constants
    from drift_diffusion_tcad.dd import constant_models, plan_diode, sweep
    at = AppTest.from_file(str(STUDIO / "pages" / "playground.py"), default_timeout=120).run()
    assert not at.exception, at.exception
    assert "constants mode: codata2022" in at.caption[0].value
    at.select_slider(key="va").set_value(0.6).run()
    assert not at.exception, at.exception
    k = np.arcsinh(4e-4 / 2 / (2e-8 * 401 / 2))
    dev = plan_diode(401, NA=1e16, ND=1e17, length=4e-4, k=k, junction="node")
    V = np.round(np.arange(0.0, 0.6 + 1e-9, 0.05), 4)
    J = sweep(dev, "anode", V, get_constants("codata2022"), models=constant_models(1e-8), step=0.05)[-1].current["anode"]
    assert float(at.metric[0].value) == pytest.approx(J, rel=5e-4), (at.metric[0].value, J)   # shown to 4 digits
    at.select_slider(key="va").set_value(-1.0).run()
    assert not at.exception and at.metric[0].value.startswith("-")       # reverse bias: small negative leakage
    at.radio(key="device").set_value("MOS capacitor").run()
    assert not at.exception, at.exception
    for vg, regime in ((-3.0, "accumulation"), (0.3, "depletion"), (3.0, "strong inversion")):
        at.select_slider(key="vg").set_value(vg).run()
        assert not at.exception, at.exception
        vals = {m.label: m.value for m in at.metric}
        assert vals["regime at V_G"] == regime, (vg, vals)
    assert vals["threshold V_T (V)"] == "1.32"


def test_studio_never_calls_solver():
    """Guide D9 pitfalls: no result page or loader imports a solver entry point (grep for the solver prefix). The
    Playground page is exempt by design (it is the live-solver page and says so on screen); the example generator
    in studio/example/ only runs the recipe."""
    hits = [f"{p.name}:{i}" for p in STUDIO.rglob("*.py") if p.name != "playground.py"
            for i, ln in enumerate(p.read_text().splitlines(), 1) if "solve" + "_" in ln]
    assert not hits, hits


def test_studio_app_navigation(results, monkeypatch):
    monkeypatch.setenv("DDTCAD_RESULT", results["b1"])
    at = AppTest.from_file(str(STUDIO / "app.py"), default_timeout=60).run()
    assert not at.exception, at.exception
    assert "constants mode:" in at.caption[0].value
    assert at.radio(key="device").value == "p-n diode"            # Playground is the default page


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
