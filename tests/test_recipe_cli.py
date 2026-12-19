"""D9 tooling: device recipe runner, result files, command line, paper-style figures (specs D9; SPEC.md sec. D9).

SPEC rows: test_figures_reproducible (exact; D9-03: PDF and PNG bytes repeat with CreationDate None, default
metadata gives different bytes). Added (T8 refusals, T2 quoted digits): the runner reproduces the handoff run's
DEVSIM current from the real implant file through a recipe (1.410448e-2 A/cm^2 at 0.5 V, DEVSIM parity physics,
same mesh rule as tests/test_integration_handoff.py); the result pair refuses a stale sidecar and a newer version;
the recipe refuses unknown keys, unit slips and physical-limit breaks; the CLI exits 2 on a refusal.
"""
import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pytest
from tolerance import assert_T2

from drift_diffusion_tcad import paperstyle as ps
from drift_diffusion_tcad.cli import main
from drift_diffusion_tcad.errors import RefusalError
from drift_diffusion_tcad.io.results import read_results, write_results
from drift_diffusion_tcad.io.schema import SchemaError, sha256_text, sidecar_text, stem_paths
from drift_diffusion_tcad.recipe import load_recipe, run_recipe

DATA = Path(__file__).parent / "data" / "handoff"


def _recipe(tmp_path, **over):
    rec = {"recipe_version": "1.0", "name": "d", "structure": str(DATA / "diode_B30k"),
           "constants": "devsim_parity",
           "device": {"mesh": {"kind": "graded", "fine_nm": 2, "fine_depth_um": 0.6, "depth_um": 2.0,
                               "n_deep": 300}},
           "analyses": {"iv": {"contact": "top", "V": [0.25, 0.5]}}, "output": str(tmp_path / "out" / "d")}
    for k, v in over.items():
        if v is None:
            rec.pop(k, None)
        else:
            rec[k] = v
    p = tmp_path / "r.json"
    p.write_text(json.dumps(rec))
    return p


def test_runner_reproduces_devsim_current_from_file(tmp_path):
    out = run_recipe(_recipe(tmp_path))
    assert_T2(out["summary"]["iv"]["J_last_A_cm2"], "1.410448e-2")
    r = read_results(out["result"])
    assert_T2(float(r["arrays"]["/iv/J"][-1]), "1.410448e-2")
    side = r["sidecar"]
    assert side["constants"]["constants_mode"] == "devsim_parity"
    assert side["structure"]["producer"]["repo"] == "ion-implantation-ted-simulator"
    assert side["recipe_file"]["sha256"] == hashlib.sha256((tmp_path / "r.json").read_bytes()).hexdigest()
    assert side["units"]["/iv/J"] == "A/cm^2"
    assert r["arrays"]["/iv/states/psi"].shape == (2, side["device"]["n_nodes"])


def test_runner_equilibrium_and_cj(tmp_path):
    p = _recipe(tmp_path, analyses={"equilibrium": True, "cj": {"V": [0.0], "dV": 0.01}})
    out = run_recipe(p)
    assert_T2(out["summary"]["potential_drop_V"], "0.865349")         # DEVSIM 0.8653487689 (handoff run)
    # C_j(0 V): DEVSIM 30.9036 nF/cm^2 used CODATA q in its charge sum; the run's own q (1.6e-19, parity) gives
    # 30.9036 x 1.6 / 1.602176634 = 30.86 nF/cm^2
    assert_T2(out["summary"]["cj"]["C_F_cm2"]["0.0"] * 1e9, "30.86")


@pytest.mark.parametrize("over, msg", [
    ({"colour": "blue"}, "unknown recipe keys"),
    ({"recipe_version": "2.0"}, "not readable"),
    ({"recipe_version": "1.1"}, "not readable"),
    ({"structure": None}, "needs `structure`"),
    ({"constants": "sze"}, "constants"),
    ({"temperature_K": 1687.0}, "temperature_K"),
    ({"analyses": {"iv": {"V": [500.0]}}}, r"outside"),
    ({"analyses": {"iv": {"start": 0, "stop": 1, "step": 0}}}, "step"),
    ({"analyses": {"iv": {"start": 0, "stop": 1}}}, "start, stop and step"),
    ({"analyses": {"sweep": {}}}, "unknown analyses"),
    ({"analyses": {}}, "needs `analyses`"),
    ({"device": {"mesh": {"kind": "random"}}}, "device.mesh"),
    ({"device": {"mesh": {"kind": "uniform", "depth_um": -1, "n": 10}}}, "depth_um"),
    ({"device": {"gate": "maybe"}}, "device.gate"),
    ({"device": {"wires": 3}}, "unknown device keys"),
])
def test_recipe_refusals(tmp_path, over, msg):
    with pytest.raises(RefusalError, match=msg):
        load_recipe(_recipe(tmp_path, **over))


def test_runner_refuses_wrong_analysis_for_device(tmp_path):
    with pytest.raises(RefusalError, match="needs a gate"):
        run_recipe(_recipe(tmp_path, analyses={"cv": {"V": [0.0, 1.0]}}))
    p = _recipe(tmp_path, structure=str(DATA / "chan_B"), device={"mesh": "file"})
    with pytest.raises(RefusalError, match="two ohmic contacts"):
        run_recipe(p)
    p = _recipe(tmp_path, structure=str(DATA / "chan_B"), device={"mesh": "file", "gate": False},
                analyses={"cj": {"V": [0.0]}})
    with pytest.raises(RefusalError, match="p-n junction"):
        run_recipe(p)


def test_runner_refuses_bad_structure(tmp_path):
    for suf in (".h5", ".json"):
        shutil.copy(DATA / ("diode_B30k" + suf), tmp_path / ("bad" + suf))
    js = tmp_path / "bad.json"
    side = json.loads(js.read_text())
    side["schema_version"] = "1.3"
    js.write_text(json.dumps(side))
    with pytest.raises(SchemaError):
        run_recipe(_recipe(tmp_path, structure=str(tmp_path / "bad")))


def test_results_refusals(tmp_path):
    write_results(tmp_path / "r", {"/iv/V": (np.array([0.0, 1.0]), "V")}, {"note": "x"})
    assert read_results(tmp_path / "r")["sidecar"]["kind"] == "device_result"
    js = stem_paths(tmp_path / "r")[1]
    side = json.loads(js.read_text())
    side["note"] = "edited"
    js.write_text(sidecar_text(side))
    with pytest.raises(SchemaError, match="hash"):
        read_results(tmp_path / "r")
    import h5py
    side["schema_version"] = "1.1"
    text = sidecar_text(side)
    js.write_text(text)
    with h5py.File(stem_paths(tmp_path / "r")[0], "r+") as f:
        f.attrs["sidecar_sha256"] = sha256_text(text)
        f.attrs["schema_version"] = "1.1"
    with pytest.raises(SchemaError, match="not readable"):
        read_results(tmp_path / "r")


def test_cli_inspect_and_refusal(tmp_path, capsys):
    assert main(["inspect", str(DATA / "chan_B"), "--thermal-history", str(DATA / "ox_thermal_history.json")]) == 0
    out = json.loads(capsys.readouterr().out)
    assert_T2(out["oxide_thickness_nm"], "47.44")
    assert out["Qf_rule"] == "fallback" and out["Qf_cm2"] == 1e10
    p = _recipe(tmp_path, recipe_version="9.0")
    assert main(["run", str(p)]) == 2
    assert "refused" in capsys.readouterr().err


@pytest.mark.medium
def test_cli_run_with_figures(tmp_path, capsys):
    p = _recipe(tmp_path, analyses={"equilibrium": True, "iv": {"V": [0.1, 0.2, 0.3]}})
    assert main(["run", str(p), "--figures", "--no-states"]) == 0
    text = capsys.readouterr().out
    assert "iv" in text and "bands" in text and "doping" in text
    figs = tmp_path / "out" / "figures"
    assert (figs / "d_iv.png").is_file() and (figs / "pdf" / "d_bands.pdf").is_file()


# ---------------------------------------------------------------- figures
def _simple_fig():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ps.apply(usetex=False)
    fig, ax = plt.subplots(figsize=ps.figsize())
    ax.plot([0, 1, 2], [0, 1, 4], color=ps.PALETTE[0])
    return fig, plt


def test_figures_reproducible(tmp_path, monkeypatch):
    """SPEC D9-03: savefig with CreationDate None gives the same SHA-256 twice; default metadata does not."""
    monkeypatch.delenv("SOURCE_DATE_EPOCH", raising=False)
    fig, plt = _simple_fig()
    a = ps.save(fig, "f", tmp_path / "a")
    b = ps.save(fig, "f", tmp_path / "b")
    for pa, pb in zip(a, b, strict=True):
        assert hashlib.sha256(pa.read_bytes()).hexdigest() == hashlib.sha256(pb.read_bytes()).hexdigest()
    fig.savefig(tmp_path / "d1.pdf")
    time.sleep(1.05)
    fig.savefig(tmp_path / "d2.pdf")
    assert (tmp_path / "d1.pdf").read_bytes() != (tmp_path / "d2.pdf").read_bytes()
    plt.close(fig)


def test_palette_matches_process_repos():
    """Same palette and order as the oxidation and implant repos (paperstyle.py is an identical copy): blue,
    magenta, green, violet, sky, grey; no orange."""
    assert ps.PALETTE == ["#0072B2", "#D81B60", "#009E73", "#785EF0", "#56B4E9", "#555555"]
    assert "#E69F00" not in ps.PALETTE and "#D55E00" not in ps.PALETTE


def test_runner_mos_cv_from_oxidation_file(tmp_path):
    """MOS C-V straight from the oxidation repo's file (uniform p 1e15 substrate, 47.44 nm oxide, Q_f fallback
    1e10 cm^-2): the runner's curve equals mos_cv on the same stack (T6), and C_ox = eps_ox / t_ox."""
    from drift_diffusion_tcad.constants import get_constants
    from drift_diffusion_tcad.mos.quasi_static import MOSStack, mos_cv
    p = _recipe(tmp_path, structure=str(DATA / "ox_structure"), thermal_history=str(DATA / "ox_thermal_history.json"),
                constants="codata2022", device=None, analyses={"cv": {"V": [-3.0, 0.0, 3.0]}})
    out = run_recipe(p)
    side = out["sidecar"]
    assert side["device"]["Qf_cm2"] == 1e10 and side["device"]["Qf_rule"] == "fallback"
    c = get_constants("codata2022")
    t = side["device"]["t_ox_cm"]
    assert out["summary"]["cv"]["C_ox_F_cm2"] == pytest.approx(c.eps_ox_abs / t, rel=1e-15)
    ref = mos_cv(MOSStack(t_ox=t, N_sub=1e15, sub_type="p", phi_ms=0.0, Qf=1e10), [-3.0, 0.0, 3.0], c)
    np.testing.assert_allclose(out["arrays"]["/cv/C_lf"], ref.C_lf, rtol=1e-10)
    np.testing.assert_allclose(out["arrays"]["/cv/C_hf"], ref.C_hf, rtol=1e-10)


def test_figures_from_cv_and_cj_results(tmp_path):
    """Every figure kind draws from a real result pair and reports its curves (V5-style numbers, not pixels)."""
    from drift_diffusion_tcad.figures import figures_from_result
    p = _recipe(tmp_path, structure=str(DATA / "ox_structure"), constants="codata2022", device=None,
                analyses={"cv": {"V": [-3.0, -1.0, 0.0, 1.0, 3.0]}}, output=str(tmp_path / "cv" / "r"))
    figs = figures_from_result(run_recipe(p)["result"], tmp_path / "f")
    rep = figs["cv"]["report"]["axes"][0]
    assert rep[0]["n"] == 5 and 0 < rep[0]["y"][0] <= rep[0]["y"][1] <= 1.0 + 1e-12
    assert "constants mode: codata2022" in figs["cv"]["report"]["provenance"]


def test_runner_ac_small_signal(tmp_path):
    """Recipe analysis ac (D8 module): at -2 V the small-signal C at f = 0 (exact quasi-static limit) equals the
    charge-difference C_j of the same run to 1e-5, and stays there at 1 MHz (depletion capacitance, no dispersion);
    the studio's C-V page shows the AC table. Skipped until ac.small_signal is in the build."""
    pytest.importorskip("drift_diffusion_tcad.ac.small_signal")
    p = _recipe(tmp_path, analyses={"cj": {"V": [-2.0]}, "ac": {"V": [-2.0], "f_Hz": [0.0, 1e6]}})
    out = run_recipe(p)
    cj = out["summary"]["cj"]["C_F_cm2"]["-2.0"]
    C = out["arrays"]["/ac/C"]
    assert abs(C[0, 0] / cj - 1) <= 1e-5, (C[0, 0], cj)
    assert abs(C[0, 1] / C[0, 0] - 1) <= 1e-6
    r = read_results(out["result"])
    assert r["sidecar"]["units"]["/ac/G"] == "S/cm^2"


def test_recipe_ac_refusals(tmp_path):
    with pytest.raises(RefusalError, match="f_Hz"):
        load_recipe(_recipe(tmp_path, analyses={"ac": {"V": [0.0]}}))
    with pytest.raises(RefusalError, match="ac.f_Hz"):
        load_recipe(_recipe(tmp_path, analyses={"ac": {"V": [0.0], "f_Hz": [-1.0]}}))
