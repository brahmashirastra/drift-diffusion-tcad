"""The views of the live page (src/drift_diffusion_tcad/views.py): their numbers are those of the package, of the
notebook figures (`interactive`), of the measured-data tests and of the README."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from drift_diffusion_tcad import interactive as ix
from drift_diffusion_tcad import views

pytest.importorskip("matplotlib")
ROOT = Path(__file__).resolve().parents[1]


def number(text):
    return float(text.split()[0].replace("−", "-").replace("+", ""))


def test_stored_measured_comparison_is_what_the_tests_compute():
    """scripts/make_measured_reference.py rebuilds data/measured_comparison.json from the measured-data tests."""
    spec = importlib.util.spec_from_file_location("make_measured_reference", ROOT / "scripts" / "make_measured_reference.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)

    def flat(v, path=""):
        if isinstance(v, dict):
            return [x for k in v for x in flat(v[k], f"{path}.{k}")]
        if isinstance(v, list):
            return [x for i, w in enumerate(v) for x in flat(w, f"{path}[{i}]")]
        return [(path, v)]
    stored, fresh = flat(json.loads(script.OUT.read_text(encoding="utf-8"))), flat(script.build())
    assert [p for p, _ in stored] == [p for p, _ in fresh]
    for (path, a), (_, b) in zip(stored, fresh):
        assert a == b if isinstance(a, str) else a == pytest.approx(b, rel=1e-4), path


def test_validation_rows_match_the_readme():
    rows = {r["key"]: r["cells"] for r in views.validation()["datasets"][0]["body"]}
    assert abs(number(rows["cv"][3])) <= 0.5                       # README: every point within 0.5 % of C_ox
    assert [rows[k][4] for k in ("cells-300K", "cells-T", "heavy")] == ["5/5", "21/21", "22/25"]


def test_mos_capacitor_agrees_with_the_notebook_figure():
    fig = ix.mos_capacitor(t_ox_nm=10.0, n_sub_cm3=1e17, sub_type="p", vg_v=1.0)
    v = views.mos_capacitor("p", 1e17, 10.0, 0.0, 1.0)
    k = int(np.argmin(np.abs(fig.data["V"] - 1.0)))
    assert v["plots"][0]["mark"]["y"] == pytest.approx(fig.data["C_hf"][k] / fig.data["C_ox"], rel=1e-9)
    rows = {r[0]: r[1] for t in v["tables"][:2] for r in t["rows"]}
    assert rows["Surface"] == fig.data["regime"] and number(rows["Threshold voltage"]) == pytest.approx(fig.data["closed_forms"]["V_T"], abs=0.0051)
    assert "Comparison hidden" in v["plots"][0]["note"]


def test_flat_band_voltage_shifts_the_curve_rigidly():
    a, b = views.mos_capacitor("p", 1e17, 10.0, 0.0, 0.5), views.mos_capacitor("p", 1e17, 10.0, 0.4, 0.9)
    assert a["plots"][0]["mark"]["y"] == pytest.approx(b["plots"][0]["mark"]["y"], rel=1e-9)


@pytest.mark.parametrize("bias", [0.4, 0.62, -1.0])
def test_diode_agrees_with_the_notebook_figure(bias):
    fig = ix.pn_diode(bias_v=bias)
    j = abs(fig.data["J"][int(np.argmin(np.abs(fig.data["V"] - bias)))])
    assert views.diode(bias_v=bias)["plots"][0]["mark"]["y"] == pytest.approx(j, rel=1e-6)


def test_junction_capacitance_and_velocity_agree_with_the_notebook_figures():
    fig = ix.junction_capacitance()
    assert number(views.junction_capacitance()["result"]["value"]) == pytest.approx(fig.data["N_fit"] / 1e15, abs=0.0051)
    fig, v = ix.drift_velocity(carrier="p", temperature_k=370.0, canali_set="tableI"), views.drift_velocity("p", 370, 1e14, "tableI")
    assert v["plots"][1]["series"][0]["y"][0] == pytest.approx(fig.data["mu"][0], rel=1e-5)


def test_refusals_are_returned_with_the_package_reason():
    assert "refusal" in views.drift_velocity(temperature_k=350, canali_set="tableI")
    assert "range" in views.mos_capacitor(t_ox_nm=0.1)["refusal"]
    with pytest.raises(TypeError):
        views.diode(nonsense=1)
