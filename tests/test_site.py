"""The live slider page (site/, scripts/make_site.py): every panel calls a real plot function with values the
function accepts, every control starts inside its own range, and the public pages never name private sources."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

matplotlib = pytest.importorskip("matplotlib")
from matplotlib.figure import Figure  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("make_site", ROOT / "scripts" / "make_site.py")
make_site = importlib.util.module_from_spec(spec)
spec.loader.exec_module(make_site)
module = importlib.import_module(make_site.PAGE["module"])
PANELS = [p for g in make_site.GROUPS for p in g["panels"]]


def test_panel_ids_are_unique():
    ids = [p["id"] for p in PANELS]
    assert len(ids) == len(set(ids))


@pytest.mark.parametrize("panel", PANELS, ids=[p["id"] for p in PANELS])
def test_controls_start_inside_their_range(panel):
    for c in panel["controls"]:
        if c["kind"] == "select":
            assert c["value"] in c["options"], c["name"]
        else:
            assert c["min"] <= c["value"] <= c["max"], c["name"]


@pytest.mark.parametrize("panel", PANELS, ids=[p["id"] for p in PANELS])
def test_panel_draws_with_its_starting_values(panel):
    kwargs = {c["name"]: c["value"] for c in panel["controls"]}
    fig = getattr(module, panel["fn"])(**kwargs)
    assert isinstance(fig, Figure)


def test_site_files_and_front_page_name_no_private_repo():
    files = [*(ROOT / "site").glob("*.*"), ROOT / "scripts" / "make_site.py", ROOT / "README.md", ROOT / "CITATION.cff"]
    for f in files:
        if f.suffix in {".html", ".js", ".css", ".py", ".md", ".cff"}:
            assert "tcad-plan" not in f.read_text(encoding="utf-8"), f.name
