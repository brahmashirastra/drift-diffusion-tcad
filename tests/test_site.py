"""The live page (site/, scripts/make_site.py, scripts/site_config.py): every tab names a real view and draws at its
starting values and at the ends of every control; controls are well formed; the page needs no matplotlib; its files
load nothing but Pyodide from elsewhere. This file and the page files are byte-identical in the three repositories."""
from __future__ import annotations

import importlib
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
make_site = importlib.import_module("make_site")
site_config = importlib.import_module("site_config")
TABS, PAGE = site_config.TABS, site_config.PAGE
views = importlib.import_module(PAGE["package"] + ".views")
vk = importlib.import_module(PAGE["package"] + ".viewkit")
IDS = [t["id"] for t in TABS]


def cases(tab):
    """(label, kwargs): the starting values, then each control moved alone to every option or both ends."""
    base = make_site.starting_values(tab)
    yield "start", base
    for c in tab["controls"]:
        if c["kind"] == "select":
            values = [o[0] for o in c["options"]]
            if "only" in c:
                values = [v for v in values if v in c["only"]["map"][base[c["only"]["control"]]]]
        else:
            values = [True, False] if c["kind"] == "check" else [c["min"], c["max"]]
        for v in values:
            if v != base[c["name"]]:
                yield f"{c['name']}={v}", {**base, **c.get("sets", {}).get(v, {}), c["name"]: v}


def check_view(view, label):
    assert json.loads(json.dumps(view, allow_nan=False)) == view, label
    if "refusal" in view:
        assert set(view) == {"refusal"} and len(view["refusal"]) > 20, label
        return
    assert view["title"] and view["plots"], label
    for p in view["plots"]:
        assert p["series"], (label, p["title"])
        for a in (p["x"], p["y"]):
            assert a["min"] < a["max"] and a["label"], (label, p["title"])
        for s in p["series"]:
            assert s["kind"] in vk.KINDS and s["role"] in vk.ROLES, (label, s["label"])
        lines = [s for s in p["series"] if s["kind"] == "line" and s["role"] == "model"]
        for s in lines:                                   # the model curve is on the axes, not somewhere beside them
            assert any(x is not None and y is not None and p["x"]["min"] <= x <= p["x"]["max"] and p["y"]["min"] <= y <= p["y"]["max"]
                       for x, y in zip(s["x"], s["y"])), (label, p["title"])
    text = json.dumps({k: v for k, v in view.items() if k != "plots"}, ensure_ascii=False)
    assert not re.search(r"\bnan\b", text, re.I), label


@pytest.mark.parametrize("tab", TABS, ids=IDS)
def test_tab_at_its_start_and_at_every_control_end(tab):
    fn = getattr(views, tab["view"])
    for label, kwargs in cases(tab):
        view = fn(**kwargs)
        check_view(view, label)
        assert label != "start" or "refusal" not in view, view


@pytest.mark.parametrize("tab", [t for t in TABS if t["layout"] == "record"], ids=lambda t: t["id"])
def test_every_data_set_row_opens(tab):
    fn, start = getattr(views, tab["view"]), make_site.starting_values(tab)
    keys = [r["key"] for t in fn(**start)["datasets"] for r in t["body"] if r["key"] is not None]
    assert start[tab["select"]] in keys and len(keys) == len(set(keys)) and set(keys) == set(views.DATASETS)
    for k in keys:
        view = fn(**{**start, tab["select"]: k})
        check_view(view, k)
        assert view["selected"] == k and view["points"]["body"] and view["sources"] and view["caveats"]


@pytest.mark.parametrize("tab", TABS, ids=IDS)
def test_controls_are_well_formed(tab):
    names = [c["name"] for c in tab["controls"]]
    start = make_site.starting_values(tab)
    assert len(names) == len(set(names))
    for c in tab["controls"]:
        if c["kind"] == "select":
            assert c["value"] in [o[0] for o in c["options"]] and all(len(o) == 2 for o in c["options"])
        elif c["kind"] == "number":
            assert c["min"] < c["max"] and c["min"] <= c["value"] <= c["max"] and c["step"] > 0
            assert c.get("scale") != "log" or c["min"] > 0
        else:
            assert c["kind"] == "check" and isinstance(c["value"], bool)
        if "when" in c:
            assert c["when"]["control"] in names
        if "only" in c:
            assert c["value"] in c["only"]["map"][start[c["only"]["control"]]]
        for change in c.get("sets", {}).values():
            assert set(change) <= set(names)


def test_every_view_has_a_tab_and_ids_are_unique():
    assert {t["view"] for t in TABS} == set(views.VIEWS) and len(IDS) == len(set(IDS))


def test_configuration_and_defaults_are_json():
    cfg = json.loads(json.dumps(make_site.config("wheels/x-0.0.1-py3-none-any.whl"), ensure_ascii=False, allow_nan=False))
    assert cfg["version"] in cfg["cite"]["bibtex"] and cfg["module"] == PAGE["package"] + ".views"
    assert all(a["href"].startswith("https://") for a in cfg["links"])
    assert set(json.loads(json.dumps(make_site.defaults(), allow_nan=False))) == set(IDS)


def test_views_need_only_the_packages_the_page_loads():
    """The page installs PAGE["packages"] and nothing else: block matplotlib and the other optional packages."""
    code = f"""
import sys
for name in ("matplotlib", "h5py", "streamlit", "ipywidgets", "pint", "sympy"):
    sys.modules[name] = None
sys.path[:0] = [{str(ROOT / 'src')!r}, {str(ROOT / 'scripts')!r}]
import make_site
print(len(make_site.defaults()))
"""
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip() == str(len(TABS))


def test_page_files_load_only_pyodide_from_elsewhere():
    for name in ("index.html", "app.js", "style.css", "worker.js"):
        text = (ROOT / "site" / name).read_text(encoding="utf-8")
        hosts = {h for h in re.findall(r"https?://([\w.-]+)", text)}
        assert hosts <= {"cdn.jsdelivr.net"}, (name, hosts)
    assert "pyodide/v0.29.5/" in (ROOT / "site" / "worker.js").read_text(encoding="utf-8")


def test_page_uses_the_palette_of_the_readme_figures():
    ps = importlib.import_module(PAGE["package"] + ".paperstyle")
    text = (ROOT / "site" / "app.js").read_text(encoding="utf-8")
    named = dict(re.findall(r'\b([A-Z]+) = "(#[0-9a-f]{6})"', text))
    assert [named[k] for k in ("BLUE", "MAGENTA", "GREEN", "VIOLET", "SKY", "GREY")] == [c.lower() for c in ps.PALETTE]
    ramp = re.search(r"const RAMP = \[(.*?)\]", text).group(1).split(", ")
    assert [named.get(c, c.strip('"')) for c in ramp] == [c.lower() for c in ps.RAMP]
    assert vk.ramp(0) == ps.RAMP[0].lower() and vk.ramp(0.5) == ps.RAMP[2].lower() and vk.ramp(1) == ps.RAMP[4].lower()
    assert named["BLUE"] in (ROOT / "site" / "style.css").read_text(encoding="utf-8")


def test_public_files_name_no_private_repository():
    files = [*(ROOT / "site").glob("*.*"), *(ROOT / "scripts").glob("*site*.py"), ROOT / "README.md", ROOT / "CITATION.cff"]
    for f in files:
        if f.suffix in {".html", ".js", ".css", ".py", ".md", ".cff"}:
            assert "tcad-plan" not in f.read_text(encoding="utf-8"), f.name
