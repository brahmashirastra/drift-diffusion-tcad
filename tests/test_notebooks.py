"""The notebooks in examples/notebooks/ (DD-23): valid nbformat 4 JSON with no outputs, a Colab-guarded install
cell first, and every interactive.<name> they call exists."""
import json
import re
import sys
from pathlib import Path

import pytest

from drift_diffusion_tcad import interactive as ix

NOTEBOOKS = sorted((Path(__file__).resolve().parent.parent / "examples" / "notebooks").glob("*.ipynb"))
INSTALL = ('"drift-diffusion-tcad[interactive] @ '
           'git+https://github.com/brahmashirastra/drift-diffusion-tcad.git"')


def test_notebooks_exist():
    assert [p.name for p in NOTEBOOKS] == ["explore_device.ipynb"]


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_format_and_calls(path):
    nb = json.loads(path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4 and nb["metadata"]["kernelspec"]["name"] == "python3"
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert all(c["outputs"] == [] and c["execution_count"] is None for c in code)
    first = "".join(code[0]["source"])
    assert "google.colab" in first and INSTALL in first
    calls = set(re.findall(r"\bix\.([A-Za-z_]\w*)", "".join("".join(c["source"]) for c in code)))
    assert calls and calls <= set(ix.FUNCTIONS) | {"MOBILITY_MODELS", "SUB_TYPES", "CARRIERS", "DONORS", "CANALI_SETS"}
    for name in calls:
        assert hasattr(ix, name), name


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_cells_run_with_their_slider_defaults(path, monkeypatch):
    """Run every code cell after the install cell with a stand-in for ipywidgets whose interact() calls the
    function once with each widget's starting value: the keyword names and defaults must be accepted."""
    pytest.importorskip("matplotlib")
    import types

    class Widget:
        def __init__(self, value=None, options=None, **_):
            self.value = value if value is not None else list(options)[0]

    figures = []
    fake = types.ModuleType("ipywidgets")
    for name in ("Dropdown", "FloatLogSlider", "FloatSlider", "IntSlider"):
        setattr(fake, name, Widget)
    fake.interact = lambda fn, **kw: figures.append(fn(**{k: w.value for k, w in kw.items()}))
    monkeypatch.setitem(sys.modules, "ipywidgets", fake)
    nb = json.loads(path.read_text(encoding="utf-8"))
    code = [c for c in nb["cells"] if c["cell_type"] == "code"][1:]
    scope = {}
    for cell in code:
        src = "\n".join(line for line in "".join(cell["source"]).splitlines() if not line.startswith("%"))
        exec(compile(src, path.name, "exec"), scope)
    assert figures and all(not hasattr(f, "refusal") for f in figures), [getattr(f, "refusal", "") for f in figures]
