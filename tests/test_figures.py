"""V5 figure regeneration (specs D9; SPEC.md D9 row test_figures: F10-F14 regenerate from a clean checkout, caption
conditions diff-checked, T6/T2/T10 per check as scripts/make_figures.py states each).

The caption conditions are the numbers each figure's caption quotes (tcad-plan vol1 ch04 fig:F10-F14, appB), each
recomputed by the package and compared with the stated tolerance inside the script; this test fails on any FAIL
line. F12 (MOS C-V) is skipped by the script until mos.quasi_static (D5) is in the build. Pixels are not compared
(font rasterisers differ across machines); the PNG and PDF must exist.
"""
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _load():
    spec = importlib.util.spec_from_file_location("make_figures", ROOT / "scripts" / "make_figures.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_figures_fast_subset(tmp_path):
    """F10 (Bernoulli vs mpmath) and F14 (mobility) caption numbers."""
    lines, ok = _load().make(tmp_path, only={"F10", "F14"}, usetex=False)
    assert ok, "\n".join(ln for ln in lines if "FAIL" in ln)
    assert (tmp_path / "F10_bernoulli.png").is_file() and (tmp_path / "pdf" / "F14_mobility.pdf").is_file()


@pytest.mark.slow
def test_figures(tmp_path):
    lines, ok = _load().make(tmp_path, usetex=False)
    assert ok, "\n".join(ln for ln in lines if "FAIL" in ln)
    text = "\n".join(lines)
    for stem in ("F10_bernoulli", "F11_pn_equilibrium", "F13_ideality", "F14_mobility"):
        assert (tmp_path / f"{stem}.png").is_file(), stem
        assert stem in text
    assert "F12_mos_cv" in text
