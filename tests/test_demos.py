"""README demo GIFs (scripts/make_demos.py): each demo renders from the package with a few frames."""
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.medium
def test_demos_render(tmp_path):
    spec = importlib.util.spec_from_file_location("make_demos", ROOT / "scripts" / "make_demos.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.main(["--outdir", str(tmp_path), "--frames", "3"]) == 0
    for name in ("demo_diode_bias", "demo_mos_gate", "demo_2d_gate"):
        assert (tmp_path / f"{name}.gif").stat().st_size > 10_000, name
