"""README demo GIFs (scripts/make_demos.py): each demo renders from the package with a few frames."""
import importlib.util
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.medium
def test_demos_render(tmp_path):
    spec = importlib.util.spec_from_file_location("make_demos", ROOT / "scripts" / "make_demos.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.main(["--outdir", str(tmp_path), "--frames", "3"]) == 0
    for name in ("demo_diode_bias", "demo_mos_gate", "demo_2d_gate"):
        path = tmp_path / f"{name}.gif"
        assert 10_000 < path.stat().st_size < 2_500_000, name
        with Image.open(path) as im:                 # suite rule: 1000 px wide frames, 80 ms per frame
            assert im.size[0] == 1000, name
            assert im.info["duration"] == 80, name
