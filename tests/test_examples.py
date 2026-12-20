"""The worked examples in examples/ run top to bottom and each writes its figure (examples/README.md).

Each script runs as a student would run it: a fresh Python process, started outside the repo, with --outdir.
Checks: exit status 0, the PNG exists and is not empty. The numbers they print are not asserted here; every one
comes from the package functions that the rest of the suite tests.
"""
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = sorted((ROOT / "examples").glob("[0-9][0-9]_*.py"))


def test_examples_found():
    assert len(EXAMPLES) == 5, [p.name for p in EXAMPLES]


@pytest.mark.parametrize("script", EXAMPLES, ids=lambda p: p.stem)
def test_example_runs(script, tmp_path):
    env = dict(os.environ, MPLBACKEND="Agg")
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "src"), env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    out = tmp_path / "figs"
    r = subprocess.run([sys.executable, str(script), "--outdir", str(out)], cwd=tmp_path, env=env,
                       capture_output=True, text=True, timeout=120, check=False)
    assert r.returncode == 0, r.stdout + r.stderr
    png = out / f"{script.stem}.png"
    assert png.is_file() and png.stat().st_size > 10_000, r.stdout
    assert f"saved {png}" in r.stdout
