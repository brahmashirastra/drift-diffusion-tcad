"""Test path setup: the package from src/ when not installed, and tests/ for the tolerance helper."""
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT / "src", ROOT / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


# DEVSIM's wheel needs BLAS/LAPACK named explicitly; without it `import devsim` fails and every devsim-marked
# test would be skipped silently (reviewer tip). Only a default: an explicit setting wins.
os.environ.setdefault("DEVSIM_MATH_LIBS", "liblapack.so.3:libblas.so.3")


def pytest_collection_modifyitems(config, items):
    try:
        import devsim  # noqa: F401
        have = True
    except Exception:
        have = False
    if not have:
        skip = pytest.mark.skip(reason="DEVSIM not installed")
        for it in items:
            if "devsim" in it.keywords:
                it.add_marker(skip)
