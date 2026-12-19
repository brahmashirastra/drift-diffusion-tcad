"""Test path setup: the package from src/ when not installed, and tests/ for the tolerance helper."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT / "src", ROOT / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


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
