"""docs/guide_mesh_poisson.md: every python block runs, in order, in one namespace (the doc cannot drift from the code)."""
import re
from pathlib import Path

DOC = Path(__file__).resolve().parent.parent / "docs" / "guide_mesh_poisson.md"


def test_d2_doc_examples_run():
    blocks = re.findall(r"```python\n(.*?)```", DOC.read_text(), re.S)
    assert len(blocks) >= 4
    ns: dict = {}
    for b in blocks:
        exec(compile(b, str(DOC), "exec"), ns)  # noqa: S102
