"""Compare drift_diffusion_tcad.devsim_mesh with DEVSIM's own 1D mesher on random line sets (needs DEVSIM).

Run: DEVSIM_MATH_LIBS=liblapack.so.3:libblas.so.3 python3 scripts/check_devsim_mesh.py [n_cases] [seed]
Prints the number of cases and of mismatches (any node differing in any bit, or a different node count).
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import devsim as ds  # noqa: E402

from drift_diffusion_tcad.devsim_mesh import DIODE_LINES, mesh_points  # noqa: E402

_count = [0]


def devsim_points(lines):
    _count[0] += 1
    name = f"m{_count[0]}"
    ds.create_1d_mesh(mesh=name)
    for i, ln in enumerate(lines):
        kw = {"ns": ln[2]} if len(ln) > 2 else {}
        ds.add_1d_mesh_line(mesh=name, pos=ln[0], ps=ln[1], tag=f"t{i}", **kw)
    first, last = min(range(len(lines)), key=lambda i: lines[i][0]), max(range(len(lines)), key=lambda i: lines[i][0])
    ds.add_1d_contact(mesh=name, name="a", tag=f"t{first}", material="metal")
    ds.add_1d_contact(mesh=name, name="b", tag=f"t{last}", material="metal")
    ds.add_1d_region(mesh=name, material="Si", region="r", tag1=f"t{first}", tag2=f"t{last}")
    ds.finalize_mesh(mesh=name)
    ds.create_device(mesh=name, device=name)
    return np.array(ds.get_node_model_values(device=name, region="r", name="x"))


def main(n_cases=300, seed=1):
    rng = np.random.default_rng(seed)
    cases = [list(DIODE_LINES), [(0.0, 0.1), (1.0, 0.1)]]
    while len(cases) < n_cases:
        nl = int(rng.integers(2, 6))
        scale = 10.0 ** rng.uniform(-6, 1)
        off = float(rng.choice([0.0, rng.uniform(-1, 1) * scale * 3]))
        pos = np.sort(rng.uniform(0, 1, nl))
        pos = (pos - pos[0]) / (pos[-1] - pos[0]) * scale + off
        if np.min(np.diff(pos)) < scale * 0.05:
            continue
        gaps = np.diff(pos)
        lines = []
        for i in range(nl):
            g = min(gaps[max(i - 1, 0)], gaps[min(i, nl - 2)])
            ps = float(g * 10.0 ** rng.uniform(-3, -0.7))
            ln = (float(pos[i]), ps)
            if rng.uniform() < 0.3:
                ln = ln + (float(g * 10.0 ** rng.uniform(-3, -0.7)),)
            lines.append(ln)
        order = rng.permutation(nl)  # DEVSIM sorts lines; so must we
        cases.append([lines[j] for j in order])
    bad = 0
    for lines in cases:
        a, b = devsim_points(lines), mesh_points(lines)
        if a.shape != b.shape or np.any(a != b):
            bad += 1
            print("MISMATCH", lines, a.size, b.size)
    print(f"cases {len(cases)} mismatches {bad} (DEVSIM {ds.get_parameter(name='info')['version']})")
    return bad


if __name__ == "__main__":
    args = [int(a) for a in sys.argv[1:]]
    sys.exit(1 if main(*args) else 0)
