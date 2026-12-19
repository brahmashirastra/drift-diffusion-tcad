# DEVSIM parity benchmarks (D4, phases B0-B3)

Reference simulator: DEVSIM 2.13.0 (pip wheel `devsim==2.13.0`; source commit 3542497a7a6045f5a12c26f29f577c3b5bf1708f,
Apache-2.0). DEVSIM is never a runtime dependency of this package; it is only used to (re)generate fixtures and in
tests marked `devsim`.

## Install (fresh Linux)
DEVSIM needs a BLAS/LAPACK at import time. With the system reference LAPACK:

    python3 -m pip install devsim==2.13.0
    export DEVSIM_MATH_LIBS=liblapack.so.3:libblas.so.3      # or /usr/lib/x86_64-linux-gnu/libopenblas.so.0
    python3 -c "import devsim; print(devsim.get_parameter(name='info'))"

Without `DEVSIM_MATH_LIBS`, `import devsim` fails with "Error loading math libraries" and the `devsim` tests skip.
Fixtures in `tests/data/devsim/` were made with `{'version': '2.13.0', 'math_libraries': ('liblapack.so.3',),
'custom_solver': 'UMFPACK 5.1', 'extended_precision': True}` (stored in each fixture's `devsim_info`).

## What is here and how to regenerate
| file | what | regenerate |
|---|---|---|
| `tests/data/devsim/b1_diode_f128.json` | diode_1d.py device, extended precision, node psi/n/p at 0-0.5 V | `python3 scripts/make_devsim_fixtures.py` (about 5 s) |
| `tests/data/devsim/b1_diode_f64.json` | same, DEVSIM's shipped float64 tolerances (informative: 3.9 % low at 0.1 V) | same |
| `tests/data/devsim/b3_cap1d.json` | cap1d.py contact charges (exact: eps V / L) | same |
| `tests/data/golden/*.csv`, `*_meta.json` | research/1219/golden/out (all milestones; MANIFEST.md beside them) | `sh research/1219/golden/run_all.sh` (about 6 min) |
| `scripts/check_devsim_mesh.py` | our DEVSIM node-set builder vs DEVSIM on random line sets | `python3 scripts/check_devsim_mesh.py 400 7` |

`tests/test_dd_devsim_parity.py::test_devsim_fixtures_regenerate` reruns the maker and checks every stored number to
10 digits.

## Settings recorded (set explicitly in every run; guide P6)
- Poisson start: abs 1.0, rel 1e-12, 40 iterations.
- float128 run: `extended_solver`, `extended_model`, `extended_equation` true; DD abs 1e-6, rel 1e-25, 50 iterations.
- float64 run (as shipped in diode_1d.py): DD abs 1e10, rel 1e-10. `absolute_error` mixes units (V and cm^-3), so
  `relative_error` is what stops the run.

## Pitfalls (research/1219/guides/D4.md sec. 6)
- The B1 device is 0.1 um long (1e-5 cm), not 1 um.
- DEVSIM's own printed float64 contact currents carry a rounding floor of a few 1e-8 A/cm^2 (3.9 % at 0.1 V).
  Compare against the float128 fixture with the minority-flux current J = J_n(first edge) + J_p(last edge) + q int R.
- Use DEVSIM's node list (`drift_diffusion_tcad.devsim_mesh`), not a regenerated mesh: a 10 nm instead of 1 nm
  junction spacing moves J(0.5 V) by 7.5e-5, four decades outside the 1e-9 gate.
- DEVSIM's `step(0) = 1`: the junction node holds both dopants (net 0, total 2e18).
- DEVSIM 2.13.0 parses `-x^2` as `(-x)^2` in model strings; write `-(x^2)`.
