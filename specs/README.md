# Specs

One file per milestone D0-D9, each: corrections that override, the SPEC test rows (names are the contract), then the build guide. Reviewer keeps these in step with research/1219/tests/SPEC.md and verify-report.md.

| Spec | Milestone |
|---|---|
| [D0_constants_scaling.md](D0_constants_scaling.md) | D0 |
| [D1_kernels.md](D1_kernels.md) | D1 |
| [D2_mesh_poisson1d.md](D2_mesh_poisson1d.md) | D2 |
| [D3_drift_diffusion1d.md](D3_drift_diffusion1d.md) | D3 |
| [D4_devsim_parity.md](D4_devsim_parity.md) | D4 |
| [D5_mos_cv.md](D5_mos_cv.md) | D5 |
| [D6_poisson2d_reader.md](D6_poisson2d_reader.md) | D6 |
| [D7_field_mobility.md](D7_field_mobility.md) | D7 (v1.1) |
| [D8_ac_small_signal.md](D8_ac_small_signal.md) | D8 (v1.1) |
| [D9_studio.md](D9_studio.md) | D9 (v1.1) |

## Conventions and tolerance classes (tests/SPEC.md sec. 0) (match the oxidation and implant repos)

**Layout.** Same as `deal-grove-thermal-oxidation` and `ion-implantation-ted-simulator`:
- `tests/test_<topic>.py`, one module docstring per file that names the milestone spec (`specs/D<n>_*.md`), lists the
  benchmark rows and their tolerance classes.
- `tests/derivations/device.py`: independent SymPy derivations (Bernoulli series, depletion formulas, MOS closed forms,
  manufactured-solution sources). `tests/test_derivations_vs_code.py` checks the package against them at relative 1e-12,
  as the implant repo does.
- `tests/data/`: YAML for printed tables and measured points; `tests/data/devsim/*.json` for DEVSIM fixtures (generated
  by `scripts/make_devsim_fixtures.py`, a copy of `research/1219/tests/devsim/make_fixtures.py`).
- Registry rows cited by id from tcad-plan `constants/constants.csv` (the repo keeps no copy of a constant).
- pyproject: `testpaths = ["tests"]`, `addopts = "-ra"`, markers below, ruff line length 120.

**Tolerance classes.** T1-T8 are the process repos' classes (deal-grove `specs/README.md`), reused unchanged:

| class | use | rule |
|---|---|---|
| T1 transcription | stored parameter vs printed digits | exact |
| T2 quoted digits | own-calc or plan number quoted to n digits | half a unit in the last quoted digit |
| T3 printed worked example | book result, book constants | relative 2.5 % |
| T5 model vs eye-read data | curve vs points read from a plot | as the row states |
| T6 identity | exact identity in floating point | relative 1e-10, or tighter if the row says |
| T7 numerics | convergence order, iterative identity | order within 0.2 of nominal unless the row gives a floor |
| T8 direction | sign, ordering, refusal | exact |

Device-only classes (new, defined once here):

| class | use | rule and why it is passable |
|---|---|---|
| T9a DEVSIM parity, float128 fixture | same model, same mesh, same constants mode | relative 1e-9 on terminal current, 1e-12 V on potential. Three DEVSIM float128 runs (two other runs and this one, built independently) agree to all 10 printed digits; a float64 prototype on DEVSIM's node set reaches 1e-15 relative with the minority-flux current (D4-08) |
| T9b DEVSIM parity, float64 fixture | when no float128 fixture exists | max(1e-6 \|I\|, 10 x DEVSIM's own top-bottom difference); compare only where that difference is below 1e-3 |
| T10 mesh-converged reference | a quantity compared with its converged value | relative 1e-4; successive refinements change it by about 1e-5 (D2-02, D5-16) |
| T11 measured data | model vs a measurement with a printed uncertainty | within 2 combined sigma; marker `measured`; failing rows are reported, not release-blocking, until the maintainer decides |

**Runtime classes and markers.** fast (< 1 s, no marker), medium (< 30 s, `@pytest.mark.medium`), slow (> 30 s,
`@pytest.mark.slow`, nightly), devsim (needs DEVSIM installed, `@pytest.mark.devsim`, skipped if `import devsim`
fails). Parity tests read the stored JSON, so they run without DEVSIM; only `test_devsim_fixtures_regenerate` needs it.

**Every fixture carries its constants mode** (`codata2022` or `devsim_parity`). The same diode differs by about 3 % at
0.5 V between modes (2.29875e-2 vs 2.3645e-2 A/cm2, conflict 12 in harvest.md), so a test refuses a fixture whose mode
differs from the run's (T8).

**Mesh and precision rules the tests assume** (each one is a finding, see the report):
- Doping at the junction node is the control-volume average (half and half), and carrier terms and doping use the
  same quadrature (both lumped at the node). Integrating only the doping exactly made the error 10x larger
  (`mms_poisson1d_graded.out`).
- Peak field is tested as the Gauss-recovered field at the junction, not the largest face field (face field is first
  order, D2-03, D2-06).
- Electron and hole continuity are solved in a form that keeps relative accuracy where densities span more than about
  e^10 (scaled per node, Slotboom or log variables). In plain n variables the relative minority error grows from 4.5
  to 4.7e6 as the mesh is refined at a 40 U_T drop (`mms_sg_continuity1d.out`, variant Q).
- Dirichlet nodes are eliminated before any condition-number test (D0-09: unit Dirichlet rows give ratio 0.127).

---

