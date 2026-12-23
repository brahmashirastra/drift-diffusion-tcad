# NOTES d9-handoff (structure reader, D9 tools)

## Ready to merge (branch build/d9-handoff)
- `io/schema.py`, `io/structure_reader.py`, `io/oxide_charge.py`, `io/__init__.py` (read_structure, Structure,
  SchemaError, write_structure). INTERFACE names kept. `read_structure` not yet exported at top level (lead wires
  `__init__.py`): suggest `from .io import read_structure`.
- Fixtures `tests/data/handoff/`: 4 real files from the frozen v0.0.1 writers (oxidation example recipe, implant diode
  B 30 keV, MOS channel B 20 keV with 47.44 nm oxide, 2D masked implant schema 1.1) + oxidation thermal history,
  made by `scripts/make_handoff_fixtures.py` (needs the process repos on PYTHONPATH; the package never imports them);
  `seg_profile.npz` (implant moving-interface result, 33.8 % boron into oxide) and `devsim_diode_results.json` copied
  from research/1219/handoff.
- Tests: `tests/test_structure_reader.py` (SPEC test_reader_schema, test_reader_dose_round_trip,
  test_reader_oxide_loss_recorded; guide D6 test_reader_axes_2d, test_dose_check_2d; A1-A5 + h2_anneal; Q_f rules),
  `tests/test_integration_handoff.py` (SPEC test_integration_vbi_from_file: 0.77384 V; diode built from the real
  implant file matches the handoff run's DEVSIM numbers: V 0.865349, C_j 30.90 / 16.31 nF/cm^2, J(0.5 V)
  1.410448e-2 A/cm^2, all at quoted digits; current agrees to ~2e-8 on a near-DEVSIM mesh).

- D9 tooling (10:10 UTC): `recipe.py` (device recipe YAML/JSON -> run -> result pair), `io/results.py`
  (result `.h5` + `.json`, hash/version/units checks; the studio loader will read these), `cli.py` + `__main__.py`
  (`python -m drift_diffusion_tcad run|inspect|figures`), `figures.py` (doping, bands, I-V with 59.5/119 mV/dec
  guides + local slope, C_j and 1/C^2, C-V), `paperstyle.py` (identical copy of the process repos' file),
  `examples/diode_B30k.yaml`. Tests `tests/test_recipe_cli.py` (runner gives J(0.5 V) 1.410448e-2 from the real
  implant file; SPEC test_figures_reproducible; refusals).

- 10:23 UTC: `scripts/make_figures.py` regenerates F10-F14 from the package with every caption number checked
  (all PASS; report on stdout for V5 diffs), `tests/test_figures.py` (fast subset + slow full). `to_device2d` wired
  to d6's Mesh2D/Device2D (2D file = 1D twin to 1e-10 V through the reader). Runner MOS C-V from the oxidation
  file equals mos_cv (T6).

- 10:28 UTC: D9 studio `studio/app.py` + `studio/pages/*.py` (six pages per ch04) + `studio/loader.py` (cached
  reads, provenance captions; no solver import), CLI `studio`. `recipe.run_device` (analyses on any Device1D).
  `tests/test_studio.py`: SPEC test_studio_pages_smoke (6 pages), test_studio_b1_metric (1.8155e-02 from the package
  on DEVSIM's B1 node set, tau 1e-8), never-calls-solver grep, app navigation. Needs `streamlit` (tests skip
  without it); please add extra `studio = ["streamlit==1.68.0"]` to pyproject (guide D9 sec. 3 pin).

## Decisions made on defaults (open to correction)
- Reader schema 1.2 = 1.1 + optional A1-A5 + `interface.h2_anneal` (maintainer decision, 2026-12-18: proposed default adopted; traps-report P1).
- Version rule: ch01 (refuse higher MINOR), not ch04's "warn" (verify list G2).
- Dose: invariant 4 at 1e-10 against sidecar; recipe check = recipe - Gaussian shortfall - A3 lost, at the block's
  tolerance; a short silicon dose with no A3 entry is refused (SPEC D6-10). 2D: producer's max-over-x quantity.
- Remap uses `mesh.remap.remap_conservative` when d2-poisson's module exists, else an identical local kernel.
- Q_f: traps-report table when the sidecar has `interface`, else 1e10 (high 3e11). D_it reported in provenance only.

## Not done yet / next
- Top-level read_structure could pass thermal_history (lead). Studio high-field and AC tabs after D7/D8 results exist.
