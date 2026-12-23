# Changelog

All notable changes to this project, in the [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) layout. Versions are
v0.0.0, v0.0.1, ...; tag `v0.0.N` is package version 0.0.N. The structure-file schema version (1.2) is separate and is
stored in the file.

## [Unreleased]

## [v0.0.1] - 2026-12-22

### Added
- `drift_diffusion_tcad.views`: one function per tab of the live page. Each returns curves, points, tables, validity and sources as a
  plain dictionary, without matplotlib (`viewkit.py`, identical in the three repositories). `tests/test_views.py` holds
  them to the notebook figures and the README.
- Validation tab: Berman and Kerr 1974 C-V, Sproul and Green 1991 at 300 K and from 275 to 375 K, Neugroschel and Lindholm 1979 and, labelled as another code, DEVSIM;
  median and worst deviation per data set, then the selected set point by point.
- `scripts/make_measured_reference.py` and `data/measured_comparison.json`: the measured diode data beside the package's
  results, taken from the measured-data tests and recomputed by `tests/test_views.py`.

### Changed
- Live page redesigned as a workbench: conditions, plot with the deviation from measurements, results, validity range and
  sources. Tabs: MOS capacitor, diode, junction capacitance, mobility, drift velocity and validation.
  Export CSV, Copy link (conditions in the URL), Cite, and the Python call that gives the same result.
- The page uses the palette, dash order and concentration map of the README figures; `tests/test_site.py` compares them.
- The page opens with every tab already computed at build time (`site/defaults.json`) and recomputes with the package
  once Pyodide has loaded. It no longer downloads matplotlib; fonts are served from `site/fonts/` (IBM Plex, OFL).
- Refused combinations show the package's own reason.
- Labels of horizontal lines sit below the line, clear of the marker's label.

## [v0.0.0] - 2026-12-20

First release (package 0.0.0). Built 2026-12-19 and 2026-12-20 from specs D0-D9; the DEVSIM parity gates and the figure
caption checks pass.

### Added
- Constants and scaling (D0): two frozen modes, `codata2022` (default) and `devsim_parity`, never mixed; materials registry;
  Markowich scaling. $`n_i = 10^{10}\ \mathrm{cm^{-3}}`$ in both modes.
- Kernels (D1): five-branch Bernoulli function, Jacobian checker, Ruiz equilibration, Armijo and Bank-Rose damping, Newton driver.
- Meshes and Poisson (D2, D6): 1D meshes (sinh, graded, junction, refine), 2D tensor meshes, dose-conserving remap in 1D and 2D;
  equilibrium Poisson in 1D (with oxide and gate) and 2D.
- Drift-diffusion (D3): coupled 1D solver (Scharfetter-Gummel, scaled Newton, Gummel start, bias continuation, minority-flux
  terminal current); 2D solver on tensor meshes.
- DEVSIM parity (D4): DEVSIM node sets, stored JSON fixtures, parity report over 20 golden 1D groups and all mesh levels
  (`validation/devsim/PARITY.md`). DEVSIM is not a runtime dependency.
- MOS capacitor (D5): closed forms, quasi-static low-frequency C-V, high-frequency C-V by Brews' fixed-inversion-charge rule,
  oxide-charge defaults from the process recipe.
- Models (D7): Masetti, Caughey-Thomas, Klaassen and Arora mobility; Canali field dependence; SRH, Auger, radiative
  recombination; band-gap narrowing sets `klaassen` and `slotboom` (matched $`n_i`$ required); ohmic, Schottky and circuit contacts.
- AC small-signal (D8): frequency-domain solve on the DC state; junction and MOS capacitance; the negative low-frequency
  conductance of the 20 µm diode (C-16) closed as a rounding effect (DD-22).
- Structure files (D6): reader for the implant and oxidation handoff (schema 1.2), 1D and 2D; refuses newer minor versions.
- Studio (D9): Streamlit viewer with a live Playground page and a bundled example result.
- CLI (`python -m drift_diffusion_tcad`) and recipe files (YAML or JSON).
- Figures F10-F24 and three demo GIFs (`scripts/make_figures.py`, `scripts/make_demos.py`); every caption number is recomputed
  and checked on each run.
- Five worked examples in `examples/`; build notes in `docs/build-notes/`.
- Live page (`site/`, Pyodide), `src/drift_diffusion_tcad/interactive.py` (five plot functions with numeric
  readouts), notebook `examples/notebooks/explore_device.ipynb`. The page code is shared with the oxidation and
  implant repositories: typed inputs beside each slider, Reset, Copy link and PNG per panel.
- `docs/models.md`, `docs/parameter_sets.md`, `PROVENANCE.md`, `LIMITATIONS.md`, `DISPUTES.md`; CI and Pages workflows.

### Changed
- `PROVENANCE.md` Sources is now a table of every work the code, data, tests, figures and README cite (27 rows), with
  its library key and what it supplies; earlier it listed only the main sources.
- `benchmarks/devsim/` moved to `validation/devsim/`; `docs/D2_mesh_poisson.md` renamed `docs/guide_mesh_poisson.md`.
- Axis labels, F10 and several other figures redrawn in the suite style; GIFs rendered at 1000 px width. No computed number changed.

### Fixed
- Two tests that passed locally and failed on GitHub's runners now bound round-off instead of asking for bit equality
  (DD-27): `test_one_contact_equilibrium_current_zero` (100 eps of the largest flux term) and
  `test_integration_devsim_same_mesh_2d` (mesh lines and doping). Cause: NumPy's AVX2 and AVX-512 exp/log differ in
  the last bits.
