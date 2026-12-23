# DECISIONS (drift-diffusion-tcad)

Design choices made while building v0.00 (2026-12-19). Each names its evidence. "Maintainer decision" marks
choices made by the maintainer; everything else is a default from the planning repo (not public; device start sheet sec. 4) or a build finding,
open to revision by the maintainer. Physics choices without a default are in the planning repo's deferred list (not public).

| id | decision | evidence / source |
|---|---|---|
| DD-01 | Package `drift-diffusion-tcad`, import `drift_diffusion_tcad`, layout of tcad-plan vol1 ch04 Fig. dd-tree | ch04 sec. Package tree |
| DD-02 | Two frozen constants modes, `codata2022` (default) and `devsim_parity`; never mixed; fixtures carry their mode and a mismatch is refused | ch04 sec. Constants modes; SPEC conflict 12 (3 % current difference between modes) |
| DD-03 | n_i locked at 1.0e10 cm^-3 in both modes; a Nc/Nv/Eg bundle that does not reproduce its printed n_i is refused | C-19; D0 guide (Sze bundle gives 1.066e10, +10.4 %) |
| DD-04 | eps_Si 11.7 in codata mode (C-49 open: 11.7 vs 11.9) | DEVICE-START-HERE sec. 4 (open maintainer decision; every codata reference file uses 11.7) |
| DD-05 | Contact densities by the stable (majority-first) form | D0 guide P4 (naive form gives 128 instead of 100 cm^-3 at -1e18) |
| DD-06 | Dirichlet (contact) nodes eliminated from the unknowns | D0 guide P1 (unit Dirichlet rows change cond by 7.9x under scaling) |
| DD-07 | Five-branch Bernoulli (seams 0.02, 37, 745); DEVSIM's double-precision dBdx not used as truth near 0 | D1 guide sec. 2 |
| DD-08 | Damping: armijo default with positivity cap; bank_rose option with K starting at 0 and a row-scaled residual norm | SPEC D1; build finding (plain-norm Bank-Rose stalls at t ~ 2e-23, NOTES-lead.md) |
| DD-09 | Junction node gets the control-volume-averaged doping; carriers and doping lumped with the same quadrature | SPEC sec. 0 mesh rules; D2 guide |
| DD-10 | Peak field reported as the Gauss-recovered field (order 2), not the largest face field (order 1) | D2 guide; verify list B |
| DD-11 | Density unknowns scaled per node in Newton; stopping gate continuity residual <= 1e-12 of the largest flux term | solver-report finding 2; verify list B |
| DD-12 | Terminal current = minority currents + recombination sum, not the contact-edge flux | D3 guide; verify list A |
| DD-13 | Mobility from total doping N_D + N_A; charge from net doping | referee fix 6 |
| DD-14 | `models=None`: codata -> Masetti + SRH (ModelSet()); devsim_parity -> DEVSIM simple physics (constant 400/200, SRH 1e-5) | DEVICE-START-HERE sec. 4; build decision, 2026-12-19 (parity constants set already carries DEVSIM's mobility and lifetime) |
| DD-15 | MOS gate boundary psi = V_G - phi_ms + psi_bulk; HF C-V default is Brews' fixed-inversion-charge rule | referee fix 1; cv-report s2.3 |
| DD-16 | 2D Si/SiO2 interface edges use the arithmetic (half-face) permittivity | referee fix 9 |
| DD-17 | Oxide charge from the recipe when the sidecar has it, else 1e10 cm^-2 (3e11 high case) | Maintainer decision, 2026-12-18: the proposed default was adopted |
| DD-18 | Handoff schema 1.2 = 1.1 + optional A1-A5 + `interface.h2_anneal`; reader refuses newer minor versions, keys on `dimension` | Maintainer decision, 2026-12-18: the proposed default was adopted; verify list G |
| DD-19 | BGN off in every v1.0 test; when on, only matched sets (Klaassen with 1.0e10, or Slotboom with its own n_i0) | referee fix 8; DEVICE-START-HERE sec. 4 |
| DD-20 | Canali with the plain electric field (warning raised); quasi-Fermi driving force refused in Newton (lagged only) | D7 guide P1, P2 |
| DD-21 | DEVSIM is never a runtime dependency; parity tests read stored JSON fixtures; tests/conftest sets DEVSIM_MATH_LIBS by default | brief; review note |
| DD-22 | C-16 (negative low-frequency AC conductance on the 20 um diode) closed as a rounding effect of contact-edge current extraction; the AC solve reads current from minority currents | Maintainer decision, 2026-12-19: the closure was approved; tests/test_ac.py C-16 verdict test, tests/test_ac_crosscheck.py, specs/D8 sec. 8 |
| DD-23 | Live page and notebook use `interactive.py` with coarse meshes (diode 241 nodes, junction capacitance 201, MOS 150 Si + 20 oxide nodes) so every redraw takes under 3 s in the browser; the junction-capacitance panel calls `dd.sweep` + `ac.small_signal.linearize` + `admittance` instead of `junction_capacitance`, which re-solves the DC state per point | `tests/test_interactive.py` (timing and extremes); the two paths agree to 1e-12 on the plan diode (checked in the build) |
| DD-24 | Ruff selects E, F, W, I only; E501 and a few style rules are ignored per file for src, scripts, tests and validation; no physics line was changed to satisfy ruff (only import order and one unused import) | `pyproject.toml` `[tool.ruff]`; full test run before and after |
| DD-25 | `PROVENANCE.md` is a hand-written table with the planning registry's status per row; rows with no registry record are second-hand and marked UNVERIFIED; the `provenance.yaml` checker of the oxidation repo is not built for v0.00 | task brief, 2026-12-20; `tools/const.py` of the planning repo |
| DD-26 | Layout follows the suite: `validation/devsim/` (was `benchmarks/devsim/`), `validation/measured/README.md`, `docs/guide_mesh_poisson.md` (was `docs/D2_mesh_poisson.md`); package version 0.0.0 for release v0.00 | `SUITE-STYLE.md`; sibling repositories |
| DD-27 | Round-off bounds for two tests that failed only on GitHub's runners: the one-contact zero current is bounded by 100 eps J0 (it is read from a majority flux; spec D3 floor for majority sums), not 1e-18 A/cm2 (the minority-form floor); the D6 mesh lines by 100 eps of the extent and the doping by 100 eps max(1, ln(N_pk/N)) per node, not bit equality. Cause: NumPy picks AVX2 or AVX-512 code for exp/log by CPU, which moves the last bits | GitHub run 50690979406 (2.886e-10 A/cm2 = 1.0e-16 J0); reproduced here with `NPY_DISABLE_CPU_FEATURES="X86_V4 AVX512_ICL AVX512_SPR"` (mesh lines 5.3e-16 rel, doping 8 eps ln ratio); full suite passes both ways |
| DD-28 | Release tags equal the package version: v0.0.0 (was named v0.00), v0.0.1 ...; the sibling repositories' writers frozen at their 2026-12-18 branch are released in their v0.0.1, so references to "v0.02 writers" now read v0.0.1. Earlier rows keep their wording. Proposed 2026-12-21; merging this row is the maintainer's approval | suite release naming, 2026-12-21 |
| DD-29 | Live page rebuilt as a workbench with a validation tab. A data layer in the package (`views.py`, plain dictionaries, no matplotlib) replaces the matplotlib images; starting values are computed at build time, so the page shows package numbers before Pyodide loads. The measured diode rows are stored results of the measured-data tests (`data/measured_comparison.json`), recomputed by `tests/test_views.py`; the C-V row is solved in the view with the flat-band voltage that minimises the worst deviation (−0.3535 V). `scripts/make_site.py`, `tests/test_site.py` and `site/` are byte-identical in the three repositories. No model, constant or default changed | maintainer's choice from mock-ups, 2026-12-21 |
