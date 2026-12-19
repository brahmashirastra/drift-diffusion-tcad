# NOTES d4-parity (D4: DEVSIM parity B0-B3, reference harness)

## Ready to merge (branch build/d4-parity, merged with main 8846f67)
- `src/drift_diffusion_tcad/devsim_mesh.py`: DEVSIM 2.13.0's 1D mesher re-implemented from its source
  (MeshUtil.cc getPoints/equidistance/variable, Mesh1d.cc SetLocationsAndTags; commit 3542497). `mesh_points(lines)`,
  `devsim_diode_mesh("diode_1d"|"ssac")`, `devsim_cap_mesh()`, `devsim_step_doping`, `devsim_diode_device`.
  Bitwise equal to DEVSIM on the B1 diode (465 nodes) and on 400 random line sets (`scripts/check_devsim_mesh.py`).
- `scripts/make_devsim_fixtures.py` -> `tests/data/devsim/{b1_diode_f128,b1_diode_f64,b3_cap1d}.json` (with node
  psi, n, p at every bias, DEVSIM's q int USRH, region parameters, devsim_info). Reproduces every published number
  (1.2059244520e-07 ... 1.8155154839e-02 A/cm2; f64 top 4.4875293238e-04, 1.8155155173e-02; cap 3.451499999999999e-13).
- `tests/golden.py`: reusable harness for everyone. `load_golden(name)` (units line, per-column/per-row units,
  constants mode incl. per-row tables like g2_conv), `load_fixture(name, mode)`, `compare(table, column, actual,
  unit=, mode=, tol="T1|T2|T6|T9a_current|T9a_potential|T9b|T10" or rtol/atol, key="V", at=[...], where={...})
  -> Comparison(.check(), .summary())`; pint unit conversion, ModeMismatchError on a mode clash.
  `tests/data/golden/` = copy of research/1219/golden/out (45 CSVs + meta + MANIFEST.md, 1.4 MB).
- `tests/reference/dd1d_indep.py`: independent DD implementation of DEVSIM's equations (port of the D4 guide's
  script) so B1/B2 rows are checked on two codes.
- `benchmarks/devsim/README.md`: install recipe (DEVSIM_MATH_LIBS=liblapack.so.3:libblas.so.3), settings, pitfalls.

## SPEC rows passing (D4), on both the reference and the package D3 solver
test_b0_parameters, test_b1_equilibrium_potential, test_b1_current_float128, test_b1_current_float64_shipped,
test_b1_zero_bias, test_b1_needs_identical_mesh, test_b2_decomposition (+ test_b2_vbi), test_b2_no_ideality_gate,
test_b3_cap_charge, test_devsim_fixtures_regenerate (devsim marker). Plus test_parity_fixture_mode_refused,
test_devsim_mesh.py (10), test_golden_harness.py (8).
Measured (package solver, dd.solve_bias_1d on DEVSIM's nodes): J vs DEVSIM float128 -4.4e-15, -2.0e-15, -3.4e-15,
-4.8e-16, +1.9e-15 relative at 0.1-0.5 V (gate 1e-9); J(0) = -1.4e-22 A/cm2 (gate 1e-20); psi max 1.1e-16 V
(gate 1e-12). Reference code: -4.0e-15 ... -5.9e-15, J(0) -5.6e-23, psi 2.5e-16 V.

## Added round 2 (tests/test_dd_devsim_refined.py)
- B1 parity on DEVSIM's nodes split m = 2, 4, 8, 16 times (up to 7425 nodes) vs the golden mesh columns: T9a passes
  at every m; zero bias <= 1e-20.
- Convergence: order 2 at 0.1-0.2 V; our finest-triple order equals the golden run's own column to 1e-8
  (0.3-0.5 V are pre-asymptotic in both codes: 4.68, undefined, -0.89, so no order gate is possible there).
- Own junction mesh (d2's junction_mesh, cell-averaged doping) vs golden extrapolated: T10 passes; the same run
  fails T9a against DEVSIM's own-grid numbers (verify list C2 confirmed on the package).
- Auger (Dziewior-Schmid 2.8e-31 / 9.9e-32) on DEVSIM's nodes vs g3_b1_auger: T9a passes.

## D8 cross-check (round 3)
- I wrote a D8 AC solver while no d8-cv branch existed; d8-cv finished first, so mine is withdrawn from the package
  and kept as `tests/reference/ac1d_indep.py` (linearises through the D3 Jacobian; d8-cv's builds its own).
- `tests/test_ac_crosscheck.py`: reference vs DEVSIM ssac C at T9a (passes now); package vs reference on 5 devices
  (parity ssac/B1/20 um, codata Masetti 4 um and its mirror), 1 Hz-1e11 Hz: agree to <= 1e-8 against d8-cv's
  build/d8-cv 7a3f4d3 (run in a worktree). Skips on this branch until ac_solve is on main.
- `test_package_models_none` FAILS against build/d8-cv 7a3f4d3: ac_solve(models=None) in codata mode raises
  RefusalError("no mobility given") while dd.solve_bias_1d(models=None) uses ModelSet(). Told d8-cv on BOARD. After
  the lead merges d8-cv this row stays red until that is fixed (it is a real interface mismatch, not a tolerance).

## Round 4
- Review R4-4 done: test_dd_devsim_parity.py imports dd.solve_bias_1d and ModelSet unconditionally (no skip guard).
  test_ac_crosscheck.py keeps its guard only until d8-cv is on main (then I remove it).
- New fixture b1_diode_1um_f128 (currents only, 2 KB) and test_b1_second_length_1um: package on DEVSIM's 4651-node
  1 um list vs DEVSIM float128 at T9a; the fixture equals harvest D4-05 (another run) to all 10 digits. The maker
  regenerates the other three fixtures bit for bit.

## Findings / for lead
- (negligible, no result moves) `constants.contact_densities` adds DEVSIM's 1e-10 cm^-3 to the minority density
  too: 100.0000000001 vs DEVSIM's n_i^2/(1e18 + 1e-10) = 99.99999999999999 (simple_physics.py l.337-344 adds it to
  celec/chole only). 1e-12 relative on the contact minority value; parity currents still 5e-15. If you want exact
  DEVSIM form: add `contact_eps_density` to the majority before computing the minority. My test uses the T9a class.
- SPEC wording: test_b3_cap_charge's package check is the box-method Laplace on DEVSIM's nodes inside the test
  (the case is linear and charge-free); once D2/D5 expose a dielectric-only Poisson with two gate contacts it can call
  that instead. Not a blocker.
- DEVSIM's 1D mesher inserts one point at x_h - s_h when its geometric series lands within 1e-10 of a mesh line
  (MeshUtil.cc l.55-60); that leaves a tiny cell before the last full one. Any agent regenerating a DEVSIM mesh
  must use `devsim_mesh.mesh_points`, not a hand-written geometric series (4 of 245 random cases differ otherwise).
