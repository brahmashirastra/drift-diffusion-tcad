# NOTES d3-diode (D3: coupled 1D drift-diffusion)

## Ready to merge (branch build/d3-diode)
- `dd/assemble1d.py` (DDSystem1D: residual + analytic Jacobian, contacts eliminated), `dd/sg.py` (sg_flux_n/p with
  derivatives), `dd/contacts.py` (ohmic values via constants.contact_potential/contact_densities),
  `dd/newton.py` (column scaling by (1, n, p) + row scaling + splu; positivity cap; Armijo accepting either the plain
  or row-scaled residual norm), `dd/gummel.py`, `dd/stopping.py` (continuity residual / J0 <= 1e-12),
  `dd/current.py` (minority-flux terminal current), `dd/solve.py` (`solve_bias_1d`, `sweep`, `DDOptions`,
  bias continuation 0.1 V x1.5 / 2, min 1e-4 V), `dd/devices.py` (`plan_diode`).
- Uses `kernels.bernoulli.bernoulli_pair` (local copy deleted, as asked 10:03).
- Models: `physics.models.ModelSet` only (models=None -> ModelSet(): Masetti, SRH with consts/DEVSIM tau);
  `dd.constant_models(tau, mu_n, mu_p)` builds the constant-mobility ModelSet the D3 reference diodes use.
  `dd/models_local.py` deleted (10:12). A (rec, mob) tuple of duck-typed objects is still accepted (MMS tests use it,
  because ModelSet.check refuses the scaled unit constants). Refused for now: field mobility, Klaassen, BGN, FD.

## SPEC rows passing (D3)
test_dd_current_regression (all 8 biases, worst 1.29e-10 vs DEVSIM extended), test_short_base_srh_off,
test_ideality_srh_off (n_local 1.003-1.005 at 0.2-0.5 V), test_ideality_srh_peak (109.108 mV/dec at 0.18 V, target
109.1), test_ideality_length_matters (0.3 um: 77.1), test_stopping_residual (4e-15 to 7e-15), test_zero_bias_current
(-7.6e-22 A/cm2), test_current_conservation (passable form, below), test_newton_tolerance_reachable,
test_gummel_then_newton (3 sweeps + 1 Newton at 0.3 V; 5 + 2 at 0.6 V), test_newton_damping_counts (6, 7, 9 = proto),
test_sg_equilibrium_zero_flux, test_taylor_assembled, test_mms_coupled_dd, test_mms_sg_strong_field,
test_mms_sg_uniform_field, test_mms_sg_minority_precision.
Not mine: test_ct_mobility, test_masetti_*, test_mobility_*, test_srh_zero_at_equilibrium, test_auger_coefficients
(d7-models owns test_mobility.py / test_recombination.py).

## SPEC targets that look wrong (evidence)
- `test_current_conservation` "face currents equal to 1e-10 relative at 0.5 V": unpassable for any float64 code.
  Face currents scatter by about 9e-9 A/cm2 (each is a difference of terms of size J0 = 1.6e6 A/cm2); at 0.5 V that
  is 2.7e-7 relative (D3 guide d3_gates.out: 2.6e-7 to 3.9e-7). The cited source D3-13 printed only 7 digits
  (2.461765e-02 min = max), so it never showed 1e-10. Tested instead: face spread / J0 <= 100 eps and minority-flux
  current = face currents to 1e-6. Suggest the SPEC row use that wording.
- `test_mms_sg_minority_precision` says plain n variables fail (order -2.9). With per-node column scaling (which the
  Newton uses anyway) plain-n relative errors converge at order 2 (1.68e-3, 4.57e-4, 1.18e-4, 2.96e-5 at N = 80-640).
  The row passes; the note "forces Slotboom variables" is not needed when density columns are scaled.
- `test_ideality_srh_peak`: the peak is the low-bias (SRH-regime) maximum. The global maximum over 0.1-0.8 V is the
  high-injection rise (n up to 2.2 at 0.79 V). The test looks for the peak below 0.5 V and asserts it sits at
  0.12-0.25 V.

## Added after the first merge
- `tests/test_dd_devsim_d3.py` + `tests/data/devsim/g3_d3_*_m135.json` (made by `scripts/make_d3_devsim_fixtures.py`
  from golden/out g3_d3_*.csv): 80 biases x {codata, parity} x {SRH off, 1e-5, 1e-8} on DEVSIM's 135-interval d3
  mesh, T9a; worst disagreement 4.8e-13. (d4-parity: these are the D3-diode golden files, not B1; no overlap intended.)
- `tests/test_sproul_diode.py` (BOARD item, claimed 10:03): Sproul & Green 1991 (DOI 10.1063/1.349645) 300 K cells.
  Solver vs refined analytic (depletion edge + emitter term) 0.13-0.35 %; vs measured I01 - I0e: +6.7, +1.6, -7.1,
  -5.9, -9.0 % against one-sigma 8.2, 8.0, 11.5, 11.7, 23.3 %: all inside one sigma, as data-report F1 found with DEVSIM.
  Note: data-report's DEVSIM column is 0.9-2.3 % off my values and off the analytic current (DEVSIM run used ps = 2 um
  in the base and contact-edge currents); my mesh is converged (2e-7 and 1e-7 junction spacing give identical digits).
- 10:20 models=None: codata2022 -> ModelSet() (Masetti, INTERFACE sec. 5 default); devsim_parity -> ModelSet(mobility=
  "constant") so "parity mode" means DEVSIM's simple_physics set (d9's integration test relies on that). Merged main.
- 10:35 Flux contacts in the DD assembly: `Contact(kind="schottky", barrier=...)` (thermionic emission both carriers,
  physics.contacts.schottky_equilibrium, A** 110/30, image force off) and `Contact(kind="ohmic", surface_recomb=S)`
  (majority held, minority Robin S (c - c0)). Flux-contact nodes stay unknowns with identity rows for psi (and the
  held carrier); terminal current from the Schottky boundary flux, else the minority-flux identity over interior nodes.
  `tests/test_contacts_dd.py`: SPEC test_schottky_iv (TED quadrature, -0.27/-0.49/+0.44 %), DEVSIM robin run 7e-6
  forward / 6e-5 reverse, SPEC test_surface_recombination (analytic 0.3-0.6 %, DEVSIM 1.4e-4 to 2.5e-4), limits.
  Finding: contacts/scripts/schottky_devsim.py sets tau 1e-6 at device level, but its printed currents are DEVSIM's
  region default 1e-5 (evidence: with 1e-5 we match it to 7e-6/6e-5; with 1e-6 reverse current is 4.3 % higher from
  depletion generation, while forward agrees to 1.8e-3). The SPEC row should name tau 1e-5.
  Finding: "S -> infinity within 0.1 % of ohmic at 1e7 cm/s" is 0.103 % (1/S trend: 1e-4 at 1e8); test uses 2e-3.
- 10:45 Newton robustness: when the positivity cap would cut the step below 0.5, densities the linear step would
  more than halve are updated in log space (c exp(t dc/c)). Reverse jumps went from failing / thousands of
  iterations (plan diode to -50 V: 20.6 s, 5600 its) to 5-7 iterations per step (0.6 s, 151 its); forward to 1.2 V
  160 -> 46 its; every D3 regression number and the prototype's damping counts (6/7/9) unchanged. Tests:
  test_reverse_sweep_robust (generation current 0.80 x q n_i W/(2 tau)), test_high_injection_converges.
- 10:40 Merged build/d5-mos. d5's dd/boundary.py (a DDSystem1D subclass with its own Robin rows) is now a thin layer
  on the native flux contacts: BoundarySolver (stateful continuation), solve_circuit / solve_current_drive (block C),
  image force via DDSystem1D(image_force=True) / flux_params_at (Genius form, n-type only). d5's tests kept as
  tests/test_contacts_drives.py (all 6 pass unchanged on the native path); mine stay tests/test_contacts_dd.py.
  One implementation of the boundary rows now, so they cannot disagree.
- 10:50 One-contact devices / insulating (symmetry) edges: a device end without a contact is a zero-flux,
  zero-field edge (box method, no extra rows); equilibrium Poisson and the terminal current handle it.
  tests/test_symmetry_edge.py = SPEC D3c test_symmetry_edge: n+ n n+ with generation 1e20 cm^-3/s, full vs half
  with the centre as an insulating edge: psi 4e-15 V, n and p 1e-15 relative. (An n+ p n+ mirror would leave the
  p region floating under generation, a much harder and different problem, so the n+ n n+ form is used.)
- 10:55 Speed: 1D Newton solves the scaled system by banded LU (solve_banded, partial pivoting, |row-col| <= 5) and
  the Jacobian sparsity pattern is cached per system. Plan-diode sweep of 80 biases 2.04 s -> 0.88 s; full suite
  71 s -> 52 s; every regression and DEVSIM test unchanged (same scaling, answers equal to rounding).
