# NOTES d7-models

## Ready to merge (round 1, 10:05 UTC)
- `physics/mobility.py`: `constant`, `caughey_thomas`, `masetti` (dopant named; 300 K only), `arora` (two reprints),
  `klaassen` (per-species donor rows; `klaassen_set='devsim'` = DEVSIM's file verbatim), `canali` /
  `canali_with_derivative` (eq2 default, tableI at 300/370/430 K; E0 = 1 V/cm), `lombardi_surface` (form only, no
  constants), dispatcher `mobility(models, device, consts, carrier, E_par=None, at="edge", state=None,
  with_derivative=False)`: edge value from edge-averaged TOTAL doping; with field mobility returns (mu, dmu/dE_par)
  so d3 can chain dmu/dpsi_{i+1} = +dmu_dE/h, dmu/dpsi_i = -dmu_dE/h.
- `physics/recombination.py`: `srh`, `auger`, `radiative` -> (R, dR/dn, dR/dp); `lifetime_doping` (Selberherr set 3
  default); `net_recombination(n, p, consts, models, device=None, ni_eff=None)` sums what ModelSet switches on.
- `physics/bgn.py`: `klaassen`, `slotboom` -> (dEg eV, n_ie); `check_bundle` refuses mixed sets
  (ProvenanceError); `slotboom_constants(consts)` makes the only constants Slotboom is valid with.
- `physics/models.py`: `ModelSet` per INTERFACE plus extras (lifetime, radiative, mu_n/mu_p override, canali_set,
  driving_force, field_E0, arora_variant, klaassen_set); `.check(consts)`, `.provenance()`.
- Tests: test_mobility.py, test_recombination.py, test_bgn.py, test_models.py (all pass).

## Findings
- DEVSIM Klaassen.py vs our 'devsim' set: 6.7e-16 relative, majority and minority, 300 and 350 K. The 7.5e-6
  minority gap in the models run came from s1 = 0.89233 (Klaassen's paper) vs 0.892333 (DEVSIM's file).
- test_masetti_cs_effect: the 1.86 % in harvest D3-17 is |b/a - 1| relative to the Table I value; |a/b - 1| gives
  1.897 %. Both pass "<= 1.9 %"; the test uses the harvest convention.
- SPEC test_canali_velocity values (e.g. 687907.2199) omit the E0 = 1 V/cm regulariser; with it the code gives
  687907.2023 (2.6e-8 rel), inside the row's 1e-4.

## Ready to merge (round 2, 10:08 UTC)
- D7 field mobility in the solver: `dd/assemble1d.py` (opt-in `field_on`: edge mobility follows the edge field at every
  residual call; Jacobian gets dF/du += F/mu dmu/dE (-Vt/h), antisymmetric) and `dd/solve.py` adapter
  (`field_edge`, FieldMobilityWarning, refuses driving_force='qf' in Newton). Small, opt-in; d3 please glance.
- `tests/test_mobility_field.py` (SPEC D7 rows: Canali params, velocities, zero-field derivative, beta < 1, B4
  resistor n/p eq2/tableI vs DEVSIM to 9e-14, Masetti strings, junction edge mobilities, ~10x junction drop).
- `tests/test_b4_diode.py`: 0.1 um diode on DEVSIM's own 465 nodes vs DEVSIM extended precision, const / Masetti /
  Masetti+Canali: all within 6e-15 at 0.3-0.8 V (T9a). SPEC row test_b4_diode (float64 fixture, T9b) passes.
  Field-mobility Jacobian Taylor check (fails if the chain-rule term is removed).
- `benchmarks/devsim/b4_mobility.py` regenerates the fixtures (extended and f64); `scripts/make_klaassen_fixture.py`.

## SPEC notes (evidence)
- test_b4_diode's float64 values (3.420748271028732e-4 at 0.4 V) carry DEVSIM's own double-precision error: the
  extended run gives 3.4207664770275457e-4 (5.3e-6 higher), and DEVSIM's top/bottom currents differ by 1.3e-4 at
  0.4 V in double. T9b (10 x spread) absorbs it; the extended fixture is the better target (T9a, 1e-9). Suggest the
  SPEC row point to b4_diode_masetti_eq2.json.

## Ready to merge (round 3, 10:16 UTC)
- Klaassen mobility inside the 1D Newton: `physics.mobility.AssemblyMobility` (replaces the adapter in dd/solve.py;
  node model with central-difference n/p derivatives, geometric-mean edge mobility as DEVSIM Klaassen.py,
  Canali on top via d mu/d mu_L), `dd/assemble1d.py` gains the n-p cross terms. The Klaassen refusal in
  resolve_models is removed (BGN/FD refusals stay).
- `tests/test_b4_diode.py`: DEVSIM Klaassen diode at 300 and 350 K (doping +1 cm^-3 because Klaassen.py divides by
  the dopants) within 1e-14 (T9a); Jacobian column checks (u, n, p columns vs central differences) for Klaassen,
  Klaassen+Canali, Canali. Note: the n-p cross terms are below what a column check can resolve here (removing
  dmu_n/dp still passes); the u-terms are caught.
- `tests/test_mobility_measured.py` (marker measured, T11): Klaassen vs Sproul D_n(T) chi^2/N < 1 (verify C6),
  Masetti vs NBS P fit rms/RSD < 1, Klaassen lattice vs Canali within 5 %.
- 350 K parity keeps DEVSIM's n_i = 1e10 (parity only; physics runs need n_i(T)).

## Ready to merge (round 4, 10:24 UTC) - band-gap narrowing in the 1D solver (v1.1, opt-in)
- `ModelSet(bgn='klaassen')` (or 'slotboom' with `bgn.slotboom_constants`) now runs in `dd`: `DDSystem1D(...,
  ni_nodes=n_ie)`; equilibrium n = n_ie e^u; contacts neutral with their node's n_ie (`contacts.contact_values(...,
  ni)`); SRH/Auger with n_ie (n1 = p1 = n_ie); SG fluxes with u + theta (electrons), u - theta (holes). EdgeFluxes
  gains hole Bernoulli fields (default = electron ones, so the no-BGN path is bitwise unchanged).
- resolve_models no longer refuses BGN (mixed bundles still refused by physics.bgn); Fermi-Dirac still refused.
  tests/test_dd_refusals.py: the BGN case became fermi_dirac and slotboom-with-the-lock (d3's file, one line).
- Reference: DEVSIM with the same narrowing written as model strings (benchmarks/devsim/b4_mobility.py, BGN=klaassen,
  NA_TOP/ND_BOT): 1e18/1e18 and p+ 1e19 / n 1e17 diodes, and the asymmetric diode without BGN: all within 5e-15.
  tests/test_bgn_dd.py (7 tests).

## Ready to merge (round 5, 10:26 UTC) - n_i temperature law and the heavily doped diode gate
- `physics.bgn.ni_lock_T(T)` (1.0e10 at 300 K carried with Misiakos' shape) and `constants_at_T(consts)`; the bundle
  check accepts either the lock as given (DEVSIM style, every T) or its T law. Interface request for lead: codata
  constants keep n_i = 1.0e10 at every T; physics runs away from 300 K should use constants_at_T (or D0 adopts it).
- `tests/test_neugroschel_bgn.py` (measured, medium, 9 s): Neugroschel & Lindholm 1979 heavily doped n+p diodes,
  25 points 322-359 K. No narrowing: 0.10-0.32 of measured J0 (every point outside the 2-sigma band, matching
  data-report F3). Klaassen bundle: 0.43-1.01, 22 of 25 inside the factor-2.13 band (UF8-2 at 322-332 K at
  0.43-0.46 just outside), median inside. Ratios rise with T in every device (about +25 % over 30 K), a hint that
  the T law of n_i or of the narrowing is slightly off; limitation, not a fix (box emitter profile, Ln and base
  mobility are larger unknowns).

## Ready to merge (round 6, 10:29 UTC) - Sproul at all temperatures (T11)
- `tests/test_sproul_temperature.py`: (1) the n_i law vs Sproul's measured n_i(T): all 21 within 2 sigma (law/Sproul
  0.96-1.03); (2) the solver with Klaassen + n_i law, no measured D_n input, vs I01 - I0e(T) at 275-375 K: all 21
  within 2 sigma(n_i^2), 20 within 1 sigma (100 ohm cm at 375 K: +10.2 % vs 9.4 %). Low-injection bias chosen per
  cell (n/N_A <= 1e-3).

## Ready to merge (round 7, 10:36 UTC) - lead's item: n_i(T) and Eg(T)
- `constants.ni_T(T)` (1.0e10 at 300 K exactly, Misiakos shape, registry mat.ni.fit.misiakos.eq5.*) and
  `constants.Eg_T(T, varshni='icf')` (Varshni, mat.Eg.varshni.*). codata2022 `get_constants(T)` and `with_T(T)` now
  carry n_i(T) (source string says so); devsim_parity keeps 1e10 at every T, as DEVSIM. Every module reading
  consts.ni gets it; no other change needed (full suite green). physics.bgn.ni_lock_T now calls constants.ni_T.
- `tests/test_temperature.py`: lock exact, law vs independent evaluation, parity unchanged, Varshni, 400 K V_bi from the
  D2 solver vs U_T ln(N_A N_D/n_i^2) (1e-6), short-base diode current vs analytic at 300 and 400 K (-0.16 %, -0.26 %).
- Eg(T) is not used by n_i (Misiakos fit carries its own T law); it is available for MOS phi_ms / band diagrams
  (materials.py still has Eg 1.12; owners may switch to Eg_T(T) when T != 300 K).

## Ready to merge (round 8, 10:44 UTC) - D7 qf driving force (lagged) and Klaassen+Canali parity
- driving_force='qf' (D7 guide open question 1): Picard on the edge mobilities (Canali at the quasi-Fermi gradients,
  phi with n_ie), Newton inside, stop at 1e-12 relative change (dd/solve._solve_at, DDSystem1D.freeze_qf_mobility,
  AssemblyMobility.qf_edge). Refused with Klaassen. Uniform bar reproduces DEVSIM's plain-field B4 currents to 1e-10;
  at 0 V the qf mobilities equal the low-field ones (< 1e-4), plain field drops ~10x at the junction.
- FINDING (for the D7 guide / plan): on the 0.1 um B4 diode the qf option lowers the current 62-82 % (0.4-0.8 V),
  more than the plain field. Ideal ohmic contacts pin minority n at n0 (100 cm^-3), so J/(q n) near the contact is
  ~8e14 cm/s at 0.5 V without saturation; qf-driven Canali caps it at v_s. With qf the result is set by the contact
  model; pair it with a finite surface recombination velocity. This likely explains DEVSIM's qf Newton divergence too
  (inferred, not tested). Default stays 'efield' (plan).
- Klaassen + Canali diode vs DEVSIM (Canali layered on DEVSIM's Klaassen edge mobility): T9a passes.
