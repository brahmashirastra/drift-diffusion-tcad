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
