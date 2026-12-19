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

## Not yet
- test_b4_diode needs d3's solver (planned once d3 lands).
