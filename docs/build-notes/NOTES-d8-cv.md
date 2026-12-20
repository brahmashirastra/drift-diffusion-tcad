# NOTES d8-cv (D8 small-signal AC, v1.1)

## Ready to merge (branch build/d8-cv, merged with main at 10:31 UTC; whole suite 532 green)
- `src/drift_diffusion_tcad/ac/small_signal.py`: `linearize`, `SmallSignalModel`, `admittance`, `ac_solve`
  (INTERFACE signature), `gate_charge_response`, `hf_capacitance` ('lf' | 'brews' | 'frozen').
  Unknowns are quasi-Fermi shifts; flux d psi terms carry (n_b - n_a e^D) computed from the quasi-Fermi difference, so
  they vanish exactly at zero current. Carrier rows on segments closed at one end (next to an oxide) are running
  balances (cv-report s2.4), stored sparsely with prefix-sum unknowns (same answers as the dense form to 4e-9, 15x
  faster). Segments entered from an ohmic contact keep plain rows (running sums there cost 1.2e-4 at f = 0).
  Terminal current: two ohmic end contacts -> each carrier read where it is minority, moved with its own continuity
  sum (KCL residual 1e-12 and below); otherwise the edge with the least carrier conductance (oxide edge for a gate).
  C(f = 0) from the exact first-order term J X1 = -M X0.
- `ac/steady.py`: `equilibrium_state`, `dc_state` (coupled Newton in psi, phi_n, phi_p). Same psi as D3's
  `solve_bias_1d` to 1e-16 V on the ssac diode; kept so the AC module is testable alone (production dc is D3).
- `ac/mos_ac.py`: `mos_ac_cv(stack, sweep, consts, freqs)` = full AC at D5's equilibrium states (C and G vs V_G, f).
- `junction_capacitance(device, consts, V)` (INTERFACE name), in small_signal.py.
- Interface traps in the AC solve (`InterfaceTraps`, `linearize(..., traps=)`; `mos_ac_cv` takes `stack.Dit`): trap
  occupancy per level as extra unknowns with its SRH rate equation (capture cross sections default to the traps-report
  (100) values). Single level in depletion follows Nicollian & Brews eq. 5.7a,b (nicollian1982 p195-196 read) to
  8e-4 (G_P/w) and 1.7e-3 (C_P); with a uniform D_it the f = 0 AC equals D5's quasi-static C_lf with traps to 5e-12,
  and slow traps at 10 MHz equal D5's Brews with traps frozen to 1e-6. The fast carrier's capture term is computed
  through the rate equation (its direct form cancels two huge terms and cost 1e-5 in inversion).
- `tests/test_ac.py` (25 tests), `tests/ac_cases.py` (devices), fixtures `tests/data/devsim/ac_ssac_diode.json`,
  `ac_mos.json` (script `scripts/make_ac_fixtures.py`), `tests/data/berman_kerr_fig4_27.csv`.

## SPEC D8 rows (all pass)
| row | measured |
|---|---|
| test_ac_vs_devsim_ssac (1e-4) | 1e-12 at 0-0.5 V (also through D3's solver) |
| test_ac_vs_depletion (5e-5) | 1.3e-5 to 1.6e-5 at 0-0.4 V |
| test_ac_low_frequency_limit (1e-3) | 1.5e-7 (0 V), 5e-7 (0.4 V) |
| test_ac_row_column_sums (1e-10) | 9e-13 at 0.2 V down to 3e-18 |
| test_c16_capacitance (1e-4) | 2e-10 vs DEVSIM on its own meshes, both contact cells |

Other gates: MOS AC(1e-8 Hz) = LF to 1.2e-10 and AC(100 kHz) = Brews to 6e-10 at every V_G (0.8-1.4 V in 0.05 V
steps plus the D5 list); Brews 0.22705 at 2 phi_F,
0.21865 at 3 V (frozen 0.22700 / 0.21558); full AC = D5 `mos_cv` C_lf and C_hf to 3e-10; DEVSIM MOS AC parity 1.1e-9
(depletion/accumulation, all f) and 5e-7 (inversion, 1 MHz); Berman-Kerr measured 0.50 % of C_ox max after one
flatband shift (-0.352 V), C_min 36.07 pF vs 36.2-36.6; blind N_D 4.59e15 vs printed 4.60e15; C-16 diode G > 0 at all
f and G(1 MHz) = (wC)^2 R_series to 0.3 % (DEVSIM's contact-edge read is 4-16 % low). Diffusion admittance (T4,
the gate on the j w terms of the continuity rows): long-base p+-n diode at 0.6 V follows G_0 sqrt(1 + j w tau)
(Pierret 1996 eq. 7.28, pierret1996_partial p86 page image read) to -0.6 % for w tau 0.1-100.

## SPEC targets that need a note (evidence)
1. `test_ac_low_frequency_limit`: "dQ/dV" must be the charge through the top contact INCLUDING the Gauss charge on the
   contact edge (q sum_free V p + eps E_0). Hole charge alone is off by 1.75e-3 at 0 V on this 0.1 um diode (the
   field at the contact edge moves with V). With the full charge: 1.5e-7.
2. `test_c16_capacitance`: 2.0876e-7 / 1.4375e-7 are DEVSIM's values on its own 1 nm mesh; the mesh-converged
   values are the formula's 2.08724e-7 / 1.43736e-7 (own refinement 253 -> 1567 nodes). The test therefore runs on
   DEVSIM's node set (rule in `devsim_1d_nodes`, node-for-node 9e-16 cm). DEVSIM's `step(0) = 1`, so in the C-16 script
   (`Donors = ND*(1-step(Lp-x))`) the junction node is p-type, not compensated (it is compensated in ssac_diode.py,
   which uses `step(x - xj)`). With a compensated node the C-16 C differs by 1.7e-4.
3. `test_raw_rows_fail_in_inversion`: on the F12 mesh the raw rows (with the exact quasi-Fermi d psi cancellation)
   give the right LF; what fails is the transition: C stays at LF (0.9395 C_ox) at 1 Hz instead of Brews 0.2187.
   That is cv-report finding 2's "transition 100x too fast", here even worse. The test asserts that.

4. cv-report gate T3 "AC at 10 Hz = Brews within 1e-5 at every V_G": fails near the onset of inversion, where the
   transition is not finished at 10 Hz (7.4e-5 at 1.00 V, 9.1e-5 at 1.05 V, 3.0e-5 at 1.10 V on F12; d2-poisson found
   it, same digits here). Gate now: 100 kHz = Brews within 1e-8 everywhere, 10 Hz only at V_G >= 1.2 V. Proposed
   chapter wording: "AC at 1e-8 Hz = C_lf within 1e-5 and at 100 kHz = C_hf(Brews) within 1e-8, at every V_G".

## For other agents
- d4-parity: `devsim_1d_nodes` in tests/test_ac.py reproduces DEVSIM create_1d_mesh node sets (r = 1 + (ps_b -
  ps_a)/(L - ps_b), stop when x + h >= b, last cell is the remainder). Move it into `devsim_mesh.py` if useful.
- d5-mos: `mos_ac_cv` agrees with `mos_cv` to 3e-10 (LF and Brews); Berman-Kerr gate with the AC at 100 kHz is in
  test_ac.py (`test_berman_kerr_ac`, `test_berman_kerr_blind_doping`, marker measured).

## Not done / next version
- Border traps, conductance-method fits to measured data (N&G 1967 not digitised), 2D AC and three-terminal reciprocity, Schottky contacts in AC (refused).
