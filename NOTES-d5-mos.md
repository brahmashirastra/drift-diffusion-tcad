# NOTES d5-mos (D5 MOS C-V, oxide charge and traps, contact building blocks)

## Ready to merge (10:08 UTC)
- `mos/analytic.py`: `MOSStack`, `closed_forms` (ch04 Table dd-mos), exact charge-integral curve (`surface_charge`,
  `surface_capacitance`, `gate_voltage` with Q_f, mobile ions, equilibrium traps, `lf_capacitance`, `lf_curve`,
  `psi_s_of_vg`, `lf_minimum`), `delta_depletion_hf` (analytic check only).
- `mos/quasi_static.py`: `MOSCapacitor1D` (equilibrium Poisson-Boltzmann, gate psi = V_G - phi_ms + psi_bulk,
  interface node with sheets and traps, log damping), exact linear-response C for `lf`, `brews` (HF default, bordered
  solve) and `frozen`; `mos_cv(stack, sweep, consts, options=None, **kw) -> CVResult`; `threshold_voltage`;
  `lf_minimum_numeric`; `mos_mesh` refuses a first Si cell > 0.1 nm.
- `mos/oxide_charge.py`: units-checked inputs (`sheet_density`, `dit_density`), `TrapSpectrum` (neutral level at E_i),
  shapes const / U / Gaussian (+-4 s) / Pb0, `trap_charge` with derivative, recipe defaults (`qf_from_recipe`,
  `dit_default`; Q_f 1e10 default, 3e11 high).
- `physics/contacts.py`: blocks A/B/C as pure functions: `ohmic_values` (stable form), `gate_potential`,
  `phi_ms_from_workfunction`, `schottky_equilibrium` (A** 110/30, barrier required, Genius-form `dphi`),
  `image_force_lowering` (clamped, off unless the caller passes dphi), `robin_flux`, `schottky_fluxes`, `surface_srh`,
  `CircuitDrive` rows, `damp_contact_voltage`. d3's `dd.contacts` can call these for Schottky / SRV / drives.
- Fixture `tests/data/devsim/g5_mos_lf.json` (DEVSIM node set 455 nodes + golden g5 columns, both modes), made by
  `scripts/make_g5_fixture.py`.

## SPEC rows passing
test_mos_closed_forms, test_mos_closed_forms_parity, test_flatband, test_lf_curve, test_lf_minimum, test_hf_cmin
(frozen rows and Brews rows per verify list D1), test_vt_numeric (2e-5 V from analytic), test_qf_shift,
test_mos_devsim_lf_parity (+ full 101-point curve on DEVSIM's own nodes, both modes: median 5e-8, max 1.8e-5 = DEVSIM's
1 mV finite-difference error), test_qf_shift_every_psi, test_dit_uniform, test_dit_quadrature (see below),
test_mobile_ion_centroid, test_charge_units_refused, test_ohmic_contact_values, test_ohmic_contact_equilibrium.
Extra: LF vs exact integral at own psi_s (4e-5), T10 vs golden extrapolated curve (4e-5 on a finer mesh), Gauss
balance, n-type mirror (1e-10), closed forms vs SymPy/mpmath derivation (1e-12).

## SPEC targets that look wrong (evidence)
1. `test_dit_uniform` "-193.2 mV at psi_s = 0 / +193.4 at 2 phi_F": these are DEVSIM-run numbers with parity constants.
   Parity mode, 20 levels: +193.38 mV (passes as T2 "193.4"); the -193.2 is DEVSIM's own sweep column. In codata2022
   mode the exact Fermi integral (closed form, `_exact_uniform_qit` in the test) gives -/+193.286 mV; the linear formula
   q D psi/C_ox gives 193.335 (it ignores the Fermi tail at the band edges, -0.05 mV). Tested: 20 levels within 0.1 mV
   of the exact integral.
2. `test_dit_quadrature` "4 levels off by > 10 mV": true only for some level placements (DEVSIM run). Midpoint levels
   over the gap are off by 2.6 mV with 4 levels, 0.002 mV with 20. Tested as "20 levels within 0.1 mV, 4 levels > 10x
   worse and > 1 mV".
3. `test_contact_minority_stable` (D0 row, lead's): quoted 100, 1e4, 1e5 are n_i^2/|N|; the exact minority differs by
   n_i^2/N^2 = 1e-10 at -1e15, so a 1e-14 tolerance against the quoted numbers cannot pass for -1e15. My contacts test
   checks the exact 50-digit value at 1e-14 and the quoted ones at 2e-10.
4. `test_mos_devsim_lf_parity` says "456-node mesh": the golden base node set has 455 nodes (both ends included).

## Not done yet / next
- End-to-end Schottky I-V (Sze-Ng eq. 82, 1 %), surface recombination (1 %), current-driven inverse test: need d3's
  coupled solver to call `physics.contacts`. Next round.
- Berman-Kerr measured gate (BOARD unowned): next.
