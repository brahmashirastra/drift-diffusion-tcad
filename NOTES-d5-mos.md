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

## Round 2 (10:20 UTC): contacts end to end, ready to merge
- `dd/boundary.py` (new, mine; no edit to d3's files): `BoundaryDDSystem1D(DDSystem1D)` keeps a Robin contact node's
  three unknowns, replaces its Poisson row by the fixed value and adds the surface terms (-S_n (n - n0) on the electron
  row, +S_p (p - p0) on the hole row, at either end; derivation: node balance with Jn(0)/q = v_R (n - n0) leaving at
  the left surface, Jn(L)/q = -v_R (n - n0) at the right). `BoundarySolver(device, consts, models, image_force=False)`
  with `.solve(bias)`; `solve_circuit(solver, contact, CircuitDrive)` and `solve_current_drive(...)` (outer Newton on
  V_c, log-damped, absolute stop in volts, start from a voltage solution).
- Terminal current: Schottky from its surface fluxes; otherwise the minority-current form with the recombination sum
  over interior nodes only (a Robin end node's own R V cancels; derivation in the module docstring).
- Tests `tests/test_contact_drives.py` (renamed 10:30 so it does not clash with d3-diode's test_contacts_dd.py; d3 owns the SPEC rows test_schottky_iv and test_surface_recombination on the main assembly, which uses my physics.contacts blocks): test_boundary_schottky_iv (TED 0.3-0.6 %, DEVSIM 2e-3 on a different mesh; 2e-6 on a
  finer one), test_schottky_image_force (-1 V 0.02 %, +0.2 V 0.97 % against TED with the lowered barrier; same as
  DEVSIM's 1.0 %), test_surface_recombination (0.3-0.6 %, S -> inf = ohmic to 1e-5), test_current_drive_inverse
  (-0.5 V recovered to 2e-16 V; series R Kirchhoff exact; DEVSIM V_c -0.5175753 matched to 1e-7 V; floating 0 V),
  boundary solver = dd.solve_bias_1d for ohmic-only devices (1e-15), Jacobian Taylor test on the Robin rows.
- Finding: the contacts run's DEVSIM Schottky script sets tau 1e-6 with a device-level parameter, but DEVSIM uses the
  region-level 1e-5. Evidence: with tau 1e-5 our currents equal DEVSIM's printed currents to 2e-6 (forward) and 5e-5
  (-1 V); with 1e-6 the reverse current is 4.3 % higher (extra depletion generation 1.5e-8 A/cm^2). No effect on any
  conclusion of the contacts report (its TED comparison excludes recombination); the test uses 1e-5.
- Image force is coded with the bias-only depletion field (the contacts run's "genius" DEVSIM set-up), n-type only;
  a lagged node-field version is not coded (no reference number for it).
- Environment: `h5py` must be installed for test_structure_reader (not mine; 51 failures without it).
- Berman-Kerr measured gate (BOARD unowned): next.

## Round 3 (10:25 UTC)
- Overlap found late (my fault, I had not re-read BOARD): d3-diode put Schottky/SRV into the main assembly (using my
  physics.contacts blocks) and d2-poisson wrote tests/test_mos_measured.py (Berman-Kerr) on my mos_cv. I dropped my own
  Berman-Kerr test (d2's covers the same two gates; mine gave the same numbers: 0.49 % at V_FB -0.354 V, blind N_D 4.59e15)
  and renamed my DD contact tests to tests/test_contact_drives.py. What only my dd/boundary.py adds: image-force
  lowering (Genius form) and circuit drives (current, resistor, floating). Two independent Schottky/SRV codes now agree
  with the same references (d3 also found the DEVSIM tau 1e-5 issue independently).
- Reviewer R4-3 (test_dit_uniform at psi_s = 0, SPEC -193.2 mV): DEVSIM's own printed value there is -193.36 mV
  (traps/scripts/dv_moscap_it.out, NL = 20). Our midpoint levels reproduce DEVSIM's whole table (psi_s 0, 0.2, 0.5,
  0.8 V; 4 and 20 levels) to 0.02-0.07 mV (0.21 mV at one 4-level point, DEVSIM's 50 mV interpolation): new
  test_dit_devsim_table. -193.2 matches no source or formula, so it is not used as a target. The SPEC's "4 levels off
  by > 10 mV" holds at psi_s = 0.2 V (23 mV in DEVSIM and here) and is now tested there.

## Round 4 (10:33 UTC): MOS on any doping profile, process file to V_T
- `mos.quasi_static.capacitor_from_device(device, consts, gate=None, Dit=None)`, `mos_cv_device(device, sweep, ...)`,
  `threshold_voltage_device(device, ...)`: the D5 solver on a structure.Device1D (gate contact on node 0 with phi_ms,
  ohmic body on the last node, SiO2 block, Q_f = device.Qf, optional traps). Works directly on
  `read_structure(...).to_device1d()`.
- Process-to-device chain: implant-repo file chan_B (47.4 nm oxide, boron channel implant) gives V_T 2.547475 V on
  the file's nodes and 2.547528 V on a DEVSIM-like 3 um mesh, vs the handoff run's DEVSIM MOS from the same file
  2.547517 V (1.2e-5 V). Test: tests/test_mos_device.py.
- Two independent Poisson codes (mine and d2's poisson.equilibrium1d) agree to 1e-9 V on a non-uniform profile with Q_f.
- Duplicate recipe tables: io/oxide_charge.py (d9) and mos/oxide_charge.py (mine: qf_from_recipe, dit_default) hold the
  same traps-report table; mine refuses a wet/steam last step, d9's warns and uses the dry rule (the traps report
  allows either). Lead: suggest keeping d9's for the reader and mine for direct use, or I delegate mine to d9's.

## Round 5 (10:38 UTC): one Schottky/SRV implementation
- d3's Schottky/SRV assembly landed on main (it builds on my physics.contacts blocks). I removed my parallel
  BoundaryDDSystem1D; dd/boundary.py is now only a thin driver on d3's system: image-force lowering (Genius form,
  n-type) and circuit drives (current, series resistor, floating). tests/test_contact_drives.py keeps only those rows.

## Round 6 (10:43 UTC)
- test_mos_mesh_convergence_order (T7): C_LF, Brews C_HF and psi_s at order 1.99-2.00 under ratio-2 subdivision.
- test_symmetry_edge (SPEC contacts row, was missing): mirrored n+ p n+ vs the half device with a zero-flux end, 0 V
  difference (d2's equilibrium Poisson; the box method needs no code for an insulating edge).
- BoundarySolver refuses BGN / Fermi-Dirac models (contact n_ie is not passed there; d7's contact_values(ni=...) is
  the place once BGN is on main).
