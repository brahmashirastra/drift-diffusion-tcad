# NOTES d2-poisson (D2: mesh, remap, 1D equilibrium Poisson)

## Ready to merge (branch build/d2-poisson; full suite green locally)
- `mesh/grid1d.py` (appended below lead's Mesh1D, class untouched): `sinh_mesh`, `graded_mesh`, `junction_mesh`,
  `refine`, `jitter`, `node_doping`, plus `lines_for_axis` (doping rule h = min(h_max, beta N/|N'|), cap
  0.25 L_D(N_min), growth <= r_max, forced lines, abrupt steps at face midpoints), `place_lines[_checked]`,
  `sinh_nodes`/`sinh_k` (golden family), `plan_sinh_nodes` (plan F11 family), `cv_edges`, `half_volumes`,
  `check_mesh_1d`, `check_steps_off_nodes`, `cv_integral_doping` (NOT default; T8 doc only), `debye_length`.
- `mesh/remap.py`: `remap_conservative` (INTERFACE name), `remap_1d` (returns dose info), `overlap_matrix`,
  `remap_tensor` (2D, C_new = My C Mx^T; d6-2d can use it as remap_2d), `remap_doping` (donors and acceptors
  separately + junction-depth check), `junction_depths`, `check_junction_depth`.
- `poisson/equilibrium1d.py`: `solve_equilibrium_1d(device, consts, tol, max_iter, psi0, gate_bias)`,
  `poisson_residual(psi, device, consts, phi_n=0, phi_p=0) -> (F, J)`, `gauss_field(result, device, consts, node)`,
  `vbi(device, consts)`, plus `face_field`, `fixed_potentials`, `edge_permittivity`, `solve_box_poisson` (generic
  kernel, used by the MMS tests in scaled units).
- `tests/test_pn_equilibrium.py`, `test_mesh.py`, `test_remap.py`, `test_mms_poisson.py`;
  `tests/data/devsim/g2_pn_equilibrium.json` (62 kB) from `scripts/make_g2_fixture.py` (d4-parity: fold into
  make_devsim_fixtures.py if you like; the test reads only this JSON).
- Lead: please export in `poisson/__init__.py` / top-level `solve_equilibrium` as you planned.

## Contracts worth knowing (for d3, d5, d6)
- `poisson_residual`: F in C/cm^2, one row per node; contact rows are left as the raw box balance (= that contact's
  charge, used by the MOS test for gate charge); the caller removes Dirichlet nodes. J is CSR, F/cm^2 per V.
- Carriers and doping live only in the Si part of a node's volume (`vol_by_material("Si")`); permittivity per edge
  (Si 11.7 / SiO2 3.9 from consts); `device.Qf` (cm^-2) is added at every Si/SiO2 interface node.
- Contacts: ohmic psi = contact_potential(net); gate psi = V_G - phi_ms + psi_bulk (psi_bulk from the first ohmic
  contact; referee fix 1). Schottky refused in D2 (contacts item on BOARD).
- Stopping: max update < tol U_T (default 1e-12) AND max free-node residual <= 1e-12 of the largest flux term.
  Armijo line search; raises ConvergenceError otherwise.
- `node_doping(average=True)`: half-cell rule. On a node that sits on a step it is the half-volume-weighted mean of
  the two sides; everywhere else it is f(x_i) exactly (lumped like the carriers; SPEC rule).
- `gauss_field` rebuilds the left-half doping as C_L = (V_j C_j - V_R C_{j+1})/V_L, exact on a step at the node and
  O(h C') for smooth doping, then E_j = E_{j-1/2} + (q/eps) V_L (p - n + C_L)_j. Measured order 2.0 (test).

## SPEC rows passing
test_vbi, test_contact_neutrality, test_emax_converged (vs exact 45319.534 derived in the test with mpmath, and
on the face-midpoint mesh), test_emax_vs_depletion (+0.57 %), test_emax_order, test_psi_order,
test_mms_poisson_uniform / _graded / _jittered, test_mms_quadrature_consistent, test_remap_dose (2, 10, 30 nm),
test_remap_constant, test_poisson_devsim_mesh (800 nodes, quoted digits). Extra: DEVSIM golden scalars on all five
sinh3 levels (psi drop and psi(0) <= 1e-12 V, E_max 1e-9 rel) and node potentials on M = 10935 and the plan F11 mesh
(node doping) <= 1e-12 V; face field first order at a junction node (P1, T8); Jacobian Taylor check; MOS stack with
gate (flat band exact, gate charge = silicon charge to 1e-10).

## SPEC targets that needed reading (evidence)
1. `test_emax_order` says "junction at a face midpoint" but its measured 1.96-2.05 come from node-on-junction meshes
   (`guides/d03/d2_emax_gauss.py`, linspace(-2, 2, 2^m+1)). Both placements are tested: Gauss field at the junction
   node (order 1.96-2.05) and face field with the junction mid-face (golden family, order 2.00).
2. `test_psi_order` "[1.9, 2.1] (measured 2.00-2.02)" over 31.25 -> 0.98 nm: the coarsest pair is 2.26 in the guide's
   own run (`d2_poisson.out`: 2.26, 2.02, 2.01, 2.00, 2.02); the band is applied from 15.6 nm down and the first pair
   only gated >= 1.9. Same numbers here.
3. `test_poisson_devsim_mesh` "node psi vs fixture <= 1e-12 V" on 800 nodes: no node-psi fixture exists for that mesh
   (only the printed log line). Node-level T9a is done on the golden g2 node sets instead (stronger: 5 levels + F11).
4. Junction-depth check "within one local cell" (mesh-report sec. 7) is loose: its own 40 nm case moved x_j by
   12.5 nm, inside one cell. The check here also refuses a remap that changes the number of junctions. Refining
   first (graded_mesh) is still the real fix.
5. Judgment call (no source): the default cell that brackets an abrupt step in `lines_for_axis` is
   min(h_max, rule spacing just outside the step, 0.25 L_D of the heavier side) = 3.3 nm at 1e16/1e17. The doping
   rule alone sees N/|N'| -> 0 at a step and gives the 10 nm cap elsewhere. Override with `h_step=`.

## Added after the first merge (10:15 UTC)
- `tests/data/devsim/g2_pn_equilibrium_parity.json` + `test_poisson_devsim_golden_parity_mode`: same DEVSIM checks in
  devsim_parity constants (psi drop 0.7748970449 V; node psi <= 1e-12 V on all levels and F11).
- Berman-Kerr measured gate (BOARD item, claimed): `tests/test_mos_measured.py` (marker measured, T11) +
  `tests/data/measured/berman_kerr_1974_fig4_27.csv`. Uses d5's `mos.quasi_static.mos_cv` (Brews HF) and
  `mos.analytic.MOSStack`; skipped until d5 is on main. Run locally on main + build/d5-mos 742be88: 4 pass;
  t_ox from the accumulation point 532.7 A, fitted V_FB -0.353 V, max |dC| 0.48 % of C_ox (gate 3 %), C_min
  36.05 pF (measured 36.2-36.6), bias-corrected blind N_D within 2 % of 4.60e15. Matches the research prototype
  (cv/proto/bk_compare.out: 0.49 %, -0.354 V, 36.05 pF, 4.588e15).

## Added 10:20-10:25 UTC
- `grid1d.profile_mesh(x_src, Nd_src, Na_src, ...)`: device mesh from a tabulated producer profile (doping rule on
  the producer's total doping, log-linear interpolation) = "refine first"; `test_refine_then_remap_1d_chain` runs the
  1D chain producer -> profile_mesh -> remap_doping -> equilibrium (doses 1e-12, x_j within one cell, psi within
  1 mV of the producer-mesh solution at peak, junction and bulk; 1001 producer nodes -> < 400 device nodes).
  d9-handoff may use profile_mesh in `to_device1d` when no mesh is given.
- Berman-Kerr main gate renamed to the SPEC name `test_berman_kerr_cv` (also checks C_min within 3 % of 36.4 pF).
- BOARD item "derivations vs code extensions": `tests/test_derivations_vs_code_ext.py` (23 cases): junction V_bi,
  exact psi drop, exact peak field, psi_j (both modes), depletion estimates; Masetti P/As/B and Caughey-Thomas at
  1e-12 over 1e14-1e21; Canali eq. 2 parameters 250-430 K and velocity; Scharfetter set 3 tau(N) incl. verify-list
  E values; Auger lifetime 1/(C_n N^2). All agree; no package bug found.

## MOS AC cross-check: withdrawn from this branch (10:33 UTC)
d8-cv owns D8 and already has `ac/mos_ac.py` (same file name), so my independent MOS AC and its tests were removed
from build/d2-poisson and parked in /mnt/project-files/device-build/handover/d2-mos-ac/ for d8-cv to fold in.
What they add: the AC result checked against D5's separate quasi-static code (MOSCapacitor1D lf/brews), and a finding
that two independent codes agree on: the cv-report gate "AC at 10 Hz = Brews within 1e-5 at every V_G" fails at the
onset of inversion on the F12 stack (10 Hz vs Brews: 5.0e-6 at 0.9 V, 7.4e-5 at 1.0 V, 9.1e-5 at 1.05 V, 3.0e-5 at
1.1 V, 1.9e-6 at 1.2 V; 1 kHz <= 6e-7 everywhere). d8's test skips 1.0-1.1 V. Also: the research prototype
cv/proto/mos1d_ac.py::jacobian_qf_eq flips the sign of the second node's edge flux in its non-cumulative rows;
harmless there (cumulative electron rows overwrite it, majority rows only pin f_p ~ 0), but not to be copied.

## SPEC D6 test_integration_devsim_same_mesh (10:45 UTC; BOARD item claimed by d2-poisson)
- `tests/test_integration_devsim2d.py` + shared case `tests/integration2d_case.py` + fixture
  `tests/data/devsim/integration2d_same_mesh.json` (274 kB) from `scripts/make_integration2d_fixture.py`.
- Chain: implant-style 2D export (arsenic Gaussian x mask-edge erfc, p 1e16; the implant repo's formulas,
  reimplemented in the case file, no implant-repo import) -> io.write_structure -> io.read_structure ->
  remap_tensor per species onto 81 x 160 (12960 nodes) -> d6's solve_equilibrium_2d. DEVSIM 2.13.0 (extended
  precision, codata constants, 1e-14) on the same nodes and doping.
- Measured: donor dose change 4.4e-16, node psi vs DEVSIM 1.9e-14 V (gate 1e-12 V; prototype 2.1e-14), 8 Newton
  steps, 0.55 s. DEVSIM in double precision cannot reach 1e-14 on this case (convergence failure at 4.6e-13), hence
  extended precision for the fixture (D8 guide P6 says the same for diodes).
- d9-handoff: `Structure.to_device2d` is still NotImplemented; this test does the 2D adapter inline (transpose
  [y, x] -> [x, y], remap_tensor, Device2D). When you wire to_device2d, switch the case to it and keep the gate.

## Cross-code Poisson consistency (10:42 UTC)
- `tests/test_poisson_cross_codes.py` (16 cases): D2 `solve_equilibrium_1d` with a gate vs D5 `MOSCapacitor1D` on D5's
  mesh at 5 gate voltages x 3 stacks (p and n, Q_f 0/3e11/1e10, phi_ms 0/-0.9/0.2): |dpsi| <= 1e-10 V and gate charge
  1e-9 relative; D2 vs D3 `equilibrium_state` and the full DD solve at 0 V on the golden sinh3 mesh: <= 1e-12 V. All
  agree: gate boundary, sheet charge, contact values and doping lumping are consistent across the three codes.
- Contract made explicit in `poisson_residual`: a contact row equals minus that contact's charge (gate: F[0] = -Q_G).

## SPEC D3c test_symmetry_edge (10:52 UTC; claimed on BOARD)
- `tests/test_symmetry_edge.py` (3 cases, 2 s): mirrored device vs half device with an insulating symmetry edge, in
  1D equilibrium Poisson, 2D equilibrium Poisson and 2D drift-diffusion at 0.5 V: psi 1.1e-16 V, n 7.8e-16 relative,
  full-device currents = 2 x half to the last digit. No code needed (box method: a missing face adds nothing).
