# Spec D2: mesh poisson1d

Status: draft from the research build guide (research/1219/guides/D2.md, 2026-12-19), copied here so that the repository is self-contained. Where the guide and the corrections below differ, the corrections take precedence (research/1219/verify-report.md, "The one list").

Milestone: D2 (v1.0)

## Corrections that override the guide text
- A2/B1: order 2 on the potential with cell-averaged junction doping; E_max from Gauss law at order 2 (face field is order 1); exact E_max 45319.534 V/cm.

## Test rows (from tests/SPEC.md; test names there are the contract)

Benchmark: abrupt 1e16/1e17 junction, codata, eps_Si 11.7, n_i 1e10, [-2, 2] um.

| test | inputs | expected | source | tol | runtime |
|---|---|---|---|---|---|
| `test_vbi` | above | psi drop 0.773844 V (= U_T ln(N_A N_D / n_i^2)) | D2-01 | 1e-6 V | fast |
| `test_contact_neutrality` | sinh mesh 1201 | (n - p - C)/C at contacts <= 1e-12 (measured 1.4e-15) | D2-10 | 1e-12 | fast |
| `test_emax_converged` | Gauss-recovered field at the junction, cell-averaged junction doping | 4.5319536e4 V/cm (exact first-integral value 45319.534) | D2-18, verify r2 | T10 (1e-4) | fast |
| `test_emax_vs_depletion` | same | 0.57 % above the V_bi - 2kT/q estimate 4.5063e4; the old "within 2 % of V_bi estimate" fails (2.85 %) | D2-04 | 1 % | fast |
| `test_emax_order` | uniform meshes h 31.25 -> 0.98 nm, junction at a face midpoint | Gauss E(0) order in [1.9, 2.1] (measured 1.96-2.05) | D2-07 | T7 | fast |
| `test_psi_order` | same | max-norm psi order in [1.9, 2.1] (measured 2.00-2.02) | D2-06 | T7 | fast |
| `test_mms_poisson_uniform` | scaled nonlinear Poisson, lambda 0.05, psi = 4 tanh((x-.5)/.1) + .3 sin 3x, N = 80, 160, 320 | least-squares order >= 1.9 (measured 2.000); Newton <= 8 its (5) | `tests/scripts/mms_poisson1d_uniform.out` | T7 | fast (0.08 s) |
| `test_mms_poisson_graded` | smooth sinh grading, and coarse sinh mesh subdivided | LS order over last 3 meshes >= 1.9 (2.004, 2.000) | `mms_poisson1d_graded.out` | T7 | fast |
| `test_mms_poisson_jittered` | nodes jittered +-20 %, seed 1000, 7 levels | LS order over all levels >= 1.8 (2.050; 20 seeds 1.89-2.17). Single pairs scatter 1.18-2.76, so never gate a single pair | same | T7 floor 1.8 | fast |
| `test_mms_quadrature_consistent` | same as uniform, doping integrated exactly but carriers lumped | must not be the code's default; error 10x larger than lumped-both (documents the rule) | same | T8 | fast |
| `test_remap_dose` | Gaussian dose 1e14 on 2, 10, 30 nm producer meshes | dose before = after, relative <= 1e-12 (measured 1e-16) | D2-15 | T6 (1e-12) | fast |
| `test_remap_constant` | constant field coarse -> fine | exact | D2-15 | T6 | fast |
| `test_poisson_devsim_mesh` | codata constants in DEVSIM, 800 sinh nodes | psi drop 0.773843581 V, E_max 4.531922e4; node psi vs fixture <= 1e-12 V | D2-12, D2-20 (DEVSIM run, guides) | T9a | fast (fixture) |

---

## Build guide (verbatim, process notes removed)

**In one sentence:** DEVSIM and an independent prototype agree on the plan's junction to 16 digits in potential and
give exactly the plan's peak field (45,319 V/cm), but the peak field converges at first order, not second, whenever a
mesh node sits on the junction, so the mesh-order test has to measure the potential (or a Gauss-law field) instead,
and the mesh generator should put the junction between two nodes.

Terms: *control volume* = the small cell around each node over which charge is added up (finite volumes). *Face field*
= the field computed from the potential difference across one cell face. *Remap* = moving doping from the process
code's grid to the device grid without losing dose. *Order* = how fast the error falls when the mesh is refined (order 2:
halve the spacing, error falls 4x).

Grades: **own calc** (script in `guides/d03/`, `.out` next to it), **DEVSIM run** (2.13.0 executed here),
**source-read**, **plan**.

---

## 1. What D2 delivers

`mesh/grid1d.py` (sinh-graded node mesh, junction placement rule, material interfaces on nodes), `mesh/remap.py`
(dual-cell overlap remap, donors and acceptors separately), `poisson/equilibrium1d.py` (Newton on psi/U_T with armijo),
`tests/test_remap.py`, `tests/test_pn_equilibrium.py`.

## 2. Discretised equations (final form used by the prototype)

Nodes x_0..x_{N-1}, h_i = x_{i+1} - x_i. Control volume of node i = [x_i - h_{i-1}/2, x_i + h_i/2], split into a left
half (width h_{i-1}/2) and a right half (h_i/2). Unknown u_i = psi_i/U_T at interior nodes; contacts eliminated.

F_i = (eps U_T / q) [ (u_{i+1} - u_i)/h_i - (u_i - u_{i-1})/h_{i-1} ] + n_i^0 V_i (e^{-u_i} - e^{u_i}) + Q_i = 0,

with V_i = (h_{i-1} + h_i)/2, n_i^0 the intrinsic density, and Q_i = integral of C over the control volume:
- **half-cell doping** (default): Q_i = (h_{i-1}/2) C_left-edge + (h_i/2) C_right-edge, each edge's doping from its
  side of a step; at a junction on node i the two halves carry opposite dopings.
- **node doping** (DEVSIM convention): Q_i = V_i C(x_i). Identical to half-cell when no node lies on a step.

Jacobian: tridiagonal, dF_i/du_{i+-1} = eps U_T/(q h), dF_i/du_i = -sum(eps U_T/(q h)) - n_i^0 V_i (e^{u_i} + e^{-u_i}).
Initial guess u = asinh(C_node/2n_i); armijo damping (D1). Reference: `d03/d2_poisson.py` (half-cell),
`d03/dd1d.py` `Diode.poisson_eq` (either convention via `Cnode`). Contacts: u = asinh(C/2n_i) (D0).

Field: face field E_{i+1/2} = -U_T (u_{i+1} - u_i)/h_i. Gauss-law field at node j (junction):
E_j = E_{1/2} + (q/eps) * sum over left cells of trapezoid(rho) (rho/q = p - n + C), `d03/d2_emax_gauss.py`.

## 3. Parameters (benchmark)

N_A = 1e16 (x < 0), N_D = 1e17 (x > 0) cm^-3, [-2, 2] um, 300 K, n_i 1e10, eps_r 11.7 (C-49 open), CODATA constants
(D0 table). Mesh as plan: sinh map x = sinh(k s)/sinh(k) L/2, s = linspace(-1, 1, n), k = asinh(L/2/(h0 n/2)),
h0 = 2e-8 cm (tcad-plan `figures/src/pn1d.py` `graded_mesh`).

## 4. Results

| Quantity | Value | How |
|---|---|---|
| V_bi | 0.773844 V (log form 0.773844) | own calc; plan 0.77384 |
| psi drop, DEVSIM vs prototype, 800 nodes (junction mid-face) | 0.773843581 V both; max node difference 1.1e-16 V (double), 5.6e-17 V (extended) | DEVSIM run `d23_devsim_tau1e-8_*.log` |
| E_max, same mesh | 4.531922e4 V/cm both codes | DEVSIM run; plan 4.5319e4 |
| E_max, 1201 nodes (node on junction), half-cell doping, face field | 4.525003e4 V/cm (-0.15 %) | own calc `d2_poisson.out` |
| Gauss-law E(0), same mesh | 4.532007e4 V/cm | own calc `d2_emax_gauss.out` |
| converged E(0), uniform meshes to h = 0.122 nm | 4.53196e4 V/cm (Gauss, order 2, extrapolated) | own calc |
| Newton iterations from the asinh guess | 8 | own calc; plan 8 |
| charge neutrality at the ends | 4e-16, 1.4e-15 of the doping | own calc |
| depletion estimates | V_bi: 4.6648e4 V/cm, W 0.3318 um; V_bi - 2kT/q: 4.5063e4, W 0.3205 um | own calc; plan |

DEVSIM setup (2.13.0, `d23_devsim_compare.py`): one `add_1d_mesh_line` per prototype node, contacts `left`/`right`,
constants overridden on the module before `SetSiliconParameters` (`sp.q, sp.k, sp.eps_0, sp.eps_si, sp.n_i`),
`NetDoping = ifelse(x < 0, -1e16, 1e17)`, `CreateSiliconPotentialOnly` (charge written with `kahan3`,
`simple_physics.py` line 153), `solve(type="dc", absolute_error=1e-12, relative_error=1e-12)`.

## 5. Pitfalls

- **P1. Peak face field is first order when a node sits on the junction.** Uniform meshes with a node at x = 0,
  half-cell doping (own calc `d2_poisson.out`): face E_max error order 0.84, 0.92, 0.97, 1.02, 1.09 (h 31 nm to
  0.98 nm) while the potential's max error falls at order 2.26, 2.02, 2.01, 2.00, 2.02. Reason: the face next to the
  junction averages a field that falls linearly away from the kink, a bias of q N h/(2 eps) = 541 V/cm (n side) or
  54 V/cm (p side) at h = 0.70 nm. The solver run found the mirror image with node doping (E_max order 2, psi order
  ~1.1-1.6; `solver/proto/d2_order.out`): which quantity is second order depends on the junction-node convention.
- **P2. The plan's mesh "convergence" does not refine the junction.** The sinh family fixes the finest spacing near h0
  for every n (k is computed from h0), so 401/801/1201/1601 nodes keep 0.92-0.64 nm at the junction; the identical
  4.53192e4 values in ch04 are not a refinement study. With half-cell doping the same meshes give 4.5229e4 to 4.5257e4.
- **P3. The plan's E_max gate fails on the plan's own correct value** (referee item 2: 4.5319e4 is 2.85 % below the V_bi
  estimate, outside "within 2 %"). The referee's replacement "reference 4.5319e4 within 1e-4" holds only with the
  junction between nodes or with Gauss recovery; a correct half-cell code with a node on the junction is -0.15 % off.
- **P4. Junction placement fixes both.** With the junction at a face midpoint, node doping = half-cell doping, the
  face at the junction carries the peak field, and DEVSIM and our code agree to 1e-16 V. Default for `grid1d`: snap
  doping steps to face midpoints; refuse a structure file whose step falls on a node unless the user opts in.
- **P5. Remap identity.** On a node mesh the trapezoid dose of node values equals the sum of control-volume averages
  exactly (sum c_i V_i = trapezoid), so "producer dose" is unambiguous if the producer's nodes are treated as
  control-volume averages. Test vector (own calc `d2_remap.out`): Gaussian B, R_p 0.1 um, sigma 0.03 um, 1e14 cm^-2,
  producer h = 2, 10, 30 nm onto a 0.4 um graded target: dose after remap equals producer dose to 1.1e-16 relative;
  identity remap 1.1e-16; constant coarse-to-fine exact. (The handoff run measured 0.0 relative on real structure files,
  `handoff/INTERFACE.md` item 6.) The 4.3e-4 shortfall from 1e14 is the Gaussian's tail cut at x = 0, not the remap.
- **P6. Remap donors and acceptors separately, and keep both.** D3 mobility needs total doping N_D + N_A (referee item
  6), which net doping cannot give back.

## 6. Tests

| Test | Expected | Tolerance | From |
|---|---|---|---|
| `test_vbi` | 0.773844 V vs log form | 1e-6 V | own calc |
| `test_neutral_ends` | (n - p - C)/C at contacts | 1e-12 | own calc 1.4e-15 |
| `test_devsim_equilibrium` (V4, skipped without DEVSIM) | 800-node mesh: psi drop 0.773843581 V, E_max 4.531922e4 | 1e-12 V, 1e-9 rel | DEVSIM run |
| `test_emax_reference` | junction mid-face mesh: 4.5319e4 | 1e-4 rel | DEVSIM run, plan |
| `test_emax_depletion` | vs V_bi - 2kT/q estimate 4.5063e4: +0.57 % | 1 % | referee fix |
| `test_mesh_order_psi` | uniform meshes, node at junction: psi max error order 2 | 1.9-2.1 | own calc |
| `test_mesh_order_gauss_field` | Gauss E(0) order 2 | 1.9-2.1 | own calc |
| `test_dose_conservation` | Gaussian vector above | 1e-12 rel | own calc |
| `test_identity_remap`, `test_coarse_to_fine` | exact | 1e-15 | own calc |

## 7. Open questions (with defaults)

1. Junction-node convention: half-cell doping with steps snapped to face midpoints (default). Alternative: node doping
   (DEVSIM) with E_max from Gauss recovery.
2. Si/SiO2 interface half cell: belongs to D5 (MOS) and D6 (2D, referee item 9: the face that is half Si and half
   oxide needs parallel conductance, not one permittivity).

Scripts: `d03/d2_poisson.py`, `d03/d2_emax_gauss.py`, `d03/d2_remap.py`, `d03/d23_devsim_compare.py`, `d03/dd1d.py`.
