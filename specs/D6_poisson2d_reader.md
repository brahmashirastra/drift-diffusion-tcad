# Spec D6: poisson2d reader

Status: draft from the research build guide (research/1219/guides/D6.md, 2026-12-19), copied here so that the repository is self-contained. Where the guide and the corrections below differ, the corrections take precedence (research/1219/verify-report.md, "The one list").

Milestone: D6 (v1.0)

## Corrections that override the guide text
- A9: arithmetic (area-weighted half-face) permittivity at Si/SiO2; lateral two-gate test order 2 only away from gate edges, >= 0.9 at the gap centre.
- G2: reader refuses a newer minor schema version; dispatch on `dimension`.
- G4: refuse jittered or obtuse meshes; refine then remap; check x_j.

## Test rows (from tests/SPEC.md; test names there are the contract)

| test | inputs | expected | source | tol | runtime |
|---|---|---|---|---|---|
| `test_2d_equals_1d` | y-uniform 1e16/1e17, 269 x 11 nodes | max \|psi2D - psi1D\| <= 1e-12 V (measured 7.8e-15) | D6-01 | T6 (1e-12 V) | fast |
| `test_mms_poisson2d_interface` | eps 11.7 / 3.9 jump on nodes, lateral flux along interface, n = 16, 32, 64 | LS order >= 1.9 with area-weighted face rule (2.001) | `mms_poisson2d_interface.out` | T7 | fast (0.35 s) |
| `test_harmonic_rule_rejected` | same, harmonic mean | order about 1.06: the test asserts the code does not use it (fails the 1.9 gate) | same; referee fix 9 | T8 | fast |
| `test_parallel_dielectric` | SiO2 3.9 under Si 11.7, 1 V across x, 2-32 rows per layer | C = 1.380600e-12 F/cm exact to 1e-12 (harmonic gives -6.25 % to -0.39 %) | D6-04 | T6 (1e-12) | fast |
| `test_gauss_law_2d` | uniform and masked cases | total charge / sum\|rho A\| <= 1e-12 | D6-03 | T6 | fast |
| `test_2d_devsim_parity` | DEVSIM's 2959- and 4355-node meshes | node psi within 1e-10 V (measured 2.9e-11, 3.4e-11) | D6-02 | 1e-10 V | fast (fixture) |
| `test_reader_schema` | process-repo export files (v0.0.1) | refuses missing units, unknown convention, wrong axes; accepts the 4 real files | handoff INTERFACE.md, ch04 tab:dd-struct | T8 | fast |
| `test_reader_dose_round_trip` | implant export | dose before and after remap within 1e-12 (measured 5.6e-15) | D6-05 | T6 | fast |
| `test_reader_oxide_loss_recorded` | boron file with 34 % dose into oxide | reader requires `dose_lost_to_oxide` field; refuses if absent | D6-10 | T8 | fast |
| `test_integration_vbi_from_file` | abrupt junction written to `structure.h5` | V_bi 0.77384 V from the file's own doping; provenance fields survive | ch05 integration gate | T2 | medium |
| `test_integration_devsim_same_mesh` | implant export, 12960 nodes | own vs DEVSIM <= 1e-12 V (measured 2.1e-14) | D6-05 | T6 | medium |

### Mesh rows
| test | inputs | expected | source | tol | runtime |
|---|---|---|---|---|---|
| `test_mesh_check_refuses` | a jittered mesh (0.25 cell) | refused (obtuse triangles, negative couplings) | mesh sec. 7 | T8 | fast |
| `test_mesh_areas` | any accepted mesh | node areas sum to the device area to 1e-12; every coupling > 0 | mesh `check.py` | T6 | fast |
| `test_tensor_vs_triangle_split` | same lines | identical to 1e-12 relative | mesh sec. 7 | T6 | fast |
| `test_2d_devsim_scratch` | uniform 20 nm lines | Q+ 8.434481275119 pC/cm, C 3.0643021231 pF/cm | DEVSIM run (mesh) | 1e-10 rel | fast (fixture) |
| `test_interface_devsim` | 10 nm oxide, gate over the mask edge | gate charge -2.691640586101 pC/cm at 0 V, 13.88295419327 at 1 V | DEVSIM run (mesh sec. 5) | 1e-10 rel | fast (fixture) |
| `test_mesh_convergence_rule` | graded rule beta 0.25, cap 6.25 nm | Q+ within 0.2 %, C within 0.1 % of 8.95 pC/cm / 3.089 pF/cm | mesh summary table | as stated | slow |
| (do not gate) contact charge at an ohmic contact | 40 -> 2.5 nm | -1.03 ... -1.87 pC/cm, not converged; use integrated charge or terminal current instead | mesh pitfall 6 | - | - |

---

## Build guide (verbatim, process notes removed)

**In one sentence:** a small independent 2D solver written from this guide matches DEVSIM to 2e-14 V on a real
2D implant file produced by the implant repo, so the 2D step is well understood; the plan's "harmonic-mean
permittivity on faces" rule is the wrong one for this mesh (it makes a 1-6 % error that shrinks only slowly with
refinement), and the reader has to cope with "x" meaning depth in 1D files but lateral position in 2D files.

Terms: *tensor mesh* = grid lines in x and y, every rectangle a cell; *box method* = each node owns the four
quarter-cells around it; *remap* = moving doping from the producer's grid onto the solver's grid without changing
the total dose; *Gauss law check* = total charge plus contact charges adds to zero.
Grades as in D4 (read / own calc / text-only).

---

## 1. What D6 delivers

1. `poisson2d.py`: equilibrium Poisson on a rectilinear tensor mesh, materials per cell, Dirichlet contacts,
   Neumann elsewhere, the same Newton and damping as 1D (ch04 sec. dd-poisson "2D equilibrium").
2. `structure.py` reader for `structure.h5` + JSON, schema 1.0 (1D) and 1.1 (2D, written by the implant repo's
   `masked_implant_2d` path), with the checklist of ch04 Table dd-struct.
3. `remap.py` 2D: tensor product of the 1D overlap remap.
4. Integration test (V5): implant export → reader → remap → 2D Poisson → checks.

The field-by-field mapping of what each process repo writes (and what is missing: active vs chemical doping, oxide
charge, gate data, dopant type) is the handoff run's job: `research/1219/handoff-report.md` and its
`handoff/scripts/device_reader.py` (a reader sketch already tested on real v0.0.1 files). This guide does not repeat it.

## 2. Discretised 2D Poisson (box method on a tensor mesh)

Grid x_0..x_{nx−1}, y_0..y_{ny−1}; cell (i, j) = [x_i, x_{i+1}] × [y_j, y_{j+1}] with one material, permittivity
ε_{ij} and a silicon flag s_{ij}. Node (i, j) owns a quarter of each of its (up to) four cells.

    F_{i,j} = Σ_faces G_face (ψ_nbr − ψ_{i,j}) + q (p − n + N)_{i,j} A^Si_{i,j} = 0

- x-face between (i, j) and (i+1, j): G = [ε_{i,j−1} Δy_{j−1}/2 + ε_{i,j} Δy_j/2] / Δx_i (each half-face uses the
  permittivity of the cell it lies in; a missing cell at the boundary contributes 0).
- y-face between (i, j) and (i, j+1): G = [ε_{i−1,j} Δx_{i−1}/2 + ε_{i,j} Δx_i/2] / Δy_j.
- A^Si_{i,j} = Σ of the silicon quarter-cell areas Δx Δy /4 around the node.
- Units: ψ in V, lengths in cm, F in C/cm (per cm of depth into the page).
- Dirichlet contact nodes: ψ = V + U_T asinh(N/2n_i); every other boundary node gets the natural zero-flux condition
  automatically (its missing half-faces contribute nothing).
- Jacobian: the constant matrix of G's plus the diagonal −q(p + n)/U_T · A^Si.

**Why not the harmonic mean.** Material interfaces lie on grid lines (ch04 sec. dd-mesh), so no edge crosses an
interface; an edge *along* an interface has a face that is half in each material, and the right weight is the
half-face sum above (an arithmetic mean weighted by the half-face lengths). The harmonic mean belongs to meshes
where the material changes between two nodes. Own test (`scripts/d6_own_2d.py`, T4): SiO₂ (3.9) under Si (11.7),
1 V across, field parallel to the interface (two capacitors side by side, exact C = 1.380600e-12 F/cm):

| rows per layer | half-face rule | harmonic mean on the interface row |
|---|---|---|
| 2 | exact (0) | −6.25 % |
| 8 | 2e-15 | −1.56 % |
| 32 | 3e-14 | −0.39 % |

The harmonic-mean error falls only as 1/rows (first order). *Proposed ch04 fix: replace "harmonic-mean permittivity
on faces" with "each half-face uses the permittivity of its own cell".* This is also what DEVSIM does: its
element-edge couples are per element and per region; on a tensor mesh split into right triangles the diagonal edges
get zero couple (DEVSIM prints them as about −3e-38, "converted to unsigned"), which reduces exactly to the box
method above (confirmed by the node-by-node agreement in section 5).

## 3. Parameters

Same as 1D Poisson (ch04 Table dd-consts): ε_Si/ε₀ 11.7 (codata) or 11.1 (parity), n_i 1e10 cm⁻³, U_T. The D6 runs
below use parity q, k, ε₀ with ε_Si overridden to 11.7 so the numbers sit next to ch04's 1D benchmark.

## 4. Remap and dose (2D)

- **Read node values as control-volume averages.** For a node-centred mesh, Σ_i c_i V_i equals the trapezoid
  integral Σ_k h_k(c_k + c_{k+1})/2 exactly, which is how the implant repo computes its dose ("trapezoid integral over
  the mesh", sidecar `checks.dose_kind`). So the conservative overlap remap of ch04 conserves the producer's own
  dose number, with no extra rule.
- **2D remap = R_y · C · R_xᵀ**, with R the 1D overlap matrices between control-volume edges (row i of R = overlap
  lengths with source CVs / destination CV length). Donors and acceptors separately (ch04). Own run on a real
  implant export: dose 4.968906032938e10 cm⁻¹ before and after, relative change 5.6e-15 (`scripts/d6_integration.py`).
- **The 2D sidecar's dose is a different quantity.** For 2D files the implant repo writes
  `dose_kind: "maximum over x of the depth integral"` (cm⁻², 9.9378e14 in the run), while a 2D remap conserves the
  double integral (cm⁻¹). The device-side dose check must recompute the producer's quantity from the producer's arrays
  and compare like with like: (a) double integral before vs after remap (expect ≤ 1e-12), (b) the sidecar's
  max-over-x depth dose vs the device's own depth integral of the source arrays (expect the sidecar's 1e-3 tolerance).
  ch04 Table dd-struct "Dose check" does not say this; propose adding it.

## 5. Reference numbers (own calc and DEVSIM 2.13.0)

| Test | Case | Result | Script / file |
|---|---|---|---|
| T1: 1D ≡ 2D | abrupt p-n, N_A 1e16 / N_D 1e17, [−2, 2] µm × [0, 1] µm, 269 × 11 nodes, contacts on the full left and right edges | max_y ψ − min_y ψ ≤ 7e-15 V at every x; max|ψ_2D − ψ_1D| = 7.8e-15 V; V_bi 0.774897 V = U_T ln(N_AN_D/n_i²) (parity U_T) | `d6_own_2d.py` on `d6_devsim_uniform.json` |
| T2: own vs DEVSIM | same, DEVSIM 2D (create_2d_mesh) | max|Δψ| = 2.9e-11 V | same |
| T2: own vs DEVSIM | masked implant, own analytic doping on DEVSIM's 65 × 67 grid | max|Δψ| = 3.4e-11 V, ψ −0.3576 to 0.5364 V | `d6_devsim_2d.py masked`, `d6_own_2d.py` |
| T3: Gauss law | both cases | Σ_contacts(Lψ) − q Σ_noncontact ρA = 1e-25 and 8e-27 C/cm (scale 1e-11) | `d6_own_2d.py` |
| Integration | implant repo export (As, Q 1e15 cm⁻², R_p 0.05 µm, ΔR_p 0.02 µm, placeholder σ_x 0.03 µm, p 1e16 background), remapped to 160 × 81 nodes | Newton 16 iterations, ψ −0.35764 to 0.61392 V; Gauss residual 1.4e-24 C/cm; **own vs DEVSIM on the same mesh and doping: 2.1e-14 V** | `d6_integration.py` → `devsim/runs/d6_integration.log` |

Notes. The 3e-11 V differences in T2 are DEVSIM's stopping point (rel 1e-13 on ψ ≈ 0.5 V); on the integration case
with identical mesh lines the agreement is 2e-14 V. The Gauss sum is an algebraic identity of a correctly assembled
box method (symmetric matrix with zero row sums), so it tests assembly, not physics; keep it because a wrong
half-face weight or an asymmetric boundary breaks it at once.

A far-from-mask column compared with a 1D solve of the same depth doping differs by 1.05 mV (`d6_integration.log`);
that column sits under a contact edge, so it is not an exact test. Keep 1D ≡ 2D on y-uniform doping as the exact one.

## 6. Reader: device-side points (beyond the handoff run)

- **Axis names change meaning** (also handoff run, mismatch M2). 1D files: `/mesh/x` is depth. 2D files (schema 1.1): `/mesh/x` is *lateral*
  (mask edge at x = 0, mask on x < 0) and `/mesh/y` is depth, fields stored as [n_y, n_x] (implant repo
  `export.py:13-15, 67-68`, read). ch01 still describes the structure as 1D ("two-dimensional in a later version",
  ch01_suite.tex:57, read). Default: the device 2D solver adopts the file's axes (x lateral, y depth, arrays [y, x]) so
  no transpose is needed; the 1D solver keeps x = depth. Test: reading a 2D file and taking the column at large
  positive x must give the 1D depth profile.
- **Units.** Files are in µm and cm⁻³ (`units` block); convert once in the adapter (UM = 1e-4 cm).
- **Contacts and materials are not in the file.** The device configuration supplies contact boxes and the oxide;
  the 2D implant file carries no oxide layer data beyond `/layers` zeros with a warning (export.py NO_OXIDE_WARNING,
  read).
- **Dopant type.** The file names species; the device keeps its own species→type table (handoff run, mismatch M3).
- **Activation.** `activation: "assumed_full"` on net doping (handoff run; C-11, C-31).

## 7. Edge cases and pitfalls

- **Initial guess.** Start from ψ₀ = U_T asinh(N/2n_i). DEVSIM from ψ = 0 with `log_damp` crawled at 1 U_T per step
  and failed after 80 iterations on the masked case (log `d6_devsim_masked.log`, first attempt); from ψ₀ it took 17.
- **Model-string precedence in DEVSIM**: `exp(-x^2/...)` is exp(+x²...) (D4 P8); the first masked run produced
  N = 7e105 at 1 µm depth. Any DEVSIM cross-check script must write `exp(-(x*x)/...)`.
- **2D contacts in DEVSIM need a neighbouring region.** A contact on the outer boundary of a lone region is not
  created ("Contact does not exist"); add a thin "Air" background region as the DEVSIM examples do
  (`diode_common.py:81-86`; my `d6_devsim_2d.py`).
- **DEVSIM adds nodes between mesh lines** unless `ps` is at least the gap; to compare node by node, add every line
  with `ps=1.0` (used in `d6_integration.py`, with an assert that no line was added).
- **Mask edge resolution.** The erfc edge (σ_x 0.03 µm) needs ≤ σ_x/5 lateral spacing near x = 0; the integration
  run used 12.5 nm.
- **Interfaces on grid lines** are a precondition for the half-face rule; the reader must refuse (or snap with a
  logged shift) an interface position that does not land on a line (ch04 Table dd-struct "Materials").

## 8. Tests

| Test | Expected | Tolerance |
|---|---|---|
| `test_2d_equals_1d` (y-uniform p-n, any ny) | ψ_2D(x, y) = ψ_1D(x) | 1e-12 V (achieved 8e-15) |
| `test_gauss_2d` | Σ contact flux − q Σ ρA = 0 | 1e-12 of Σ|ρA| (achieved 1e-13 relative or better) |
| `test_half_face_parallel_dielectric` | C = (ε₁H₁ + ε₂H₂)/L exactly | 1e-12 rel on any mesh (harmonic mean fails by 1/rows) |
| `test_remap2d_dose` | double integral unchanged | 1e-12 rel (achieved 5.6e-15) |
| `test_remap2d_identity` | same mesh returns the input | exact |
| `test_reader_axes_2d` | column at max x equals the 1D depth profile used to build the file | 1e-12 rel |
| `test_dose_check_2d` | sidecar max-over-x depth dose vs device's own integral of the source arrays | 1e-3 (producer's tolerance) |
| `test_integration_devsim` (informative, skipped without DEVSIM) | own vs DEVSIM ψ on the same mesh | 1e-10 V (achieved 2e-14) |

## 9. Open questions, each with a default

1. Change "harmonic-mean permittivity on faces" in ch04 (section 2)? **Default: yes.**
2. Device 2D axis convention: follow the file (x lateral, y depth)? **Default: yes.**
3. ch01 schema: add the 2D (1.1) layout the implant repo already writes? **Default: yes, as a ch01 MINOR update;
   the handoff run is the place that drafts it.**
4. 2D dose check definition (section 4)? **Default: the two-part check.**
5. Should the reader accept a 2D file whose solver mesh is coarser than σ_x/5 at the mask edge? **Default: warn,
   do not refuse.**

## 10. Reference code

- DEVSIM 2.13.0: `create_2d_mesh`, `add_2d_mesh_line`, `add_2d_region`, `add_2d_contact`; example
  `examples/diode/diode_common.py:73-110` (Create2DMesh, with air regions), `examples/diode/diode_2d.py`.
- Mine: `scripts/d6_devsim_2d.py` (uniform and masked DEVSIM runs), `scripts/d6_own_2d.py` (independent box-method
  solver, T1-T4), `scripts/d6_integration.py` (implant export → reader → remap → solve → DEVSIM).
- Handoff run reader sketch: `research/1219/handoff/scripts/device_reader.py`.
