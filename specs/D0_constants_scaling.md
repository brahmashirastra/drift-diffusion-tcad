# Spec D0: constants scaling

Status: draft from the research build guide (research/1219/guides/D0.md, 2026-12-19), copied here so that the repository is self-contained. Where the guide and the corrections below differ, the corrections take precedence (research/1219/verify-report.md, "The one list").

Milestone: D0 (v1.0)

## Corrections that override the guide text
- B3: eliminate fixed (Dirichlet) nodes from the unknowns before any condition-number test.
- B7: ohmic contact majority from the square root, minority = n_i^2 / majority.
- Reviewer R1-1: test_contact_minority_stable expects the exact values 9999.99999999 (C=-1e16) and 99999.99999 (C=-1e15), not 1e4 / 1e5.

## Test rows (from tests/SPEC.md; test names there are the contract)

| test | inputs | expected | source | tol | runtime |
|---|---|---|---|---|---|
| `test_codata_constants` | mode codata2022 | q 1.602176634e-19 C, k 1.380649e-23 J/K, eps0 8.8541878188e-14 F/cm | registry (VERIFIED), D0-14 | T1 | fast |
| `test_parity_constants` | mode devsim_parity | q 1.6e-19, k 1.3806503e-23, eps0 8.85e-14, eps_Si 11.1, eps_ox 3.9, n_i 1.0e10, mu 400/200, tau 1e-5 | DEVSIM 2.13.0 simple_physics.py:34-44 (source-read), D0-13 | T1 | fast |
| `test_thermal_voltage` | 300 K | codata 0.025852000 V (to 1e-9 V); parity 0.025887193125 V (to 1e-15) | D0-01, D0-02; DEVSIM `V_t` in fixture JSON | T6 | fast |
| `test_mode_mismatch_refused` | parity fixture, codata run | raises | conflict 12 | T8 | fast |
| `test_ni_lock` | default | n_i = 1.0e10 cm-3, source string printed | C-19 lock | T1 | fast |
| `test_ni_bundle_rejects_mix` | Sze Nc 2.8e19, Nv 2.65e19, Eg 1.12 eV | computed 1.066e10 vs printed 9.65e9 (+10.4 %) -> provenance checker refuses the mixed set | D0-16 (read + own calc) | T8 | fast |
| `test_contact_potential_asinh` | C = 1e14, 1e16, 1e18; n_i 1e10, codata | 0.238105717587847, 0.357158575994016, 0.476211434658654 V | D0-06 | T6 (1e-14 rel) | fast |
| `test_contact_minority_stable` | N = -1e18, -1e16, -1e15 | n = 100, 1e4, 1e5 cm-3 (naive n_i^2/N route gives 128 at 1e18) | D0-12 | T6 (1e-14) | fast |
| `test_scaling_round_trip` | random psi, n, p over 16 decades | scale then unscale returns input | identity | T6 (1e-15) | fast |
| `test_scaled_span` | 1e18/1e18, n_i 1e10 | 16.00 decades in both scalings | D0-11 | 0.01 decade | fast |
| `test_psi_block_condition_ratio` | 1e18/1e18, F11 mesh h0 2e-8 cm, Dirichlet eliminated | cond ratio physical / scaled = 1 within 1e-8 (measured 0.999999999929) | D0-08 | T6 (1e-8) | fast |

---

## Build guide (verbatim, process notes removed)

**In one sentence:** the constants and scaling numbers in the plan are right, but the test that says "scaling does not
change the condition number" only holds if the boundary rows of the matrix are scaled the same way as the rest; a code
that writes them as plain 1s (the common habit) gets a 7.9x difference and fails the test, so the spec must say how
boundary rows are written.

Terms: *constants mode* = which set of physical constants the run uses (exact CODATA values, or DEVSIM's rounded ones
so that a comparison with DEVSIM differs only by numerics). *Scaling* = dividing every quantity by a reference size so
the solver works with numbers near 1. *Condition number* = how much a linear solve can amplify rounding errors.
*Dirichlet row* = the matrix row for a node whose value is fixed (a contact).

Grades: **source-read** (DEVSIM 2.13.0 file opened here, line given), **own calc** (script in `guides/d03/`, output
file next to it), **plan** (number taken from tcad-plan vol1 ch04, not redone), **registry** (tcad-plan
`constants/constants.csv` status as printed by `tools/const.py`).

---

## 1. What D0 delivers

| File (ch04 Fig. tree) | Content |
|---|---|
| `constants.py` | two frozen modes `codata2022`, `devsim_parity` (table in sec. 3); a `Constants` dataclass carried into every result's provenance |
| `materials.py` | typed registry: eps_r(Si), eps_r(SiO2), E_g, chi, n_i with source id and status; refuses a value without a status |
| `scaling.py` | `Scale(L, U_T, C0, mu0)` with `scale()/unscale()`; `local_poisson_rescale` option (measured, not assumed) |
| `pyproject.toml`, `specs/00_scope.md`, `specs/01_units_scaling.md` | per ch04 sec. Package tree and ch06 spec-first rule |
| `tests/test_constants.py`, `tests/test_scaling.py` | sec. 7 below |

Units inside the solver: cm, V, s, cm^-3, cm^2/(V s), A/cm^2 (1D). SI only in an I/O adapter (ch04 Unit zone).

## 2. Governing relations

- Thermal voltage U_T = k_B T / q.
- Equilibrium densities (Boltzmann, no BGN): n = n_i exp(psi/U_T), p = n_i exp(-psi/U_T); psi is measured from the
  intrinsic level.
- Charge-neutral contact potential: psi_c = U_T asinh(C / (2 n_i)), C = N_D - N_A at the contact.
- Charge-neutral contact densities, stable form (use this, never the textbook one for the minority carrier):
  s = sqrt(C^2 + 4 n_i^2); if C > 0: n = (C + s)/2, p = 2 n_i^2/(C + s); if C < 0: p = (s - C)/2, n = 2 n_i^2/(s - C).
- Markowich scaling (ch04 eq. dd-poisson-scaled; Markowich 1986 eq. 2.4.9, 2.4.14, 2.4.16): x = L x^, psi = U_T psi^,
  (n, p, C) = C0 (n^, p^, C^), C0 = max|C|:
  lambda^2 Lap(psi^) = n^ - p^ - C^, lambda^2 = eps U_T / (q C0 L^2), delta^2 = n_i / C0;
  contact: n^ = (C^ + sqrt(C^2 + 4 delta^4))/2, p^ = delta^4 / n^ (eq. 2.4.17).

## 3. Parameters

| Quantity | codata2022 | devsim_parity | Status / where read |
|---|---|---|---|
| q (C) | 1.602176634e-19 (exact) | 1.6e-19 | registry `fund.q.C` verified-image; DEVSIM source-read `simple_physics.py` line 34 |
| k_B (J/K) | 1.380649e-23 (exact) | 1.3806503e-23 | `fund.k.J_K` verified-image; DEVSIM line 35 |
| eps_0 (F/cm) | 8.8541878188e-14 | 8.85e-14 | `fund.eps0.F_cm` verified-image; DEVSIM line 36 (its comment says F/cm^2; it is F/cm) |
| eps_r Si | 11.7 | 11.1 | `mat.eps_r.si.textbook` UNVERIFIED (open choice C-49, 11.7 vs 11.9, is the maintainer's); DEVSIM line 38 |
| eps_r SiO2 | 3.9 | 3.9 | `mat.eps_r.sio2.sze` verified-image; DEVSIM line 39 |
| n_i (cm^-3) | 1.0e10 locked (9.65e9 selectable only as a bundle, C-19) | 1.0e10 | `mat.ni.300K.lock` unverified, backed by `mat.ni.300K.sproul1991` verified-image; DEVSIM line 41 |
| mu_n, mu_p (cm^2/Vs) | model | 400, 200 | DEVSIM lines 43-44 |
| tau_n = tau_p (s) | input | 1e-5 (default), 1e-8 in `diode_1d.py` | DEVSIM lines 140-141; diode_1d per D4 guide |
| n1 = p1 | n_i | n_i | DEVSIM lines 138-139 |
| U_T at 300 K (V) | 0.025852000 | 0.025887193 (+0.136 %) | own calc `d0_constants_scaling.out`; DEVSIM computes `V_t = k*T/q` at line 134 |

DEVSIM 2.13.0 pip wheel, sha256 `ef98f3ac2d701272e5f779c5f4ae45be3827f3343d1aabea790ac1fe7a4c26c3`;
`simple_physics.py` sha256 `c1f66b11...4990f`, line numbers unchanged from 2.11.2 (2026-12-11 device report). The 10
registry rows that cite `devsim_simple_physics` and are `unverified` can be marked source-read (proposal; constants.csv
was not edited).

Sensitivity numbers the tests can use (own calc `d0_constants_scaling.out`):
- V_bi (1e16/1e17) = 0.773844 V (codata) vs 0.774897 V (devsim), +1.053 mV; with n_i 9.65e9: 0.775686 V.
- V_bi (1e18/1e18) = 0.952423 V vs 0.953719 V, +1.297 mV.
- D2 benchmark scale: lambda^2 = 1.0447e-5 (lambda 3.23e-3), delta^2 = 1e-7 (L = 4 um, C0 = 1e17, eps 11.7).

## 4. Boundary conditions

Ohmic contacts: psi = psi_c + V_applied, n and p from the stable charge-neutral form above. Gate contacts are D5 (note
the referee correction there: psi_gate = V_G - phi_ms + psi_bulk, `referee-report.md` item 1).

## 5. Reference implementations

- DEVSIM `simple_physics.py` (2.13.0): constants lines 31-44; `SetSiliconParameters` lines 122-141; contact potential
  lines 211-213 picks the majority carrier with `ifelse(NetDoping > 0, -V_t*log(n/n_i), V_t*log(p/n_i))`; contact
  minority density lines 339-343 is `n_i^2/majority`, i.e. the stable form. DEVSIM adds `1e-10` cm^-3 to both contact
  densities (lines 31-32); this changes nothing measurable but must be copied in `devsim_parity` mode if a parity test
  compares contact densities to 1e-15 relative.
- Plan scripts (tcad-plan `figures/src/`): `devconst.py` (constants), `G9_scaling_range.py` (condition numbers).

## 6. Pitfalls (each shown by a number)

- **P1. Boundary rows decide the conditioning test.** Same matrix as G9 (1e18/1e18 diode, 201 nodes, L = 2 um,
  h0 = 1e-7), own calc `d0_dirichlet_rows.out`:

  | Dirichlet row written as | cond, De Mari scaling | cond, Markowich | ratio |
  |---|---|---|---|
  | lambda^2/h~ (the G9 choice) | 146.095 | 146.095 | 1 |
  | the interior diagonal's size | 146.678 | 146.678 | 1 |
  | plain 1 | 75104.9 | 9517.28 | 0.127 |

  So "global scaling does not change conditioning" (ch04 Scaling) is true only when the fixed-node rows scale with the
  equations, or when fixed nodes are removed from the unknowns. With plain-1 rows, global scaling does change the
  condition number, by 7.9x here. Default: **eliminate Dirichlet nodes from the unknown vector** (the D2/D3 prototypes
  here do this); the test then compares interior blocks and the 1 +- 1e-8 ratio holds (own calc gives
  0.999999999929 on the full physical/scaled pair, `d0_constants_scaling.out`).
- **P2. The 146.09 figure is mesh- and row-specific.** With unit Dirichlet rows and the F11-style mesh (h0 = 2e-8) the
  same diode's physical-units matrix has cond 2.3e7; after 20 Ruiz sweeps it is 966 (`d0_constants_scaling.out`). Never
  assert an absolute condition number; assert ratios.
- **P3. The local rescale (Markowich eq. 4.8.2) does nothing on this matrix.** Dividing interior rows by
  sqrt(C^2 + 4 n_i^2)/C0 leaves cond at 2.3157e7 for the 1e18/1e18 case because |C| is the same on both sides
  (`d0_constants_scaling.out`). First measurement for `test_local_rescale_effect`: ratio 1.0000 on a symmetric junction;
  measure again on 1e16/1e17 before claiming any effect.
- **P4. Minority density at a contact by the textbook formula is wrong in float64.** n = (C + sqrt(C^2+4 n_i^2))/2 at
  C = -1e18 gives 128 instead of 100 cm^-3 (+28 %); the stable form gives 100 exactly (`d0_constants_scaling.out`).
  This error enters the diode current directly, because the minority density at the contact sets the boundary of the
  diffusion profile.
- **P5. asinh vs log contact potential.** Equal to 2.6e-10 V at C = 1e14 and below 1e-13 V at C >= 1e16
  (`d0_constants_scaling.out`); use asinh (exact near intrinsic doping), never mix forms between equilibrium and bias.
- **P6. Constants parity is all or nothing.** The 0.136 % in U_T is 1.05 mV of V_bi and about 4 % in a diode current at
  0.5 V (exp(0.5/U_T) ratio); a parity run with one constant left in codata mode cannot pass any 1e-6 gate.

## 7. Tests (with expected numbers)

| Test | Expected | Tolerance | Number from |
|---|---|---|---|
| `test_constants_modes` | U_T 0.025852000 (codata), 0.025887193 (devsim) at 300 K | 1e-9 V | own calc |
| `test_devsim_values` | q, k, eps_0, eps_si, eps_ox, n_i, mu_n, mu_p, tau equal DEVSIM 2.13.0 lines 34-44, 140-141 | exact | source-read |
| `test_vbi_mode_shift` | 1e16/1e17: 0.773844 vs 0.774897 V | 1e-6 V | own calc |
| `test_scale_roundtrip` | `unscale(scale(v)) == v` | exact (bitwise if scale factors are powers of 2, else 1 ulp) | design |
| `test_psi_block_cond_invariant` | interior psi-block, Dirichlet nodes eliminated, De Mari vs Markowich: ratio 1 | 1e-8 | own calc; fails with unit Dirichlet rows (P1) |
| `test_carrier_span` | scaled n, p span 16.00 decades in both conventions (1e18/1e18) | 0.01 decade | own calc and plan |
| `test_contact_minority_stable` | n(C = -1e18) = 100 cm^-3 | 1e-14 relative | own calc |
| `test_local_rescale_effect` | record cond with/without; symmetric diode ratio 1.0000 | record only | own calc |

## 8. Open questions (each with a default)

1. Dirichlet treatment: eliminate fixed nodes (default) or keep scaled rows. Default chosen because it makes P1 moot and
   the matrix smaller.
2. eps_r Si: 11.7 default in codata mode until the maintainer settles C-49 (open choice, not decided here).
3. n_i: 1.0e10 lock, 9.65e9 only as the Fermi-Dirac + BGN + Klaassen bundle (2026-12-11 device report F2; referee item 8).

Nothing else in D0 needs new research: the constants table, the 16-decade span and the "no global conditioning gain"
argument stand (also checked by the referee run); P1 is the only change to the test text.

Scripts: `d03/d0_constants_scaling.py`, `d03/d0_dirichlet_rows.py` (outputs `.out` next to them).
