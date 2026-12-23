# Spec D3: drift diffusion1d

Status: draft from the research build guide (research/1219/guides/D3.md, 2026-12-19), copied here so that the repository is self-contained. Where the guide and the corrections below differ, the corrections take precedence (research/1219/verify-report.md, "The one list").

Milestone: D3 (v1.0)

## Corrections that override the guide text
- A3: SRH ideality gate = peak 1.833 (109.1 mV/dec) within 1 % on a 4 um diode, junction mid-device.
- A6: mobility from total doping N_D + N_A; charge from net doping.
- B2: stopping gate 1e-12 of the largest single flux term J0.
- B4: per-node density scaling in Newton (1e-10 update reachable).
- B5: terminal current = minority fluxes at the contacts + q * integral of R.
- E5: SRH lifetimes at 1e18: tau_n 2.785e-6 s, tau_p 2.482e-7 s.

## Test rows (from tests/SPEC.md; test names there are the contract)

Diode for slopes: 1e16/1e17, 4 um long (2 um each side), mu 400/200, codata unless stated.

| test | inputs | expected | source | tol | runtime |
|---|---|---|---|---|---|
| `test_ct_mobility` | Caughey-Thomas, total doping | 1e15: e 1280.4, h 476.6; 1e18: e 248.3, h 96.5 cm2/Vs | D3-15 (registry VERIFIED) | T2 | fast |
| `test_masetti_mobility` | Masetti Table I, total doping | B at 1e18 160.31; As 283.78; P 276.96; full table 1e15-1e20 in D7-01 | D3-16, D7-01 | T2 | fast |
| `test_masetti_cs_effect` | As, Cs 3.43e20 vs 3.34e20, 1e14-1e21 | max difference 1.86 % at 5.25e20 | D3-17 | <= 1.9 % | fast |
| `test_mobility_uses_total_doping` | N_A 1e18, N_D 5e17 | holes Masetti 137.5 (total) not 206.2 (net); N_A 1e18, N_D 9.9e17: 123.6 not 424.9 | D3-19, referee fix 6 | T2 | fast |
| `test_mobility_zero_doping` | N = 0 and 1e10 | finite; 470.50 (holes), 1416.98 (As) at 1e10 | D3-18 | T2 | fast |
| `test_srh_zero_at_equilibrium` | np = n_i^2, any n | R = 0 | identity | T6 (1e-15 of n/tau) | fast |
| `test_auger_coefficients` | Dziewior | Cn 2.8e-31, Cp 9.9e-32 cm6/s; tau_A = 3.571e-6 s at 1e18 | D3-21 | T1, T2 | fast |
| `test_sg_equilibrium_zero_flux` | random psi, n = n_i exp(psi/U_T) | flux = 0 to 1e-15 of the largest term | identity | T6 | fast |
| `test_mms_sg_strong_field` | tanh psi, A = 20 (40 U_T), N = 160, 320, 640 | LS order >= 1.9 (measured 2.15) | `mms_sg_continuity1d.out` | T7 | fast |
| `test_mms_sg_uniform_field` | uniform field, only meshes with <= 1 U_T drop per cell | LS order >= 1.9; documents that coarser meshes look first order (1.05 at 60 U_T per cell) | same | T7 | fast |
| `test_mms_sg_minority_precision` | n = exp(psi - phi), A = 20, error / peak n and relative error in the code's own variables | order >= 1.9 for both. Fails in plain n variables (order -2.9): this is the test that forces scaled or Slotboom variables | same | T7 | fast |
| `test_mms_coupled_dd` | psi, n, p manufactured, SRH, N = 80, 160, 320 | LS order >= 1.9 for each variable (measured 2.000-2.010); Newton <= 6 its (3-4) | `mms_coupled_dd1d.out`; independently solver D3-38 | T7 | fast (0.19 s) |
| `test_current_conservation` | 0.5 V | face currents equal to 1e-10 relative | D3-13 | T6 (1e-10) | fast |
| `test_stopping_residual` | converged at 0, 0.1, 0.3, 0.5 V | max node residual / J0 <= 1e-12 (measured 1.1e-15 to 5.4e-15; J0 = largest single SG term). The plan's gate (iii) at 1e-10 measures 1.6 at 0 V and cannot pass | D3-31, D3-32 | as stated | fast |
| `test_zero_bias_current` | 0 V, minority-flux current | \|J\| <= 1e-18 A/cm2 (measured 8e-22) | D3-12, D3-36 | as stated | fast |
| `test_newton_tolerance_reachable` | B1-type diode 0-0.5 V | relative update reaches 1e-10 (needs per-node density column scaling; rows-only stalls at 1e-9) | D3-37 | T8 | fast |
| `test_ideality_srh_off` | tau 1e30, local slope by centred difference on a 0.02 V grid | n_local within 2 % of 1 from 0.2 to 0.5 V (59.526 mV/dec; measured 0.986-1.004) | D3-02, D3-04 (DEVSIM 59.78-59.90 at parity) | 2 % | medium |
| `test_ideality_srh_peak` | tau 1e-8, same estimator, 4 um | peak slope 109.1 mV/dec within 1 % (DEVSIM 109.15 at 0.18 V; proto 109.1). Old "119 within 2 %" is unreachable (depletion recombination gives n about 1.9 at most) | D3-05, D3-35 | 1 % | medium |
| `test_ideality_length_matters` | tau 1e-8, 0.3 um | peak slope below 100 (DEVSIM 77.3) - documents that the 4 um length is part of the gate | D3-35 | T8 | medium |
| `test_dd_current_regression` | tau 1e-8, codata-in-DEVSIM mesh, 0.1-0.8 V | 1.3879754395e-06 ... 4.2541820783e+02 A/cm2 | D3-10 (DEVSIM extended = prototype to 1.4e-10) | T9a (1e-9) | fast (fixture) |

### Contacts rows
**Contacts (D3 ohmic; Schottky and surface recombination are beyond v1.0, listed for when they land).** Source:
`contacts-report.md` sec. 3, own calc `contacts/ohmic_calc.out` agreeing with DEVSIM to 10 digits.

| test | inputs | expected | source | tol | runtime |
|---|---|---|---|---|---|
| `test_ohmic_contact_values` | parity constants, N = +1e20, -1e18, 0 | n 1e20, p 1.0, psi +0.596074650 V; n 100, p 1e18, psi -0.476859720 V; n = p = 1e10, psi 0 | contacts sec. 3.1 | T2 | fast |
| `test_ohmic_contact_equilibrium` | contact node at 0 V | zero current and zero space charge to 1e-6 of \|C\| | same | as stated | fast |
| `test_schottky_iv` (later) | n-Si 1e16, 3 um, phi_B 0.8 V, A** 110, eps 11.1 | +0.05 V 1.95681e-6, +0.20 V 7.35244e-4, -1.0 V -3.48990e-7 A/cm2; \|J(0)\| < 1e-12 | contacts sec. 3.2 (DEVSIM within 0.3-0.6 %) | 1 % | fast |
| `test_surface_recombination` (later) | n+p diode, N_A 1e16, 0.4 V, S = 0, 1e3, 1e4, 1e5 cm/s | J(S) - J(ohmic back) = -8.66968e-5, -7.92542e-5, -4.47103e-5, -8.34362e-6 A/cm2 | contacts sec. 3.4 | 1 % | fast |
| `test_symmetry_edge` | device mirrored about its symmetry plane | identical node values on both halves | contacts sec. 3.5 | T6 | fast |

---

## Build guide (verbatim, process notes removed)

**In one sentence:** an independent drift-diffusion prototype and DEVSIM agree on the plan's diode current to about
15 digits, which gives D3 a ready table of reference currents; two of the plan's D3 tests cannot pass as written (the
"slope approaches 119 mV/dec" test, because real recombination peaks near 109 mV/dec, and the current-conservation
stopping test, because its denominator is the small net current instead of the large cancelling terms), and both have a
measured replacement below.

Terms: *SG flux* = the Scharfetter-Gummel formula for the current between two nodes. *SRH* = recombination through a
mid-gap trap with lifetime tau. *Ideality* n = how steeply current rises with voltage (59.5 mV per decade of current
for n = 1, 119 for n = 2). *Minority-flux current* = the terminal current computed from the scarce carriers at each
contact plus the integrated recombination, which avoids subtracting two huge numbers. *J0* (here) = the size of the
largest single drift or diffusion term on any edge, the scale of the numbers that cancel.

Grades: **own calc** (script in `guides/d03/`, `.out` next to it), **DEVSIM run** (2.13.0 executed here), **source-read**,
**registry** (tcad-plan `tools/const.py` status), **plan**.

---

## 1. What D3 delivers

`dd/assemble1d.py`, `dd/contacts.py`, `dd/gummel.py`, `dd/newton.py`, `dd/stopping.py`, `physics/recombination.py`,
`physics/mobility.py` (const, caughey_thomas, masetti; canali is D7), public `solve_bias(structure, bias, options)`;
tests `test_recombination.py`, `test_mobility.py`, `test_diode_ideality.py` and the stopping-gate test.

## 2. Discretised equations (as in the working prototype `d03/dd1d.py`)

Unknowns per interior node: u = psi/U_T, n^ = n/C0, p^ = p/C0 (C0 = max|C|), ordered [u, n^, p^] per node (block
tridiagonal); contacts eliminated. Edge i (nodes i, i+1), Delta = u_{i+1} - u_i, B from D1:

- Fn_{i+1/2} = (mu_n U_T/h_i) [B(Delta) n_{i+1} - B(-Delta) n_i]   (Jn = q Fn)
- Fp_{i+1/2} = (mu_p U_T/h_i) [B(Delta) p_i - B(-Delta) p_{i+1}]    (Jp = q Fp)
- Poisson: (eps U_T/q)[Delta_i/h_i - Delta_{i-1}/h_{i-1}] + (p_i - n_i) V_i + Q_i = 0
- electrons: Fn_{i+1/2} - Fn_{i-1/2} - R_i V_i = 0
- holes: Fp_{i+1/2} - Fp_{i-1/2} + R_i V_i = 0

(all three divided by C0). Derivatives on edge i, with B' = dB/dx and d/dDelta B(-Delta) = B'(Delta) + 1:
dFn/dn_{i+1} = c B(Delta), dFn/dn_i = -c B(-Delta), dFn/du_{i+1} = -dFn/du_i = c[B'(Delta) n_{i+1} - (B'(Delta)+1) n_i],
c = mu_n U_T/h_i; holes alike with p_i and p_{i+1} swapped. Checked by the Taylor test (ratio 4.000, D1).

Recombination: R = R_SRH + R_Aug,
R_SRH = (np - n_i^2)/(tau_p (n + n_1) + tau_n (p + p_1)), n_1 = p_1 = n_i (DEVSIM `simple_physics.py` line 257,
source-read); R_Aug = (C_n n + C_p p)(np - n_i^2). dR/dn and dR/dp written analytically (`Diode.rec`).

Mobility (one interface, input **total** doping N_D + N_A, referee item 6; edge value from edge-averaged total
doping): Caughey-Thomas mu = mu_min + (mu_max - mu_min)/(1 + (N/N_ref)^alpha); Masetti electrons
mu = mu_0 + (mu_max - mu_0)/(1 + (N/C_r)^alpha) - mu_1/(1 + (C_s/N)^beta), holes (eq. 4)
mu = mu_0 e^{-p_c/N} + mu_max/(1 + (N/C_r)^alpha) - mu_1/(1 + (C_s/N)^beta).

Terminal current: J = q[Fn(first edge) + Fp(last edge) + sum_i R_i V_i] (minority-flux form, D4 guide P3), not the
face total Fn + Fp.

## 3. Parameters

| Parameter | Value | Units | Registry id | Status |
|---|---|---|---|---|
| C_n, C_p (Auger) | 2.8e-31, 9.9e-32 | cm^6/s | `dev.auger.Cn`, `.Cp` | verified-image (Dziewior 1977) |
| CT electrons mu_max, mu_min, alpha, N_ref | 1330, 65, 0.72, 8.5e16 | cm^2/Vs, -, cm^-3 | `dev.ct.elec.*` | verified-image |
| CT holes | 495, 47.7, 0.76, 6.3e16 | | `dev.ct.holes.*` | verified-image |
| Masetti As mu_0, mu_max, mu_1, C_r, C_s, alpha, beta | 52.2, 1417, 43.4, 9.68e16, 3.43e20, 0.680, 2.00 | | `dev.masetti.elec_As.*` | verified-image |
| Masetti P | 68.5, 1414, 56.1, 9.20e16, 3.41e20, 0.711, 1.98 | | `dev.masetti.elec_P.*` | verified-image |
| Masetti B (holes) | 44.9, 470.5, 29.0, 2.23e17, 6.10e20, 0.719, 2.00; p_c 9.23e16 | | `dev.masetti.holes.*` | alpha, p_c unverified (the referee read alpha 0.719 in Selberherr p99; p_c still inferred) |
| tau (parity) | 1e-5 default, 1e-8 diode_1d | s | `dev.srh.tau.devsim`, `.diode1d` | unverified (source-read here: DEVSIM lines 140-141) |
| mu const (parity) | 400, 200 | cm^2/Vs | `dev.devsim.mu_n/mu_p` | unverified (source-read: lines 43-44) |
| BGN | off (bundle choice is the maintainer's, referee item 8) | | | |

Model numbers (own calc `d3_models.out`): CT at 1e15: 1280.4 / 476.6; at 1e18: 248.3 / 96.5. Masetti at 1e18: holes
160.31 (alpha 0.709: 161.65; 0.729: 158.98), As 283.78, P 276.96. As C_s 3.43e20 vs 3.34e20: largest effect 1.86 % at
5.25e20 (0.28 % at 1e20), so the plan's "<= 1.9 %" test is right. Auger lifetime 1/(C_n N^2): 3.6e-4 s at 1e17,
3.6e-6 s at 1e18, so Auger moves no D3 benchmark (tau <= 1e-5 s dominates below 1e18).

## 4. Boundary conditions and solver flow

Ohmic contacts: stable charge-neutral densities (D0 sec. 2), psi = psi_c + V. Bias on the p contact for forward bias.
Flow (plan sec. Gummel to Newton): equilibrium Poisson (D2) -> n = n_i e^u, p = n_i e^-u -> bias continuation -> Gummel
sweeps to a 1e-3 scaled update -> damped Newton (armijo, positivity cap) -> halve the bias step on failure.

Gummel sweep used here (`d03/d13_numerics.py`): (1) Poisson with n = n_old e^{u - u_old}, p = p_old e^{-(u - u_old)}
solved by Newton on u (Jacobian J_uu + J_un diag(n) - J_up diag(p)); (2) one linear solve of the electron block with
u fixed; (3) same for holes.

## 5. Reference implementations

- **DEVSIM 2.13.0** (DEVSIM run `d23_devsim_compare.py`; logs `d23_devsim_tau1e-8_double.log`, `_extended.log`):
  `CreateSiliconDriftDiffusion` (`simple_physics.py` line 324), SRH line 257, ECE/HCE lines 269/288, contact
  densities lines 332-343, SG currents `simple_dd.py` lines 48 and 69 (sign map in D1 sec. 2). Parity setup: module
  constants overridden to CODATA, eps 11.7, `taun = taup = 1e-8`, const mu 400/200, same 800-node mesh as the
  prototype (junction mid-face), `solve(absolute_error=1e10, relative_error=1e-10)` in double,
  `(1.0, 1e-13)` in extended precision.
- The plan's figure scripts (tcad-plan `figures/src/F13_ideality.py`) draw illustrative curves only; the prototype
  here is the first DD reference for the D3 diode.

## 6. Results: reference currents (two independent codes)

Plan diode (1e16/1e17, [-2, 2] um, 800 sinh nodes, junction between nodes, tau 1e-8, const mu, CODATA, eps 11.7):

| V | J (A/cm^2), prototype | DEVSIM extended | DEVSIM double, rel. error |
|---|---|---|---|
| 0.1 | 1.3879754395e-06 | 1.3879754395e-06 | +1.27e-06 |
| 0.2 | 1.1887093596e-05 | 1.1887093596e-05 | -1.50e-07 |
| 0.3 | 1.0470389101e-04 | 1.0470389102e-04 | +2.20e-09 |
| 0.4 | 1.3303209012e-03 | 1.3303209014e-03 | -8.75e-11 |
| 0.5 | 3.3303092569e-02 | 3.3303092569e-02 | -5.46e-11 |
| 0.6 | 1.2877343974e+00 | 1.2877343974e+00 | +1.07e-12 |
| 0.7 | 4.2180188106e+01 | 4.2180188106e+01 | +1.58e-14 |
| 0.8 | 4.2541820783e+02 | 4.2541820783e+02 | -7.22e-15 |

Prototype vs DEVSIM extended: within 3.4e-15 except 1.4e-10 at 0.3 and 0.4 V (DEVSIM's stopping tolerance). This is
the D3 regression table: a correct D3 code on this mesh must reproduce it to 1e-9 relative (design tolerance, set
10x above the worst observed difference).

Analytic short-base check, SRH off (own calc `d3_ideality.out`): q n_i^2 (D_n/(N_A W_p) + D_p/(N_D W_n))(e^{V/U_T} - 1)
with depletion edges: prototype/analytic = 0.9934, 0.9927, 0.9917 at 0.2, 0.3, 0.4 V.

## 7. Pitfalls

- **P1. The n = 2 slope is not reachable (confirms referee item 3, with an independent target).** Peak local
  ideality from the prototype (floor-free current), and from an independent Sah-Noyce-Shockley integral on the
  depletion potential plus the short-base diffusion current (own calc `d3_lowbias.out`):

  | tau (s) | DD prototype peak n (bias) | SNS + diffusion peak n | peak slope (mV/dec) |
  |---|---|---|---|
  | 1e-5 (DEVSIM default) | 1.024 at 0.205 V (SRH barely visible) | - | 61.0 |
  | 1e-7 | 1.726 (0.135 V) | 1.728 | 102.7 |
  | 1e-8 | 1.833 (0.185 V) | 1.844 | 109.1 |
  | 1e-9 | 1.858 (0.215 V) | 1.874 | 110.6 |

  Recombination in the depletion region gives n below 2 and saturates near 1.87 for this junction. Replacement gate
  (default): tau = 1e-8 s, peak local ideality 1.833 within 1 % (the SNS integral, a different method, is 0.6 % away);
  and SRH off: 0.2-0.6 V within 2 % of n = 1 (measured 1.003-1.017; 0.405 V: 1.0043; own calc `d3_gates.out`).
- **P2. The stopping gate (iii) cannot pass with its stated denominator.** On fully converged solutions (Newton update
  below 1e-12), gate (iii) = max|Delta J - q R V| / (max|J| + eps J0) measures 1.6 at 0 V, 0.94 at 0.1 V, 7.9e-4 at
  0.3 V and 3.9e-7 at 0.5 V (SRH off; tau 1e-8 similar), against tau_J = 1e-10 (own calc `d3_gates.out`). The face
  currents scatter by about 9e-9 A/cm^2 at every bias because each is a difference of terms of size J0 = 1.6e6 A/cm^2
  (eps J0 = 3.6e-10). Replacement: divide by J0, not by |J|: max|Delta J - q R V| / J0 <= 100 eps (measured 5.4e-15
  = 24 eps); report the terminal current from the minority-flux form, which is -8e-22 A/cm^2 at 0 V (exact answer 0)
  and agrees with the face current to 1e-15 wherever the latter is above the floor.
- **P3. C-18 now has numbers.** At 0 V on this diode: max face current 4.6e-9 A/cm^2 = 13 eps J0 (the plan's
  "within a factor 10 of eps J0" misses narrowly; "<= 100 eps J0" passes), face spread 8.6e-9 = 24 eps J0. The plan's
  floor estimate (eps J0) is the right scale; the gate should use a factor 100.
- **P4. The low-bias end of any I-V is noise unless the minority form is used.** With the face current, the 0.1 V
  point (4.7e-9 A/cm^2, SRH off) is at the floor, which shifts the extracted slope there; DEVSIM double shows the same
  as a 1.3e-6 relative error at 0.1 V in the table above (and 2.4 % in the shipped 0.1 um diode, referee item 4).
- **P5. Mobility from net doping is wrong in compensated silicon.** NA 1e18 over ND 9.9e17: Masetti hole mobility from
  |net| 424.9 vs total 123.6 cm^2/Vs (3.44x); NA 1e18 over 5e17: 206.2 vs 137.5 (own calc `d3_models.out`). Pass N_D and
  N_A separately to every mobility model (the D2 remap keeps them separate).
- **P6. Zero doping.** Masetti at N -> 0: the e^{-p_c/N} and (C_s/N)^beta terms go to 0 and infinity; numpy gives the
  right limits (470.5, 1417) only with floating-point warnings suppressed. Use N_tot = max(N_D + N_A, 1 cm^-3) so the
  `errstate(all="raise")` tests stay clean.
- **P7. Newton needs a positivity cap.** Without capping t so densities stay positive, the 0 -> V jump fails in the line
  search; with it, 0 -> 0.8 V converges in 9 armijo iterations (D1). Positivity, not damping theory, is the usual cause of
  failure in this formulation.

## 8. Tests

| Test | Expected | Tolerance | From |
|---|---|---|---|
| `test_srh_zero_at_equilibrium` | R = 0 at np = n_i^2 | exact | plan |
| `test_auger_coefficients` | 2.8e-31, 9.9e-32 | exact | registry |
| `test_mobility_values` | CT 1280.4/476.6 (1e15); Masetti 160.31, 283.78, 276.96 (1e18); As C_s effect max 1.86 % | 0.05 | own calc, plan |
| `test_mobility_total_doping` | compensated 1e18/9.9e17: 123.6 (total), not 424.9 | 0.1 | own calc |
| `test_taylor_assembled` | ratio 4 per halving | [3.5, 4.5] | D1 |
| `test_dd_reference_table` | table in sec. 6 | 1e-9 rel | two codes |
| `test_short_base_srh_off` | prototype/analytic 0.99 at 0.2-0.4 V | 2 % | own calc |
| `test_ideality_n1` | SRH off, 0.2-0.6 V, local n within 2 % of 1 | 2 % | own calc |
| `test_ideality_srh_peak` | tau 1e-8: peak n 1.833 (109.1 mV/dec) | 1 % | own calc (SNS 1.844) |
| `test_zero_bias_floor` | minority-form J(0 V) <= 1e-18 A/cm^2; face-conservation / J0 <= 100 eps | as stated | own calc |
| `test_gummel_then_newton` | 0 -> 0.3 V: 3 sweeps then 1 Newton; 0 -> 0.6 V: 5 then 1 (401-node mesh) | counts +-2 | own calc `d13_numerics.out` |
| `test_dd_devsim_parity` (D4) | see D4 guide | | D4 run |

## 9. Open questions (with defaults)

1. SRH-regime gate: tau = 1e-8 s, peak n 1.833 within 1 % (default), or the referee's looser 100-119 mV/dec band.
2. Stopping gate (iii) normalisation by J0 with factor 100 eps (default). Tolerances tau_u, tau_F stay 1e-10.
3. Diode length for D3 tests: [-2, 2] um as in F11 (default, used for every number above); the plan's D3 row names no
   length, so the spec must.
4. Mobility for D3 regression: constant 400/200 (default, matches DEVSIM parity); Masetti adds a second table later.

Scripts: `d03/dd1d.py` (prototype), `d03/d3_check_proto.py`, `d03/d3_ideality.py`, `d03/d3_lowbias.py`,
`d03/d3_gates.py`, `d03/d3_models.py`, `d03/d13_numerics.py`, `d03/d23_devsim_compare.py`; I-V data `d03/d3_iv.csv`.
