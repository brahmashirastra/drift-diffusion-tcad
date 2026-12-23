# Spec D1: kernels

Status: draft from the research build guide (research/1219/guides/D1.md, 2026-12-19), copied here so that the repository is self-contained. Where the guide and the corrections below differ, the corrections take precedence (research/1219/verify-report.md, "The one list").

Milestone: D1 (v1.0)

## Corrections that override the guide text
- A5: Bernoulli identity bound 1e-15 max(|x|, 1).

## Test rows (from tests/SPEC.md; test names there are the contract)

| test | inputs | expected | source | tol | runtime |
|---|---|---|---|---|---|
| `test_bernoulli_no_fp_exceptions` | 321 log-spaced \|x\| in [1e-12, 1e4] per sign, plus 0, `np.errstate(all="raise")` | no exception, all finite | ch04 F10 | T8 | fast |
| `test_bernoulli_vs_reference` | same grid; mpmath 110 digits | max rel error B <= 1e-13 (measured 2.22e-16), B' <= 1e-13 (8.4e-15) | D1-01 | 1e-13 | fast (reference precomputed into `tests/data/bernoulli_ref.yaml`) |
| `test_bernoulli_identity` | same grid | \|B(x) - B(-x) + x\| <= 1e-15 max(\|x\|, 1) (measured 3.3e-16). The old 1e-15 \|x\| bound fails 213 of 321 points | D1-01, D1-05 | as stated | fast |
| `test_bernoulli_seams` | x = +-0.02, +-37 (+-1 ulp) | jump in B <= 1e-14 relative (absolute at -37); measured 7.1e-15 | D1-02 | 1e-14 | fast |
| `test_bernoulli_points` | x = 0, 1e-8, 1e-6, 1e-3 | B 1, 0.99999999500000003, 0.99999950000008331, 0.99950008333333196; B' -0.5, ... | D1-03 | 1e-13 | fast |
| `test_bernoulli_matches_derivation` | series and closed form from `derivations/device.py` | rel 1e-12 | derivation | T6 | fast |
| `test_jacobian_taylor` | Bernoulli, SG flux, assembled 1D DD system (1e16/1e17 at 0.5 V) | remainder ratio per halving of h in [3.9, 4.1] for 11 halvings before the round-off floor (measured 3.999-4.001) | D1-06 | T7 | fast |
| `test_ruiz_norms` | DD Jacobian at 0.5 V | row and column inf-norms all 1 within 1e-8 after 30 sweeps; cond 5.2e16 -> about 1e6 | D1-08 | 1e-8 | fast |
| `test_ruiz_solution_unchanged` | same | relative difference of solved update with and without scaling <= 1e3 * eps * cond_scaled (measured 4.1e-7 at cond 5.2e16; the plan gives no number) | D1-08 | as stated | fast |
| `test_armijo_sequence` | g(u) = atan(u), u0 = 10, c1 1e-4 | accepted t = 0.125, 0.125, 0.25, 0.25, then 1.0; u -> 0 | D1-09 (the plan's "1, 1/2, 1/4" names no function) | exact | fast |
| `test_bank_rose_rules` | scripted residual sequence | t_k = 1/(1 + K\|g_k\|); K starts 0, set 1 on first fail, x10 on fail, /10 on success; accept per eq. 3.1 with delta 1e-4 | Bank-Rose eq. 2.1, 3.1 (plan), D1-12 | exact | fast |
| `test_newton_bias_jump` | 1e16/1e17, 0 -> 0.8 V in one step | converges; armijo <= 10 iterations (measured 9), bank_rose <= 15 (13) | D1-10 | regression | fast |

---

## Build guide (verbatim, process notes removed)

**In one sentence:** the plan's five-branch Bernoulli function reproduces its accuracy numbers exactly and is more
accurate than DEVSIM's own built-in one, whose derivative loses up to 4 digits near zero; the other four kernels now
have runnable reference sketches and test vectors taken from a working drift-diffusion prototype.

Terms: *Bernoulli function* B(x) = x/(e^x - 1), the weight in the Scharfetter-Gummel current formula. *Jacobian* =
matrix of derivatives Newton's method uses. *Taylor check* = test that the Jacobian is right by watching the error of a
linear prediction fall 4x when the step halves. *Ruiz* = rescaling rows and columns so every row and column has largest
entry 1. *Damping* = taking a shorter Newton step when the full one would make things worse.

Grades: **own calc** (script in `guides/d03/`, output `.out` next to it), **DEVSIM run** (DEVSIM 2.13.0 executed
here), **source-read** (DEVSIM file opened, line given), **plan** (ch04 number, not redone).

---

## 1. What D1 delivers

`kernels/bernoulli.py`, `kernels/jacobian_check.py`, `kernels/equilibrate.py`, `kernels/damping.py`, and
`tests/test_bernoulli.py`, `test_jacobian.py`, `test_equilibrate.py`, `test_damping.py` (ch04 Package tree, Tests).

## 2. Bernoulli function

Branches (ch04 Table dd-bern, design of this work; reproduced exactly):

| Range | B(x) | B'(x) |
|---|---|---|
| \|x\| < 0.02 | 1 - x/2 + x^2/12 - x^4/720 + x^6/30240 | -1/2 + x/6 - x^3/180 + x^5/5040 |
| 0.02 <= \|x\| <= 37 | x/expm1(x) | B(1-B)/x - B |
| 37 < x <= 745 | x e^-x | (1-x) e^-x |
| x > 745 | 0 | 0 |
| x < -37 | -x | -1 |

Reference code: `d03/dd1d.py` function `bern` (vectorised, 10 lines), used by every prototype here.

Measured (own calc `d1_bernoulli.out`, F10 grid: 321 log-spaced magnitudes 1e-12..1e4 per sign plus 0, mpmath 1.4.1 at
110 digits): max relative error of B 2.220e-16, of B' 8.375e-15 (the plan's 2.22e-16 and 8.38e-15 reproduce); no
floating-point exception with `np.errstate(all="raise")`; identity |B(x) - B(-x) + x| / max(1, |x|) <= 3.3e-16;
jump across each seam evaluated at adjacent doubles: B <= 7.1e-15 (at -37), B' <= 6.6e-15 (at -0.02).

**DEVSIM's built-in B() and dBdx() (DEVSIM run, `d1_bernoulli.out`, `d1_devsim_dbdx_profile.out`).** Evaluated as node
models on the same grid:

| | B | dBdx |
|---|---|---|
| double precision (default) | max rel error 2.2e-16 | max rel error **2.0e-4** (at x = 1.8e-12); about 1.5e-16/\|x\| |
| extended precision (`extended_model=True`) | exact to double | exact to double |

dBdx error by decade of |x|: 1e-12: 1.4e-4; 1e-10: 1.9e-6; 1e-8: 2.5e-8; 1e-6: 2.9e-10; 1e-4: 1.9e-12; 1e-2: 2.1e-14.
So DEVSIM's double-precision derivative behaves like an unguarded quotient rule near zero (the cause is inferred from
the 1/|x| pattern; the C++ source was not read). Effect: values and converged solutions are unaffected (B is exact), but
(i) a parity test that compares Jacobian entries with DEVSIM must not use DEVSIM double as truth on edges with
|psi_{i+1} - psi_i| < 1e-6 U_T, and (ii) the AC solver (D8) uses the DC Jacobian as G, so D8 parity should run DEVSIM in
extended precision. Our kernel needs no change.

DEVSIM flux convention (source-read, `simple_dd.py` lines 19-27, 48, 69): `vdiff = (Potential@n0 - Potential@n1)/V_t`
is the **negative** of the plan's Delta u = (psi_{i+1} - psi_i)/U_T, and DEVSIM writes
Jn = q mu V_t/h * kahan3(n1 B(v), n1 v, -n0 B(v)) and Jp = -q mu V_t/h * kahan3(p1 B(v), -p0 B(v), -p0 v), which equal
the plan's SG fluxes after v = -Delta u and B(-x) = B(x) + x. The `kahan3` is compensated summation; our code gets the
same benefit by writing the flux as B(Delta u) n_{i+1} - B(-Delta u) n_i with B(-x) from the kernel (no explicit
subtraction of large equal terms).

## 3. Jacobian checker (Taylor remainder)

Algorithm: pick random v, ||v|| = 1; for h = h0 2^-k compute r(h) = ||F(u + h v) - F(u) - h J v||; expect
r(h)/r(h/2) -> 4 until the round-off floor ~ eps ||F|| / h. Report the sequence and pass if three consecutive ratios are
in [3.5, 4.5] (design).

Test vector (own calc `d3_check_proto.out`): assembled 1D DD system (Poisson + both continuity equations, 401 nodes,
1e16/1e17 diode, tau 1e-7 s) at 0.5 V, seed 0, h0 = 1e-2: ratios 4.000 for h = 5e-3 down to 4.9e-6 (11 halvings).
Unit-level vector: B' itself, h from 1e-2, any x outside the seams. A wrong sign in one SG derivative drops the ratio to
2 (first-order) by construction; a wrong but consistent term (e.g. a missing recombination derivative) does the same.

Edge cases: (1) the check must step across no seam of the kernel (|x| near 0.02 or 37): pick u away from them or use
h below the distance to the seam; (2) densities must stay positive under u + h v (scale v's density part by the
densities).

## 4. Ruiz equilibration (Ruiz 2001, Algorithm 2.1)

D_R <- D_R * sqrt(max_j |a_ij|), D_C <- D_C * sqrt(max_i |a_ij|), A <- D_R^-1 A D_C^-1, repeat until every row and
column max is within 1e-8 of 1 (or 30 sweeps). Solve (D_R^-1 A D_C^-1) y = D_R^-1 b, x = D_C^-1 y. Reference:
`d03/d13_numerics.py` function `ruiz`.

Test vector (own calc `d13_numerics.out`, 401-node diode, tau 1e-8, 0.5 V, unknowns psi/U_T, n/C0, p/C0): cond(J)
5.16e16 -> 9.94e5 after 30 sweeps; row-max spread 1.22e14 -> 1.000.

Pitfall: **do not test "solution unchanged" on the solution vector.** The plain and equilibrated solves differ by
4.1e-7 relative although both residuals are tiny (1.2e-16 and 3.8e-16 relative): at cond 5e16 the plain solution is
the inaccurate one. Test the relative residual ||A x - b||/||b|| < 1e-12 for both, and that the equilibrated
row/column norms are 1 +- 1e-8.

## 5. Damping

**armijo** (default): t = 1, halve until ||g(u + t dx)|| <= (1 - 1e-4 t) ||g(u)||, floor 2^-20 -> `ConvergenceError`
with the residual history. Add a positivity cap before the search: t <= 0.9 min(-z_k/dz_k) over density unknowns with
dz_k < 0 (the prototype needs this to take a 0 -> 0.8 V jump in one step).

**bank_rose** (option; Bank and Rose 1981 eq. 2.1, 3.1 and Algorithm Global as read in ch04): t_k = 1/(1 + K ||g_k||);
accept if (1 - ||g_{k+1}||/||g_k||)/t_k >= delta; on failure K <- 1 if K = 0 else 10 K; on success K <- K/10; K <- 0 at
the start of each solve. (The solver run's survey quotes the same formula "text-only"; the plan's version was read from
the page and stands.)

Test vectors (own calc `d13_numerics.out`):
- Scalar armijo, g(u) = atan(u), u0 = 10, Newton step -atan(u)(1 + u^2): accepted t = 1/8, 1/8, 1/4, 1/4, then 1 for
  every later step to u = 0 (12 iterations).
- Diode, one bias jump from equilibrium (tau 1e-8, positivity cap on):

  | jump | armijo: Newton its | bank_rose: Newton its | note |
  |---|---|---|---|
  | 0 -> 0.3 V | 6 | 6 | full steps both |
  | 0 -> 0.6 V | 7 | 7 | full steps both |
  | 0 -> 0.8 V | 9 | 13 | bank_rose's first reduced t is 2.9e-6, then x10 per step: K overshoots after one failure |

  Reading: on this problem bank_rose is never better and costs 4 extra iterations at the hardest jump; keep armijo as
  default (as planned). The plan's gate "quadratic regime within 20 iterations" passes for both.

## 6. Tests

| Test | Expected | Tolerance | From |
|---|---|---|---|
| `test_no_fp_exceptions` | no exception on [-1e4, 1e4] grid | exact | own calc |
| `test_vs_mpmath` | B 2.22e-16, B' 8.4e-15 max relative | <= 1e-13 | own calc (plan gate) |
| `test_identity` | \|B(x) - B(-x) + x\| < 1e-15 max(\|x\|, 1) | as stated | referee item 5 fix; own calc 3.3e-16 |
| `test_seams` | jump at +-0.02, +-37 (adjacent doubles) | < 1e-13 | own calc 7.1e-15 |
| `test_taylor_dd` | 11 ratios 4.000 on the assembled system | [3.5, 4.5] | own calc |
| `test_ruiz` | row/col max 1 +- 1e-8; residuals < 1e-12 both ways | as stated | own calc |
| `test_armijo_sequence` | atan case t = 1/8, 1/8, 1/4, 1/4, 1, ... | exact | own calc |
| `test_bank_rose_formula` | t_k = (1 + K ||g||)^-1, K rules | exact | plan |
| `test_damped_jump` | 0 -> 0.8 V converges, armijo <= 10 its | count | own calc (9) |

## 7. Open questions (with defaults)

1. Seam placement of the kernel: keep 0.02 and 37 (default); measured seam jumps are at rounding level.
2. Norm for damping: 2-norm of the scaled residual (default, used here); the max-norm gives the same accept/reject on
   the diode cases above (not re-run separately).
3. Bank-Rose delta and K0 (C-17): delta = 1e-4, K0 = 1e6 placeholders; nothing here argues for changing them.

Scripts: `d03/d1_bernoulli.py`, `d03/d1_devsim_dbdx_profile.py`, `d03/d3_check_proto.py`, `d03/d13_numerics.py`,
prototype `d03/dd1d.py`. Run DEVSIM scripts with `DEVSIM_MATH_LIBS="liblapack.so.3:libblas.so.3"`.
