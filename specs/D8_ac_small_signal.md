# Spec D8: ac small signal

Status: draft from the research build guide (research/1219/guides/D8.md, 2026-12-19), copied here so that the repository is self-contained. Where the guide and the corrections below differ, the corrections take precedence (research/1219/verify-report.md, "The one list").

Milestone: D8 (v1.1)

## Corrections that override the guide text
- C3: AC parity on capacitance only (DEVSIM conductance is noise).
- D6/D7: AC unknowns as quasi-Fermi shifts; row sums 1e-8 at >= 0.4 V or >= 1 MHz; reciprocity only with 3+ contacts.

## Test rows (from tests/SPEC.md; test names there are the contract)

| test | inputs | expected | source | tol | runtime |
|---|---|---|---|---|---|
| `test_ac_low_frequency_limit` | 1e18/1e18 0.1 um diode, 1 Hz | C(f -> 0) equals dQ/dV from two DC solves within 1e-3 | cv run plan, D8-03 | 1e-3 | fast |
| `test_ac_vs_devsim_ssac` | shipped ssac_diode.py case (CreateMesh2, tau 1e-5) | C at 0-0.5 V: 2.087271416430631e-07 ... 3.126796884913325e-07 F/cm2 | D8-01 (DEVSIM run) | 1e-4 (plan B5) | fast (fixture) |
| `test_ac_vs_depletion` | same | within 5e-5 of sqrt(q eps N_eff / 2(V_bi - V - 2U_T)) (DEVSIM: 1.3e-5 to 4.6e-5) | D8-04 | 1e-4 | fast |
| `test_ac_row_column_sums` | minority-flux extraction, scaled complex LU | row and column sums <= 1e-10 of \|Y11\| at V >= 0.2 V (measured 1e-13 to 1e-18) | D8-07 | as stated | fast |
| `test_c16_capacitance` | 20 um diode, 1 Hz, 0 and -1 V | C11 2.0876e-7, 1.4375e-7 F/cm2, same for 0.1 nm and 10 nm contact cells | D8-05 | 1e-4 | medium |

---

## Build guide (verbatim, process notes removed)

Plain summary: the AC solver itself is small (one complex linear solve per frequency on the DC Jacobian), and DEVSIM's
example already matches the textbook junction capacitance to 1 part in 70,000, so the capacitance side is easy to
test. The hard part is the conductance at low frequency and low current: there the answer is far smaller than the
rounding error of the usual contact-current formula, which is exactly what produced the old "non-passive
conductance on a 20 um stack" (C-16). DEVSIM shows the same thing, and it moves with the mesh, so it is rounding,
not physics. The guide gives an extraction that avoids it and gates that can pass.

Milestone (ch05 tab:ms-dev): "(v1.1) AC small-signal | Laux eq. 9-13; zero row and column sums (laux1985_ted);
C-16 | V3, V4". Phase B5 (ch04 tab:dd-devsim-phases): `ssac_diode.py` (1 V, 1 Hz) vs our code, C within 1e-4.
Spec text: ch04 sec dd-ac, gate `tests/test_ac.py`.

Already covered elsewhere (linked, not repeated): the C-V run (`research/1219/cv/`, report cv-report.md when
written) owns quasi-static LF C (dQ/dV two ways), the HF definitions, AC(f -> 0) = LF and AC(f high) = HF limits,
the MOS AC sweep and Berman-Kerr. The D4 guide (guides/D4.md P2) and the referee report (item 4) measured the DC
rounding floor of DEVSIM's contact currents; this guide shows the AC consequence.

## 1. What D8 delivers
1. `ac.py`: `admittance(state, contacts, freqs) -> Y[f][i][j]` (complex, S/cm^2 in 1D), plus G, C.
2. A robust terminal-current extractor shared with DC (section 3).
3. `tests/test_ac.py` (gates in section 6), `benchmarks/devsim/b5_ssac.py` (version-pinned), and a C-16 note.

## 2. Equations in final discretised form

Read from Laux 1985, PDF p5 = printed p. 2032 (page image opened in this run): eq. (9) F_v(V,n,p) = 0,
F_n = dG_n(n)/dt, F_p = dG_p(p)/dt; eq. (10) the linearised system has blocks dF/dX with -j omega dG_n/dn and
-j omega dG_p/dp on the carrier diagonals; eq. (11) [J + jD] X = B, "D contains the contributions of the G
functions", so D already carries omega and the sign of dG; eq. (12) the real 2N form [[J, -D], [D, J]];
eq. (13) block SOR, fast for f <= f_T/10. AC boundary conditions (same page): n~ = p~ = 0 at contacts, Neumann and
oxide jumps carried from DC, potential Dirichlet excites.

Our residuals (ch04 sign convention, 1D finite volumes, node i with control volume V_i, edges i+-1/2):

    F_psi,i = eps (psi_{i+1}-psi_i)/h_{i+1/2} - eps (psi_i-psi_{i-1})/h_{i-1/2} + q V_i (p_i - n_i + C_i)
    F_n,i   =  (J_n,i+1/2 - J_n,i-1/2) - q V_i (R_i - G_i) - q V_i dn_i/dt
    F_p,i   = -(J_p,i+1/2 - J_p,i-1/2) - q V_i (R_i - G_i) - q V_i dp_i/dt

Small signal X = X0 + X~ e^{j w t}, contact c driven by V~_c:

    (J_dc + j w M) X~ = -(dF/dV_c) V~_c,   M = diag(0 on psi rows, -q V_i on n rows, -q V_i on p rows)

with Dirichlet rows at contacts: n~ = p~ = 0, psi~ = V~_c on the driven contact and 0 on the others. This is
Laux's eq. (11) with D = w M. The sign of M follows from the residual sign; the check is physical: C > 0 for a
reverse-biased junction (pitfall P3).

Solve: complex sparse LU (`scipy.sparse.linalg.splu` on the complex matrix; reuse the DC ordering). The 2N real
form and block SOR are only needed in a real-arithmetic code (Laux's FIELDAY); SOR converges only for f <= f_T/10
(eq. 13 text), so do not adopt it.

Terminal current. In 1D the discrete total current

    J~_tot,k = J~_n,k + J~_p,k + j w eps (psi~_i - psi~_{i+1})/h_k       (edge k between i and i+1)

is the same on every edge, exactly in exact arithmetic: subtract the p row from the n row and add the time
derivative of the Poisson row; all node terms cancel. Admittance: Y_cd = I~_c / V~_d, G = Re Y, C = Im Y / w.

## 3. Current extraction (the main design decision)
DEVSIM and the plan take the current at the contact edge. There the majority-carrier flux is the difference of two
terms of size q mu U_T N / h (about 1e8 A/cm^2 for N = 1e18, h = 1 nm), so double precision leaves an absolute error
far above a reverse or low-forward current (D4.md P2 for DC). Rule for our code (1D):
- evaluate J~_tot on every edge, report it at the edge k* that minimises (mu_n n + mu_p p)/h (in a diode that is
  in the junction), and report max_k |J~_tot,k - J~_tot,k*| as the extraction error of that run;
- the same extractor serves DC (w = 0);
- in 2D (later), use a domain-integral (weight-function) current; no source for it was read in this run, so treat
  that as an open design item.
Column sums then hold by construction in 1D (top and bottom currents are the same number); row sums and the
quasi-static limit remain real tests.

## 4. Parameters
No new physics parameters. Inputs: frequency list (Hz), AC amplitude (any; linear), contact list, and the DC state.
Parity constants for B5: DEVSIM `simple_physics.py` set (D4.md; q 1.6e-19, k 1.3806503e-23, eps_Si 11.1,
eps_0 8.85e-14, n_i 1e10, mu 400/200, tau 1e-5 s as shipped for `ssac_diode.py`, which does not set 1e-8).

## 5. Pitfalls, each shown

| # | Pitfall | Evidence (this run) | Rule |
|---|---|---|---|
| P1 | Low-frequency G below the rounding floor comes out negative ("non-passive") | 20 um diode 1e18/1e18, 0 V, 1 Hz: G11 = -2.0e-3 S/cm^2 with 0.1 nm contact cells, -3.2e-6 with 10 nm; at -1 V: -2.0e-3 and -8.3e-6. Short diode at 0.1 V: G11 -9.5e-6 (0.1 nm), -2.4e-7 (1 nm), +1.47e-7 (5 nm); the forward current gives about +1.7e-7 (I/U_T) | section 3 extractor; never test passivity below the floor; take low-f G from the DC Jacobian solve (cv run) |
| P2 | The 1e-10 row/column-sum gate fails with contact-edge extraction at low f | DEVSIM 0.1 um diode: sums 1.9e-2 (0.3 V, 1 Hz), 2.4e-6 (0.5 V, 1 Hz), 1.1e-6 (0.5 V, 1 MHz), 3e-9 (0.3 V, 1 GHz) | gate as in section 6 |
| P3 | Sign of M (Laux writes F = dG/dt, so his block is J - j w dG/dn) | Laux eq. (10) | assert C > 0 on a reverse-biased diode as the first AC test |
| P4 | Reciprocity on a two-terminal device tests nothing: row and column sums zero force Y12 = Y21 = -Y11 | algebra; DEVSIM Y12-Y21 follows the sums (6e-6 at 0.3 V, 1 Hz) | move `test_reciprocity_zero_dc` to a three-terminal 2D case (Laux's MOSFET example is reciprocal below threshold only) |
| P5 | DEVSIM's capacitance line uses the source branch current: C = Im(V1.I)/(-2 pi) at f = 1 Hz | `ssac_diode.py` line 50 | for any f use C = -Im(I_branch)/(2 pi f) |
| P6 | DEVSIM's DC solve cannot be tightened past relative 1e-12 on these diodes (1e-14 and 1e-16 failed to converge) | `d8_devsim_ac.py` runs | the floor is DEVSIM's, not a tolerance setting |
| P7 | The DEVSIM B1/B5 device is 0.1 um, not 1 um, and its junction node is compensated | D4.md P1, P4 | use DEVSIM's node set for B5 |

## 6. Tests with expected numbers

T1 (B5, analytic and parity). `ssac_diode.py` as shipped (0.1 um, 1e18/1e18, tau 1e-5, 1 Hz), DEVSIM 2.13.0, vs the
abrupt-junction depletion capacitance with the Debye-tail term, C = sqrt(q eps N_eff / (2 (V_bi - V - 2 U_T))),
N_eff = 5e17, V_bi = 0.95372 V, U_T = 0.025887 V (`d8_ssac_vs_analytic.out`):

| V | C DEVSIM (F/cm^2) | C formula | rel | formula without -2U_T |
|---|---|---|---|---|
| 0.0 | 2.087271e-7 | 2.087243e-7 | +1.35e-5 | +2.8e-2 |
| 0.1 | 2.213587e-7 | 2.213558e-7 | +1.31e-5 | +3.2e-2 |
| 0.2 | 2.366013e-7 | 2.365983e-7 | +1.29e-5 | +3.6e-2 |
| 0.3 | 2.554997e-7 | 2.554963e-7 | +1.30e-5 | +4.2e-2 |
| 0.4 | 2.797962e-7 | 2.797918e-7 | +1.58e-5 | +5.0e-2 |
| 0.5 | 3.126797e-7 | 3.126654e-7 | +4.58e-5 | +6.2e-2 |

Gates: our C vs DEVSIM within 1e-4 (plan's B5, achievable: capacitance is far above the floor and does not move with
the contact mesh: 2.087557e-7 at 0 V for both 0.1 nm and 10 nm contact cells in the 20 um runs); our C vs the
formula within 5e-5 at 0-0.4 V (the formula has no diffusion capacitance, which shows at 0.5 V). The -2U_T form is
the one ch04 already sources for W_D and 1/C^2 (C-25, Sze-Ng Eq. 25, 27).

T2 (sums). With the section 3 extractor, column sums are exact; gate row sums at |row sum| <= 1e-8 max|Y| (design
choice) at V >= 0.4 V forward or f >= 1 MHz, where |Y| is well above the floor; record the measured value at first
run and tighten. Below that, test only that the extraction error estimate exceeds the sum.

T3 (C-16 check, new). 20 um diode (10 + 10 um, 1e18/1e18, tau 1e-5) at 0 V and -1 V, f = 1 Hz, 1 kHz, 1 MHz:
- C11 must equal 2.0876e-7 (0 V) and 1.4375e-7 (-1 V) F/cm^2 regardless of contact mesh (DEVSIM: same to 6-7 digits for
  0.1 nm and 10 nm cells);
- G11 >= -(extraction error estimate) at every frequency; DEVSIM fails this badly with contact-edge extraction
  (P1 numbers), which is the reproduction of C-16;
- at 1 MHz G11 is physical and positive: series resistance of the 2 x 10 um neutral regions, DEVSIM 7.7e-5 (0 V) and
  3.2e-5 S/cm^2 (-1 V) with 10 nm cells; a hand estimate w^2 C^2 R with R = (rho_n + rho_p) x 10 um gives about 8e-5
  at 0 V (own arithmetic in this guide, not a script).

T4 (diffusion admittance, proposed, not run). For a long-base p+n diode the hole-diffusion admittance is
G_p0 sqrt(1 + j w tau_p), G_p0 = J_p/U_T. Gate: G(w) - G(0) = G_p0 [Re sqrt(1 + j w tau_p) - 1] within 2 % for
w tau_p in [0.1, 100]. This is the one test that checks the j w M terms in the continuity rows quantitatively
(T1 checks only Poisson). It needs a structure where hole diffusion dominates: N_D 1e17, tau 1e-5 (L_p about 72 um,
n region >= 600 um), p+ >= 1e20 so electron injection is under 2 %, and 0.6-0.65 V. The textbook source for the
sqrt(1 + j w tau) form was not opened in this run; open it (Sze-Ng, p-n junction chapter, diffusion capacitance)
before adopting the gate.

T5 (sign). Reverse-biased diode: C > 0 and G >= -(error estimate).

## 7. DEVSIM code (installed and run)
- DEVSIM 2.13.0, `examples/diode/ssac_diode.py` (source clone commit 3542497a): circuit source V1 with acreal 1
  (lines 20-22), DC continuation 0 to 0.5 V, `solve(type="ac", frequency=1.0)` (line 49), C from `V1.I` ssac_imag
  (line 50). Log: `guides/devsim_logs/ssac_diode_2.13.0.log`.
- Full 2 x 2 admittance: `research/1219/guides/scripts/d8_devsim_ac.py` (two sources V1, V2; excite one at a time
  with `circuit_alter(param="acreal")`; Y from the branch currents with the sign flipped). JSON per run in
  `guides/devsim_logs/d8_*.json`. Env vars PSC (contact cell size), ABSERR, RELERR for the experiments above.
- DEVSIM's time terms are `time_node_model` NCharge = -q n, PCharge = +q p (`simple_physics.py` CreateECE/CreateHCE),
  i.e. the same M as section 2 up to DEVSIM's residual sign.

## 8. C-16 verdict: CLOSED as a rounding effect (maintainer decision, 2026-12-19)
"C-16: reproduced, and explained as a numerical artefact. Raw-variable AC on a 20 um 1e18/1e18 diode in DEVSIM
2.13.0 gives negative low-frequency conductance (-2.0e-3 S/cm^2 at 0 V with 0.1 nm contact cells, -3.2e-6 with
10 nm), while C is mesh-independent to 6-7 digits and agrees with the depletion formula to 1.3e-5 on the 0.1 um
diode. The sign and size follow the contact-edge rounding floor of the majority-carrier flux (same floor as C-18
for DC), not a passivity failure of the formulation. Settles it: our code with the total-current extractor
(guides/D8.md s3) shows G >= -error estimate on the same case. Quasi-Fermi variables are not needed for this."
Status: closed (approved by the maintainer, 2026-12-19). T3 passes in our code (tests/test_ac.py C-16 verdict test: G >= -error
estimate at 1 Hz, 1 kHz, 1 MHz, 0 and -1 V; the independent AC solver of the D4 workstream agrees, tests/test_ac_crosscheck.py). The blueprint's MOS strong-inversion
"collapse" numbers (Vol II ch06) are a separate claim; they belong to the C-V run's MOS AC sweep.

## 9. Open questions, each with a default
1. Extraction: total current at the best edge (default) or contact edge (DEVSIM-like, for parity display only).
2. Row-sum gate value: 1e-8 at V >= 0.4 V or f >= 1 MHz (default), tighten after the first run.
3. Reciprocity test: drop from 1D (default), keep for 2D three-terminal cases.
4. T4 diffusion-admittance gate: add once its formula is page-checked (default: add, 2 %).
