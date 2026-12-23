# Spec D4: devsim parity

Status: draft from the research build guide (research/1219/guides/D4.md, Dec 19), copied into the repo by the reviewer so the repo is self-contained. Where the guide and the corrections below differ, the corrections win (research/1219/verify-report.md, "The one list").

Milestone: D4 (v1.0)

## Corrections that override the guide text
- A4: diode 0.1 um; compare with the extended-precision (float128) table at every bias, minority-current formula, T9a 1e-9.
- C2: 1e-6 parity only on DEVSIM's own node list.

## Test rows (from tests/SPEC.md; test names there are the contract)

Fixtures: `research/1219/tests/devsim/fixture_{f64,f128,cap}.json` (this run, DEVSIM 2.13.0 pip wheel, UMFPACK 5.1,
reference LAPACK), the same numbers as the guides and solver runs' independent drivers.

| test | inputs | expected | source | tol | runtime |
|---|---|---|---|---|---|
| `test_b0_parameters` | parity mode | stored parameters equal the fixture's; V_t 0.025887193125 | fixture | T1 | fast |
| `test_b1_equilibrium_potential` | DEVSIM's 465-node list (from fixture `x_cm`), junction node NetDoping exactly 0 | contact psi -0.4768597199126637 / +0.4768597199126637 V; every node within 1e-12 V | fixture_f128 | T9a | fast |
| `test_b1_current_float128` | 0.1-0.5 V, tau 1e-8, minority-flux current J = Jn(top) + Jp(bot) + q int R | 1.2059244520e-07, 1.1410028471e-06, 1.5927517197e-05, 4.4875411900e-04, 1.8155154839e-02 A/cm2 | fixture_f128 (3 independent runs agree to 10 digits) | T9a (1e-9) | fast |
| `test_b1_current_float64_shipped` | DEVSIM's own float64 run | at 0.4 and 0.5 V within T9b of 4.4875293238e-04, 1.8155155173e-02 (top); at 0.1-0.3 V sign only (DEVSIM's two terminals differ 2.4 %, 3.3 %, 0.35 %) | fixture_f64 | T9b | fast |
| `test_b1_zero_bias` | 0 V | \|J\| <= 1e-20 A/cm2 (float128 fixture -6.9e-27) | fixture_f128 | as stated | fast |
| `test_b1_needs_identical_mesh` | junction spacing 10 nm instead of 1 nm | J(0.5 V) moves 7.5e-5 relative, i.e. a mesh change fails T9a (documents why the node list is part of the fixture) | D4-10 | T8 | fast |
| `test_b2_decomposition` | B1 case | diffusion part (minority fluxes at contacts) 4.164027e-09 ... 1.771634e-02 and q int R 1.1643e-07 ... 4.3881e-04 at 0.1-0.5 V, summing to the B1 current; short-diode analytic with the 2kT/q-tail width within 1e-3 | D4-13, D4-14 | T6 sum, 1e-3 analytic | fast |
| `test_b2_no_ideality_gate` | B1 case | local slopes 102.5, 87.4, 69.0, 62.2 mV/dec: assert that no slope gate is applied to B1 (this diode never shows n = 1 or 2) | D4-15 | T8 | fast |
| `test_b3_cap_charge` | cap1d: 1 cm, eps 3.9*8.85e-14, 1 V | 3.4515e-13 C/cm2 (DEVSIM 3.451499999999999e-13) | fixture_cap | T6 (1e-12) | fast |
| `test_devsim_fixtures_regenerate` | runs `make_devsim_fixtures.py` | all fixture numbers reproduce to 10 digits; records DEVSIM version string | this run | T9a | devsim, medium (about 40 s) |

---

## Build guide (verbatim, process notes removed)

**In one sentence:** the DEVSIM diode and capacitor cases now have exact reference numbers, and the main trap is
that DEVSIM's own printed currents are up to 4 % wrong at low bias because of rounding, so the parity test must
compare against the high-precision numbers below (or use the "minority-flux" current formula) to be meaningful.

Terms: *parity* = our code and DEVSIM solve the same equations with the same constants, so any difference is
numerical. *float128* = DEVSIM's extended-precision mode (about 33 digits instead of 16). *Minority flux* = the
current of the carrier type that is scarce at a contact (electrons at the p-side contact), which can be computed
without cancelling two huge numbers.

Grades used: **read** (I opened the file or page and saw it), **own calc** (script named), **text-only** (not
re-read here). Every DEVSIM line number below was read in this session in DEVSIM 2.13.0 (pip wheel
`devsim-2.13.0`, `python_packages/*.py`; examples from the GitHub source at commit
`3542497a7a6045f5a12c26f29f577c3b5bf1708f`, 2026-12-18, whose newest CHANGES.md entry is 2.13.0).

---

## 1. What D4 delivers

`benchmarks/devsim/` with the scripts, version string and raw logs (ch04 sec. dd-devsim "Version pinning"), and
`tests/test_dd_devsim_parity.py` that (a) checks the `devsim_parity` constants (B0), (b) runs our 1D DD solver on
DEVSIM's own diode mesh and compares currents and potential with stored DEVSIM reference values (B1),
(c) checks the same run against closed forms (B2), (d) checks the 1D capacitor charge (B3). Tests skip if DEVSIM is
absent only for the parts that *run* DEVSIM; comparisons against the stored reference JSON always run.

## 2. The equations DEVSIM actually solves (read)

Unknowns on nodes: `Potential` ψ (intrinsic-level potential, so n = n_i e^{ψ/V_t} at equilibrium), `Electrons` n,
`Holes` p (all cm-based).

| Piece | DEVSIM expression | File:line |
|---|---|---|
| Poisson node charge | `-ElectronCharge*kahan3(Holes, -Electrons, NetDoping)` | simple_physics.py:307 |
| Poisson edge flux | `Permittivity*ElectricField`, `ElectricField=(Potential@n0-Potential@n1)*EdgeInverseLength` | simple_physics.py:170-171 |
| Bernoulli argument | `vdiff=(Potential@n0 - Potential@n1)/V_t` | simple_dd.py:19 |
| Electron flux | `q*mu_n*EdgeInverseLength*V_t*kahan3(n@n1*Bern01, n@n1*vdiff, -n@n0*Bern01)`, `Bern01=B(vdiff)` | simple_dd.py:23, 48 |
| Hole flux | `-q*mu_p*EdgeInverseLength*V_t*kahan3(p@n1*Bern01, -p@n0*Bern01, -p@n0*vdiff)` | simple_dd.py:69 |
| SRH | `(n*p - n_i^2)/(taup*(n + n1) + taun*(p + p1))`, n1 = p1 = n_i | simple_physics.py:257, 138-139 |
| Continuity sources | `ElectronGeneration = -q*USRH`, `HoleGeneration = +q*USRH` | simple_physics.py:258-259 |
| Ohmic contact ψ | `Potential - bias + ifelse(NetDoping>0, -V_t*log(celec/n_i), V_t*log(chole/n_i))` = 0 | simple_physics.py:211-213 |
| Contact n, p | n = celec (n-type) or n_i²/chole; p = chole (p-type) or n_i²/celec | simple_physics.py:337-344 |
| celec, chole | `1e-10 + 0.5*abs(±NetDoping + sqrt(NetDoping^2 + 4 n_i^2))` | simple_physics.py:31-32 |
| Damping | ψ: `variable_update="log_damp"`; n, p: `"positive"` | simple_physics.py:185, 283, 301 |
| B(x) | |x| < |ln ε| (36.04): x/expm1(x) (1/(1+x/2) if expm1(x)==x); x>36.04: x e^{-x}; x<-36.04: -x | src/MathEval/Bernoulli.cc:24-79 |
| B'(x) | (expm1(x) − x e^x)/expm1(x)² in the same window | Bernoulli.cc:101-150 |

**Sign mapping to ch04.** DEVSIM's `vdiff` = −Δu of ch04 (Δu = (ψ_{i+1}−ψ_i)/U_T with n0 = i, n1 = i+1). Using
B(−x) = B(x) + x, DEVSIM's flux equals ch04's J_{n,i+1/2} = (qμ_nU_T/h_i)[B(Δu) n_{i+1} − B(−Δu) n_i] exactly.
The `kahan3` sums are compensated additions; they do not change the formula.

## 3. Discretised form to code (1D, node-centred finite volumes)

Node i, spacing h_i = x_{i+1} − x_i, control length V_i = (h_{i−1} + h_i)/2 (half at the ends):

    F_ψ,i = ε(ψ_{i+1}−ψ_i)/h_i − ε(ψ_i−ψ_{i−1})/h_{i−1} + q(p_i − n_i + N_i)V_i = 0
    F_n,i = J_n,i+½ − J_n,i−½ − q R_i V_i = 0
    F_p,i = J_p,i+½ − J_p,i−½ + q R_i V_i = 0
    J_n,i+½ = (qμ_nV_t/h_i)[n_{i+1}B(Δu) − n_iB(−Δu)],   J_p,i+½ = (qμ_pV_t/h_i)[p_iB(Δu) − p_{i+1}B(−Δu)]

Dirichlet rows at both contacts: ψ = V + V_t asinh(N/2n_i), n, p = neutral values. Jacobian entries are the
derivatives of these lines (B'(x) = B(1−B)/x − B, ch04 Table dd-bern). A complete working version is
`scripts/d4_indep_diode.py` (about 200 lines, numpy + scipy.sparse, analytic Jacobian).

## 4. Parameters (devsim_parity mode)

| Symbol | Value | Units | Source (read) |
|---|---|---|---|
| q | 1.6e-19 | C | simple_physics.py:34 |
| k | 1.3806503e-23 | J/K | simple_physics.py:35 |
| ε₀ | 8.85e-14 | F/cm | simple_physics.py:36 |
| ε_Si/ε₀ | 11.1 | 1 | simple_physics.py:38 |
| ε_ox/ε₀ | 3.9 | 1 | simple_physics.py:39 |
| n_i | 1.0e10 | cm⁻³ | simple_physics.py:41, 131 |
| μ_n, μ_p | 400, 200 | cm²/V·s | simple_physics.py:43-44 |
| τ_n = τ_p | 1e-5 default; **1e-8 in diode_1d** | s | simple_physics.py:140-141; diode_1d.py:24-25 |
| V_t = kT/q at 300 K | 0.025887193125 | V | own calc (k·300/q), DEVSIM prints the same (`d4_diode_default.json`) |
| Geometry | x ∈ [0, 1e-5] cm (**0.1 µm**), step at 0.5e-5 cm | cm | diode_common.py:48-55, 152-154 |
| Doping | N_A = 1e18 for x ≤ 0.5e-5, N_D = 1e18 for x ≥ 0.5e-5 | cm⁻³ | diode_common.py:152-154 |
| Mesh | lines at 0 (ps 1e-7), 0.5e-5 (ps 1e-9), 1e-5 (ps 1e-7) → 465 nodes, h 2.258e-10 to 1e-7 cm | cm | diode_common.py:49-51; node list in `devsim/runs/d4_diode_mesh_x.txt` |
| Bias | top (p side) 0 to 0.5 V in 0.1 V steps; bot 0 V | V | diode_1d.py:46-52 |
| Solver settings | Poisson: abs 1.0, rel 1e-10; DD: abs 1e10, rel 1e-10, 30 its | — | diode_1d.py:34, 40, 49 |
| cap1d | 1 cm, ε = 3.9·8.85e-14, contact1 1 V, contact2 0 V | — | cap1d.py:30-31, 43, 137-138 |

## 5. Reference numbers

### B0 constants
Exact equality of the stored parameters above; V_t = 0.025887193125 V (own calc, equals DEVSIM's `V_t`).

### B1 diode, equilibrium and bias sweep (own runs, DEVSIM 2.13.0)
Reference = DEVSIM float128 run (`extended_solver/model/equation=True`, abs 1e-6, rel 1e-25;
`devsim/runs/d4_diode_f128.json`, script `scripts/d4_diode_dump.py`). Current is A/cm², positive into the top
contact.

| V (V) | **Reference J (float128)** | DEVSIM float64 top contact (as printed by diode_1d.py) | error of the printed value | our independent code, minority-flux J | its error |
|---|---|---|---|---|---|
| 0.0 | 0 (−7e-27 top) | −2.156e-9 (bot: −4.705e-8) | floor | −7.1e-23 | floor-free |
| 0.1 | 1.2059244520e-07 | 1.1592313133e-07 | −3.9 % | 1.2059244520e-07 | −2.6e-15 |
| 0.2 | 1.1410028471e-06 | 1.1363366180e-06 | −0.41 % | 1.1410028471e-06 | −5.6e-15 |
| 0.3 | 1.5927517197e-05 | 1.5931460769e-05 | +2.5e-4 | 1.5927517197e-05 | −5.7e-15 |
| 0.4 | 4.4875411900e-04 | 4.4875293238e-04 | −2.6e-6 | 4.4875411900e-04 | −4.7e-15 |
| 0.5 | 1.8155154839e-02 | 1.8155155173e-02 | +1.8e-8 | 1.8155154839e-02 | −4.0e-15 |

Equilibrium potential: ψ from −0.4768597199 to +0.4768597199 V; float64 vs float128 differ by at most 1.1e-16 V;
our code vs DEVSIM at most 2.5e-16 V (`scripts/d4_indep_diode.py`, output in `devsim/runs/`).

### B2 analytic checks of B1 (own calc, `scripts/d4_b2_analytic.py` on the float128 run)
- V_bi = V_t ln(N_AN_D/n_i²) = **0.9537194398 V**; numerical potential drop 0.9537194398 V (equal to all digits).
- Diffusion part of the current = minority fluxes at the two contacts, J_n(top) + J_p(bot). Short-base formula
  (each quasi-neutral width W′ ≪ L = √(Dτ) = 3.2 µm): J = q n_i²(D_n/(N_AW′_p) + D_p/(N_DW′_n))(e^{V/V_t}−1), with
  W′ = 0.05 µm − W/2. With the plain depletion width W the ratio DEVSIM/analytic is 0.9745 (0.1 V) to 0.9714 (0.5 V);
  **with Sze and Ng's tail-corrected width (V_bi − V − 2kT/q, Eq. 25) it is 0.9999 to 1.0000 at every bias.**
- Recombination part q∫R dx: 1.164e-7 (0.1 V) to 4.388e-4 A/cm² (0.5 V); it is 4.6 % to 10.5 % of the
  Sah-Noyce-Shockley upper estimate q n_i W/(2τ) e^{V/2V_t} (a bound, not a test).
- Local slopes from the reference currents: 102.46 (0.1-0.2 V), 87.35, 68.97, 62.23 mV/dec (0.4-0.5 V); ideal
  slopes at this V_t: 59.607 (n = 1) and 119.215 mV/dec (n = 2). So the case never reaches a clean n = 1 or n = 2
  region; B2 should test the decomposition above, not the 59.5/119 slopes (those belong to the D3 ideality test).

### B3 capacitor
Charge on contact1 = 3.45149999999999898e-13 C/cm², contact2 = −3.45150000000000099e-13; analytic
ε·V/L = 3.4515e-13 (own run of cap1d.py with 17-digit print, `scripts/b3_cap1d_digits.py`). Relative error
3e-16. The case is linear, so it is exact on any mesh; it checks units and contact-charge sign only.

## 6. Pitfalls found (each with its evidence)

- **P1. The B1 device is 0.1 µm long, not 1 µm.** ch04 Table dd-devsim-phases and ch05 say "1 µm"; DEVSIM's mesh
  runs to 1e-5 cm (diode_common.py:51). The 1211 device report already gave "0.5e-5 cm" for the step but kept "1 µm".
  The short-base analytic check (B2) only works with 0.1 µm. *Fix in ch04: "0.1 µm (1e-5 cm)".*
- **P2. Rounding floor in contact currents.** The majority-carrier flux at each contact is a difference of two terms
  of size qμV_t n/h ≈ 1.7e4 A/cm² (n = 1e18, h = 1e-7 cm). In float64 that leaves an error of a few 1e-8 A/cm²
  (measured: 2.2e-9 at the top, 4.7e-8 at the bottom at 0 V; edge-to-edge spread of the total current 8e-8 at 0 V
  and 1.3e-7 at 0.5 V, `J_spread_edges` in `d4_diode_default.json`). At 0.1 V the true current is only 1.2e-7, so DEVSIM's own printed current is 3.9 % off. This is the
  C-18 floor, now measured for the parity diode. The plan's B1 gate (10⁻⁶ relative "at each bias") is
  **ill-posed against DEVSIM's float64 output below 0.4 V**, and **achievable against the float128 reference**.
- **P3. The fix: minority-flux current estimator.** In 1D steady state, J = J_n(top edge) + J_p(bottom edge) +
  q∫R dx (the first two are minority fluxes, small and free of cancellation; the integral is a positive sum).
  In float64 it reproduces the float128 current to 3e-15 to 8e-15 relative at every bias, and gives −7.8e-23 at
  0 V instead of 1e-9 to 1e-8 (own calc, both DEVSIM data and our independent code). Recommend it as the terminal
  current in the D3 solver (it also makes the C-18 gate (iii) meaningful) and as the B1 comparison quantity.
  In 2D or with several contacts use the same idea per contact: minority flux of the contact's minority carrier
  plus the generation/recombination integral is only exact in 1D; in 2D keep the edge sum but compare in float128
  or at biases where |J| ≫ 1e-12·qμV_tN_max/h_min.
- **P4. The junction node is fully compensated.** DEVSIM's step(0) = 1, so the node at x = 0.5e-5 has
  N_A = N_D = 1e18 and NetDoping = 0 (read from DEVSIM node values). Our doping builder must do the same for parity.
  It matters for B4 (D7): doping-dependent mobility sees 2e18 total there, not 0.
- **P5. Use DEVSIM's node list, not a regenerated mesh.** `add_1d_mesh_line` with `ps` grows spacing between lines by
  DEVSIM's own rule; the parity test should load `d4_diode_mesh_x.txt` (465 values, 17 digits).
- **P6. DEVSIM tolerances mix units.** `absolute_error=1e10` applies to the cm⁻³ updates of n and p as well as to ψ;
  `relative_error` is what actually stops the runs (1e-13 to 1e-15 at exit, log `diode_1d.log`). Every parity run
  sets both explicitly (ch04 already says so).
- **P7. `1e-10 +` in the contact density** (simple_physics.py:31-32) shifts contact n or p by 1e-10 cm⁻³; effect on
  any reported number < 1e-26 relative. Ignore it, but do not be surprised by it.
- **P8. Model-string precedence.** DEVSIM 2.13.0 parses `-x^2` as `(-x)^2` (prints 0, 1, 4 for x = 0, 1, 2;
  `exp(-x^2)` gives 1, e, e⁴). Write `-(x^2)` or `0-x^2`. Found when a Gaussian implant exploded to 1e105 in D6;
  check: `scripts/devsim_unary_minus_check.py`. Relevant for every hand-written model string in B4.
- **P9. DEVSIM's B′ loses digits for small |x|** ((expm1(x) − x e^x)/expm1(x)² cancels). It only slows Newton; the
  residual uses B itself, which is accurate. Our five-branch kernel (ch04 F10) is better; no parity effect.
- **P10. Installing DEVSIM in a fresh Linux sandbox** needs a BLAS/LAPACK: `apt-get install libopenblas0-pthread
  liblapack3` and `DEVSIM_MATH_LIBS=/usr/lib/x86_64-linux-gnu/libopenblas.so.0` (the wheel's own message names
  MKL as the alternative). Without it, `import devsim` fails with "Error loading math libraries". Put this in the
  repo's `benchmarks/devsim/README`.

## 7. Proposed gate text (replaces the B1 row's criterion; for the maintainer)

- B1: our currents vs the stored float128 reference within 1e-9 relative at 0.1 to 0.5 V using the minority-flux
  estimator, and |J(0 V)| ≤ 1e-20 A/cm²; equilibrium ψ within 1e-12 V node by node on DEVSIM's mesh. Achieved:
  ≤ 8e-15 relative and 2.5e-16 V. (Keep "re-run DEVSIM float64 and compare" only as an informative line, because
  its own error is 3.9 % at 0.1 V.)
- B2: V_bi to 1e-9 V; diffusion component vs tail-corrected short-base formula within 0.1 % (achieved ≤ 1e-4).
- B3: contact charge within 1e-12 relative of εV/L (achieved 3e-16).

## 8. Test sketch

```python
# tests/test_dd_devsim_parity.py
REF = json.load(open(BENCH / "devsim_2.13.0_diode_1d_f128.json"))   # from scripts/d4_diode_dump.py
X = np.loadtxt(BENCH / "devsim_2.13.0_diode_1d_mesh.txt")

def test_b0_constants():
    c = constants.mode("devsim_parity")
    assert (c.q, c.k, c.eps0, c.eps_si, c.ni) == (1.6e-19, 1.3806503e-23, 8.85e-14, 11.1, 1.0e10)
    assert abs(c.k * 300 / c.q - 0.025887193125) < 1e-15

def test_b1_currents():
    dev = diode_1d(mesh=X, NA=1e18, ND=1e18, step=0.5e-5, step_node="both", tau=1e-8, mode="devsim_parity")
    for rec in REF["bias"]:
        J = dev.solve(V=rec["V"]).terminal_current(method="minority_flux")
        if rec["V"] == 0: assert abs(J) < 1e-20
        else: assert abs(J / rec["J_minority_estimator"] - 1) < 1e-9
```

## 9. Open questions, each with a default

1. Pin which DEVSIM? **Default: 2.13.0 (pip), source commit 3542497.** Record `devsim.get_parameter(name="info")`.
2. Store the float128 reference JSON in the repo (small, 465 nodes) so CI needs no DEVSIM? **Default: yes.**
3. Change ch04's B1 length and criterion (P1, section 7)? **Default: yes, as proposed; the maintainer decides the wording.**
4. Add a MOS LF C-V parity phase (from D5, where a user-built DEVSIM MOS capacitor agrees with the analytic LF
   curve to 5e-5)? **Default: add as "B3b, informative" in v1.0, gating only once the device MOS solver exists.**
5. Parity at a second length (1 µm) as the 1211 report proposed? **Default: informative only; the solver run is
   doing 0.1 and 1 µm in its prototype (`research/1219/solver/`).**

## 10. Reference code and links

- DEVSIM files above; my runs and scripts: `research/1219/guides/devsim/runs/` (logs, JSON) and
  `research/1219/guides/scripts/` (`d4_diode_dump.py`, `d4_b2_analytic.py`, `d4_indep_diode.py`,
  `b3_cap1d_digits.py`, `devsim_unary_minus_check.py`).
- Charon and other open codes for doping/mesh input: see the handoff run (`research/1219/handoff-report.md`).
- Solver numerics (Gummel/Newton, scaling, damping): `research/1219/solver/`.
- Mobility strings for B4: `research/1219/guides/D7.md` (other run).
