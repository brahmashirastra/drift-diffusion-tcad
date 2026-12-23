# Spec D5: mos cv

Status: draft from the research build guide (research/1219/guides/D5.md, 2026-12-19), copied here so that the repository is self-contained. Where the guide and the corrections below differ, the corrections take precedence (research/1219/verify-report.md, "The one list").

Milestone: D5 (v1.0)

## Corrections that override the guide text
- A1: gate boundary psi = V_G - phi_ms + psi_bulk (V_T 1.3150 V, not 0.898 V).
- D1/D2: HF reference = Brews rule: 0.2270 within 1 % at psi_s = 2 phi_F, 0.2186 in deep inversion; 0.2156 (frozen electron) is dropped as the HF value.
- D3: LF minimum 0.2424 at 1.174 V.

## Test rows (from tests/SPEC.md; test names there are the contract)

Stack: p 1e17, t_ox 10 nm, phi_ms 0, Q_f 0, eps 11.7/3.9, codata. Gate condition psi_gate = V_G - phi_ms + psi_bulk
(referee fix 1). First silicon cell <= 0.1 nm (D5-16).

| test | inputs | expected | source | tol | runtime |
|---|---|---|---|---|---|
| `test_mos_closed_forms` | above | phi_F 0.41669 V, W_max 103.81 nm, C_ox 0.34531 uF/cm2, C_min/C_ox 0.2242, L_D 12.929 nm, C_FB/C_ox 0.6988, V_T 1.3150 V | D5-01; Sze-Ng 38-40, Taur-Ning 4.24, 4.44 | T2 | fast |
| `test_mos_closed_forms_parity` | parity constants | V_T 1.3038 V, C_min/C_ox 0.2195, W_max 101.23 nm | D5-02 | T2 | fast |
| `test_flatband` | V_G = phi_ms | psi_s = 0 within 1e-12 V (catches the 0.417 V gate-condition error: V_T 0.898 instead of 1.3150) | D5-09 | T6 | fast |
| `test_lf_curve` | V_G -1.0, 0, 0.3, 0.6, 0.9, 1.3150, 1.5, 2.0, 3.0 | C_LF/C_ox 0.94660, 0.69884, 0.44823, 0.32881, 0.27157, 0.36624, 0.79279, 0.93948, 0.97315 | D5-04 (two own codes agree; DEVSIM LF matches analytic to 5.3e-5) | 5e-4 abs | fast |
| `test_lf_minimum` | sweep | 0.2424 at V_G 1.1741 V | D5-03 | 5e-4, 5 mV | fast |
| `test_hf_cmin` | frozen minority, at V_T and at 3 V | 0.22700 (+1.25 % vs 0.2242) and 0.21558 | D5-04, D5-06 | 2 % at V_T; 0.5 % at 3 V | fast |
| `test_vt_numeric` | psi_s = 2 phi_F | 1.3150 V | D5-15, verify | 20 mV (plan); measured 0.1 mV | fast |
| `test_qf_shift` | Q_f 1e11 cm-2 | V_FB shift -4.640e-2 V | D5-10 | T2 | fast |
| `test_mos_devsim_lf_parity` | parity mode, DEVSIM's 456-node mesh | C_LF/C_ox at V_G_ideal -2, -1, 0.5, 1.5, 3: 0.97296, 0.94638, 0.34949, 0.80224, 0.97317 | D5-07 (DEVSIM run); proposes replacing "no DEVSIM claim" (C-37) by "LF parity" | 1e-4 rel | fast (fixture) |
| `test_berman_kerr_cv` | n (100), N_D 4.55e15, C_ox 6.5e-8 F/cm2, 521 um gate | HF C_min plateau 36.4 pF; model within 3 % (shape check only: N_D was fitted to the same curve) | D5-12 (read) | T11 | fast |

### Oxide charge and interface trap rows
| test | inputs | expected | source | tol | runtime |
|---|---|---|---|---|---|
| `test_qf_shift_every_psi` | D5 stack, Q_f 1e11 cm-2 | shift -46.398 mV at every psi_s | Sze eq. 62 (read), own calc | 1e-4 rel | fast |
| `test_dit_uniform` | D_it 1e12 cm-2 eV-1, full gap, 20 levels | +193.4 mV at psi_s = 2 phi_F; -193.2 mV at 0 | Nicollian eq. 7.15; DEVSIM agrees to 0.06 mV | 0.1 mV | fast |
| `test_dit_quadrature` | 4 vs 20 levels | 4 levels off by > 10 mV; 20 within 0.1 mV | DEVSIM run | as stated | fast |
| `test_mobile_ion_centroid` | N_m 2e10 at Si side, mid-oxide, gate | -9.28, -4.64, 0 mV | Gauss law, own calc | 1e-4 rel | fast |
| `test_charge_units_refused` | Q_f without units | error | suite units rule | T8 | fast |

---

## Build guide (verbatim, process notes removed)

**In one sentence:** all the plan's MOS numbers reproduce, a hand-built DEVSIM MOS capacitor matches the exact
low-frequency curve to 0.005 %, so a DEVSIM check for MOS is possible after all; but two things in the plan need
fixing before coding: the gate boundary condition as written puts the curve 0.42 V too far left, and the
"numerical C_min within 3 %" test passes or fails depending on which gate voltage you read it at.

Terms: *LF (quasi-static)* = every charge, including the inversion electrons, follows the gate; *HF* = only holes
and the depletion edge follow, the inversion electrons stay put; *C_ox* = oxide capacitance per area;
*ψ_s* = band bending at the surface; *φ_F* = U_T ln(N_A/n_i); *V_T* = gate voltage where ψ_s = 2φ_F.
Grades: **read**, **own calc** (script named), **text-only** as in D4.

---

## 1. What D5 delivers

`device.mos` (or `mos_cv.py`): (a) the closed forms of ch04 Table dd-mos, (b) the analytic LF and HF curves from
the exact charge integral (parametric in ψ_s), (c) a numerical 1D MOS solver: equilibrium Poisson across
gate | SiO₂ | Si | body with the interface node, returning Q_G(V_G), LF C = dQ_G/dV_G, HF C with the minority
carriers frozen, (d) `tests/test_mos_cv.py`. No time dependence anywhere (ch04 already says so).

## 2. Governing equations, discretised

**Stack.** Node-centred 1D mesh from the gate (x = −t_ox) to the body contact; the Si/SiO₂ interface is a node
(index s). Oxide faces use ε_ox, silicon faces ε_Si. Carriers live only in the silicon part of each control length:
V_i^Si = (h_{i−1}[if in Si] + h_i[if in Si])/2, so the interface node gets h_s/2 of silicon and none of oxide.

    F_i = ε_{i+½}(ψ_{i+1} − ψ_i)/h_i − ε_{i−½}(ψ_i − ψ_{i−1})/h_{i−1} + q(p_i − n_i − N_A)V_i^Si + q Q_f δ_{is} = 0
    n_i = n_i0 e^{ψ_i/U_T},  p_i = n_i0 e^{−ψ_i/U_T}          (Boltzmann, ψ = intrinsic-level potential)

**Boundary conditions (corrected).** Body: ψ_body = U_T asinh(N/2n_i) = −U_T asinh(N_A/2n_i) ≡ ψ_b (p-type).
Gate: **ψ_gate = V_G − φ_ms + ψ_b**, where φ_ms = Φ_m − Φ_s. Equivalent and source-free form:
ψ_gate = V_G − (Φ_m − χ − E_g/2)/q, i.e. the metal work function measured from the intrinsic level.
ch04 sec. dd-dd1d "Contacts" writes ψ = V_G − φ_ms; with ψ measured from the intrinsic level and the body at ψ_b,
that puts flat band at V_G = φ_ms − φ_F, i.e. the ideal curve shifted by −0.417 V (V_T would read 0.898 V instead
of 1.315 V). Evidence: DEVSIM's `CreateOxideContact` imposes `Potential - gate_bias` (simple_physics.py:81,
read), and in the DEVSIM run flat band (ψ_s = 0) sits exactly at gate bias = ψ_b = −0.417252 V
(`devsim/runs/d5_moscap_parity.log`). *Proposed ch04 fix: "ψ = V_G − φ_ms + ψ_b at the gate".*

**Gate charge.** Q_G = −ε_ox(ψ_1 − ψ_0)/h_0 (field leaving the gate, per area). Gauss check: Q_G + Q_f +
q Σ_i (p − n − N_A)V_i^Si = 0 up to the body-contact flux (zero for a body ≫ W_max).

**LF capacitance (exact, no finite difference).** With J the Newton Jacobian at the converged state and e₀ the
unit vector on the gate row: solve J·δψ = e₀, then C_LF = −ε_ox(δψ_1 − δψ_0)/h_0.

**HF capacitance (frozen minority).** Same, but drop the minority term from the Jacobian diagonal
(∂n/∂ψ = n/U_T → 0 for p-type; hold n at its DC value). This gives the HF curve including the slow growth of the
depletion width above 2φ_F that the delta-depletion closed form leaves out. Both are in
`scripts/d5_mos_reference.py` (function `numerical`).

**Analytic reference (ch04, own calc reproduces it).** u = ψ_s/U_T, r = n₀/p₀,
F(u) = √((e^{−u}+u−1) + r(e^{u}−u−1)), Q_s = −sgn(u)√2 ε_SiU_T F/L_D, V_G = V_FB + ψ_s − Q_s/C_ox,
C_s = ε_Si|1−e^{−u} + r(e^{u}−1)|/(√2 L_D F), C_LF = C_oxC_s/(C_ox+C_s).

## 3. Parameters

| Symbol | codata mode | devsim_parity mode | Units | Source |
|---|---|---|---|---|
| N_A | 1e17 | 1e17 | cm⁻³ | ch04 sec. dd-mos (text-only) |
| t_ox | 10 | 10 | nm | ch04 |
| ε_Si/ε₀ | 11.7 (textbook, not source-verified) | 11.1 | 1 | ch04 Table dd-consts; simple_physics.py:38 (read) |
| ε_ox/ε₀ | 3.9 | 3.9 | 1 | simple_physics.py:39 (read) |
| U_T | 0.025852 | 0.025887 | V | own calc |
| n_i | 1e10 | 1e10 | cm⁻³ | lock (C-19) |
| φ_ms, Q_f | 0, 0 | 0, 0 | V, cm⁻² | ideal case |

## 4. Reference numbers (own calc)

Closed forms, `scripts/d5_mos_reference.py` → `devsim/runs/d5_mos_reference.out`:

| Quantity | codata (ch04 Table) | devsim_parity | ch04 prints |
|---|---|---|---|
| φ_F | 0.41669 V | 0.41725 V | 0.4167 |
| W_max | 103.81 nm | 101.23 nm | 103.8 |
| C_ox | 0.34531 µF/cm² | 0.34515 µF/cm² | 0.3453 |
| C_min/C_ox (delta depletion) | 0.2242 | 0.2195 | 0.2242 |
| L_D | 12.929 nm | 12.607 nm | 12.9 |
| C_FB/C_ox | 0.6988 | 0.6930 | 0.6988 |
| V_T | 1.3150 V | 1.3038 V | 1.3150 |
| **LF minimum C/C_ox** (new) | **0.2424 at V_G = 1.1741 V** (ψ_s = 1.754 φ_F) | 0.2374 at 1.1637 V | not given |

(ch04's "0.2197 with DEVSIM's 11.1" changes only ε; the full parity mode gives 0.2195. Too small to matter.)

Numerical 1D Poisson (441 nodes, oxide 40 uniform cells, Si geometric from 0.01 nm to 1 µm), codata mode:

| V_G (V) | ψ_s (V) | C_LF/C_ox | C_HF/C_ox |
|---|---|---|---|
| −1.0 | −0.12216 | 0.94660 | 0.94660 |
| 0.0 | 0.00000 | 0.69884 | 0.69884 |
| 0.6 | 0.31585 | 0.32881 | 0.32881 |
| 1.1741 | 0.73093 | 0.24245 | 0.23908 |
| 1.3150 (V_T) | 0.83336 (2φ_F = 0.83337) | 0.36624 | **0.22700** |
| 1.5 | 0.90402 | 0.79279 | 0.22020 |
| 2.0 | 0.95613 | 0.93948 | 0.21688 |
| 3.0 | 0.99509 | 0.97315 | **0.21558** |

- V_T: at the analytic V_T the numerical ψ_s equals 2φ_F to 1e-5 V, so V_T agrees far inside the plan's 20 mV gate.
- LF minimum: numerical 0.24245 vs analytic 0.2424 at the same V_G.
- HF at V_T: 0.22700, which is ch04's "0.2269 from the Poisson depletion plateau at 2φ_F" (1e-4 apart).
- **HF keeps falling above V_T**: 0.2202 at 1.5 V, 0.2156 at 3 V, i.e. −1.8 % and −3.8 % against the delta-depletion
  0.2242, because ψ_s climbs past 2φ_F by several U_T and W grows. So ch04's gate "numerical Poisson C_min within 3 %
  of analytic" passes at V_T (+1.2 %) and fails at 3 V (−3.8 %). *Proposed gate: C_HF(V_T) within 2 % of the
  delta-depletion value (measured +1.25 %); C_HF(3 V) = 0.2156 ± 0.5 % as a recorded regression of the frozen-minority
  model; state in the docs that delta depletion over-estimates the strong-inversion HF plateau by about 4 % here.*

DEVSIM 2.13.0, user-built 1D MOS capacitor (`scripts/d5_devsim_moscap.py`, 456 nodes, finest 0.02 nm at the
interface, devsim_parity constants; results `devsim/runs/d5_moscap_parity.json`):
- Gate charge vs analytic Q_s at DEVSIM's own ψ_s: within 2e-5 (depletion) to 2.4e-4 (strong accumulation or
  inversion, mesh-limited sheet charge).
- LF C (±1 mV symmetric difference of Q_G) vs analytic C_LF at the same ψ_s: **max 5.3e-5 relative over 101 gate
  voltages from −2 to +3 V** (`scripts/d5_devsim_vs_analytic.py`).
- V_T (ψ_s = 2φ_F, cubic interpolation of the 50 mV grid): 1.30369 V vs analytic 1.3038 V.
- Our numerical LF at V_G = 1.5 V (parity): 0.80223; DEVSIM: 0.80224.

**C-37 verdict:** DEVSIM ships no MOS-capacitor example (true), but its shipped functions
(`CreateOxidePotentialOnly`, `CreateSiliconOxideInterface`, `CreateOxideContact`, simple_physics.py:400-437, 77-109)
build one in about 40 lines, and it reproduces the analytic LF curve to 5e-5. A DEVSIM LF C-V parity claim is
therefore possible. HF needs a frozen-minority linear solve that DEVSIM does not expose directly (its small-signal
AC with the electron equation removed would be the route; not tried). *Proposal for the maintainer: change C-37 from "no DEVSIM
claim" to "LF parity possible (user-built case), HF analytic and own-Poisson only".*

## 5. Edge cases and pitfalls

- **Gate BC sign** (section 2): the biggest single risk; a 0.417 V shift is silent unless V_FB is tested.
  Test V_FB directly: with φ_ms = Q_f = 0, ψ_s(V_G = 0) = 0 to 1e-12 V.
- **Overflow in inversion.** Jumping straight to a large V_G from flat band overflows e^{ψ/U_T} (the first run gave
  NaN at 51 V); always continue in V_G from flat band, with log damping on ψ (DEVSIM's `log_damp`).
- **V_G sweep order.** Sweep outward from flat band in both directions (as `d5_devsim_moscap.py` does).
- **Mesh at the interface.** Inversion and accumulation layers are a few nm; with 0.02 nm finest spacing (DEVSIM run) the charge
  error is ≤ 2.4e-4; the own-code mesh starts at 0.01 nm and grows geometrically (400 Si nodes to 1 µm). Put ≥ 10 nodes in the first
  5 nm of silicon.
- **Body thickness.** Must exceed W_max (104 nm) by several L_D; 1 µm used. A thin body makes the HF curve rise.
- **Interface charge.** Q_f enters only the interface node's balance (as q Q_f, a sheet); it shifts V_FB by −qQ_f/C_ox.
  Test: Q_f = 1e11 cm⁻² shifts the whole curve by −4.640e-2 V in codata mode (= 1.602e-19 × 1e11 / 3.4531e-7;
  arithmetic, own calc). Numeric Dit is still missing (constants/README, text-only).
- **φ_ms from χ.** The blueprint's Φ_m 4.10 eV with χ 4.05, E_g 1.12 gives V_FB = −0.927 V (ch04, text-only).
  For Al gates prefer Deal's measured line (1211 device report F3) over χ.
- **HF definition.** Frozen minority is the standard numerical HF; it differs from delta depletion above V_T
  (section 4). Say which one a number comes from.
- **Constants mixing.** Changing ε alone (as ch04's 0.2197 does) mixes modes; compare within one mode.

## 6. Tests (`tests/test_mos_cv.py`) with numbers and tolerances

| Test | Expected | Tolerance | Source |
|---|---|---|---|
| closed forms (codata) | φ_F 0.41669, W_max 103.81 nm, C_ox 0.34531 µF/cm², C_min/C_ox 0.2242, C_FB/C_ox 0.6988, V_T 1.3150 | 1e-12 rel against the formulas; printed digits as a check | ch04 Table dd-mos, own calc |
| flat band | ψ_s(V_G = φ_ms) = 0 | 1e-12 V | BC, section 2 |
| LF minimum | 0.2424 at 1.1741 V (codata) | 5e-4 (value), 5 mV (position) | own calc, analytic |
| numerical LF vs analytic at the solver's own ψ_s | ratio 1 | 2e-4 | own calc and DEVSIM |
| numerical V_T | 1.3150 V | 2 mV (achieved 1e-5 V in ψ_s) | own calc |
| HF at V_T | 0.2270 | within 2 % of 0.2242 | own calc |
| HF strong inversion | 0.2156 at V_G = 3 V | 0.5 % (regression, frozen minority) | own calc |
| limits | C_LF → C_ox (≥ 0.97 at ±3 V) | — | ch04 |
| Q_f shift | ΔV_FB = −qQ_f/C_ox | 1e-9 V | Gauss |
| DEVSIM LF (optional, informative) | `d5_moscap_parity.json` C_LF | 1e-4 rel | DEVSIM 2.13.0 |

## 7. Measured data (link, not redone)

Berman and Kerr 100 kHz HF curve (Nicollian and Brews Fig. 4.27, digitised) and Deal's φ_ms line are located in
`research/1211/device-report.md` (table "Measured datasets", F3). The data run (`research/1219/data/`) is extending
the measured-data census. These test shape and V_FB, not the ideal-stack numbers above.

## 8. Open questions, each with a default

1. Fix the gate BC wording in ch04 (section 2)? **Default: yes, "ψ = V_G − φ_ms + ψ_b".**
2. Replace the 3 % C_min gate with the two-point version (section 4)? **Default: yes.**
3. Report the LF minimum (0.2424) in Table dd-mos? **Default: yes, as a new row; it is the number a user sees on
   the LF curve.**
4. Add DEVSIM LF parity as an informative V4 line (C-37)? **Default: informative in v1.0, gating in v1.1.**
5. HF via frozen-minority linear response (this guide) or delta-depletion closed form for the plotted HF curve?
   **Default: plot the frozen-minority curve, keep delta depletion as the marked C_min, both labelled.**

## 9. Reference code

- DEVSIM: simple_physics.py `CreateOxideContact` 77-109, `CreateOxidePotentialOnly` 400-423,
  `CreateSiliconOxideInterface` 426-437; `testing/mos_2d.py` and `examples/mobility/gmsh_mos2d.py` are 2D MOSFETs
  (not capacitors) in the source tree.
- Mine: `scripts/d5_mos_reference.py` (closed forms, analytic LF minimum, numerical LF/HF),
  `scripts/d5_devsim_moscap.py` (DEVSIM MOS capacitor), `scripts/d5_devsim_vs_analytic.py`.
- Small-signal AC route to HF (v1.1): `research/1219/guides/D8.md` (other run).
