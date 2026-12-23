# Spec D7: field mobility

Status: draft from the research build guide (research/1219/guides/D7.md, 2026-12-19), copied here so that the repository is self-contained. Where the guide and the corrections below differ, the corrections take precedence (research/1219/verify-report.md, "The one list").

Milestone: D7 (v1.1)

## Corrections that override the guide text
- E1: model strings use total doping; regularise the field with E0 = 1 V/cm.
- E4: equilibrium junction field in the parity diode is 3.8e5 V/cm (about 10x mobility drop, not 24x).

## Test rows (from tests/SPEC.md; test names there are the contract)

| test | inputs | expected | source | tol | runtime |
|---|---|---|---|---|---|
| `test_canali_params_300k` | both printed sets | n eq.2: beta 1.1087, v_s 1.0035e7; Table I 1.3000, 1.0500e7; p eq.2 1.2130, 8.3674e6; Table I 1.2100, 8.1000e6 | D7-03 (read + own calc) | T2 | fast |
| `test_canali_velocity` | N 1e17, E 1e3-1e5 V/cm | n eq.2: 687907.2199, 4485284.5442, 7283808.5784, 9116729.5657 cm/s | D7-04 | 1e-4 | fast |
| `test_canali_zero_field_derivative` | F = 0 | finite dmu/dF; Taylor ratio 4 +- 0.1 | D7-18 | T7 | fast |
| `test_canali_beta_below_one` | T 250 K (electrons) | beta < 1 handled with regulariser E0 (1 V/cm) | D7-06 | T8 | fast |
| `test_b4_resistor` | n 1e17, 1 um bar, Canali eq.2, 0.1-7 V | 11006.515237250831 ... 139712.9195167095 A/cm2 | D7-07 (DEVSIM matches analytic to 9e-14) | 1e-10 rel | fast (fixture) |
| `test_b4_masetti_string` | edge N 1e17 | mu_n 721.3140684625712, mu_p 319.0980929489702 | D7-02 | 1e-12 | fast |
| `test_b4_diode` | 0.1 um diode, Masetti | 0.4, 0.5 V only: 3.420748271028732e-04, 1.3350199932391397e-02 (float64 fixture) | D7-13 | T9b | fast |

---

## Build guide (verbatim, process notes removed)

Plain summary: the two mobility models are easy to code and to check exactly. On a uniformly doped bar the device
code must reproduce the formula's current to about 1e-13, which DEVSIM 2.13.0 already does with the strings below.
The one real design choice is which field slows the carriers: the plain electric field (the plan's choice) cuts the
diode current by 7 to 13 % even where carriers are not hot, and the physically better quasi-Fermi field did not
converge in DEVSIM with a plain Newton solve.

Milestone (ch05 tab:ms-dev): "(v1.1) Masetti and Canali as model strings; parity B4 | Canali Table I vs eq. (2) at
300 K (canali1975) | V4". Phase B4 (ch04 tab:dd-devsim-phases): "agreement with each other, not with a DEVSIM
built-in". Spec text: ch04 sec dd-dd1d (Mobility models), sec dd-devsim (Masetti and Canali as DEVSIM model
equations, tab:dd-devsim-models).

Already covered elsewhere (linked, not repeated):
- Mobility must take total doping N_A + N_D, not |net| (referee-report.md item 6; guides/D2.md P6: remap donors and
  acceptors separately). This guide's strings already use total doping.
- Canali eq. (2) has no saturation velocity; v_s = mu(T) E_c(T) (referee-report.md, Canali item). Confirmed here
  from the page image (below).
- DEVSIM's own velocity-saturation form in `Klaassen.py` is not Canali's (models-report.md finding 9): do not copy it.
- Open measured v(E) data for validation: Scharf & Klanner 2015, arXiv:1503.08656, fit tables 233-333 K
  (data/census-vdrift.md row 1). Classic raw points (Canali 1975 PRB, Jacoboni 1977) are paywalled.

## 1. What D7 delivers
1. `mobility/masetti.py`, `mobility/canali.py` behind the shared interface `mu(carrier, N_tot, species, F=None, T)`.
2. Edge mobility inside the SG flux (field-dependent option), with analytic derivatives for the Newton Jacobian.
3. A shared spec file (`specs/08_devsim_parity.md`) from which both the repo code and the DEVSIM scripts are built.
4. `benchmarks/devsim/b4_*.py` (the DEVSIM side, version-pinned) and `tests/test_b4_parity.py`.
5. `tests/test_mobility.py` additions: Canali both sets at 300 K, the eq. (2) laws, the regularised derivative.

## 2. Equations in final discretised form

Units: cm, V, s, cm^-3, A/cm^2. Edge k joins nodes i, i+1, length h_k, Delta u = (psi_{i+1} - psi_i)/U_T.

Low field (Masetti 1983 eq. 1 and 4, Table I printed p. 766), evaluated on the edge from the edge-averaged total
doping N_e = (N_tot,i + N_tot,i+1)/2, N_tot = N_A + N_D (+1 cm^-3 floor, see pitfalls):

    electrons (As or P): mu_L = mu0 + (mumax - mu0)/(1 + (N_e/Cr)^alpha) - mu1/(1 + (Cs/N_e)^beta)
    holes (B):           mu_L = mu0 exp(-pc/N_e) + mumax/(1 + (N_e/Cr)^alpha) - mu1/(1 + (Cs/N_e)^beta)

High field (Canali 1975 eq. 1), with E_c = v_s/mu_L:

    mu_k = mu_L / [1 + (mu_L F_k / v_s)^beta]^(1/beta),   F_k = sqrt(G_k^2 + E0^2),  E0 = 1 V/cm

Driving force G_k, two options:
- `efield` (plan default): G_k = (psi_{i+1} - psi_i)/h_k.
- `qf` (quasi-Fermi gradient): G_k = (phi_{i+1} - phi_i)/h_k, phi = psi - U_T ln(n/n_i) for electrons,
  psi + U_T ln(p/n_i) for holes.

Flux (unchanged SG, ch04 eq. for J_n, J_p) with mu_k multiplying the whole bracket:

    J_n,k = q mu_n,k U_T / h_k [B(Delta u) n_{i+1} - B(-Delta u) n_i]
    J_p,k = q mu_p,k U_T / h_k [B(Delta u) p_i - B(-Delta u) p_{i+1}]

Jacobian terms added by field dependence (efield option; chain rule, all on edge k):

    dmu/dF = -mu_L (mu_L/v_s)^beta F^(beta-1) [1 + (mu_L F/v_s)^beta]^(-1/beta - 1)
    dF/dpsi_{i+1} = G_k/(F_k h_k) = -dF/dpsi_i
    dJ_n,k/dpsi_j += (J_n,k / mu_n,k) dmu/dF dF/dpsi_j        (same for holes)

For the `qf` option add dF/dn_i = +U_T G_k/(F_k h_k n_i), dF/dn_{i+1} = -U_T G_k/(F_k h_k n_{i+1}) (electrons;
holes with the opposite signs). Check every term with the D1 Jacobian checker (Taylor remainder x4 per halving).

## 3. Parameters

| Symbol | As | P | B | Units | Source and status |
|---|---|---|---|---|---|
| mu0 | 52.2 | 68.5 | 44.9 | cm^2/Vs | Masetti Table I; const.py dev.masetti.* VERIFIED |
| mumax | 1417 | 1414 | 470.5 | cm^2/Vs | same, VERIFIED |
| mu1 | 43.4 | 56.1 | 29.0 | cm^2/Vs | same, VERIFIED |
| Cr | 9.68e16 | 9.20e16 | 2.23e17 | cm^-3 | same, VERIFIED |
| Cs | 3.43e20 | 3.41e20 | 6.10e20 | cm^-3 | same, VERIFIED |
| alpha | 0.680 | 0.711 | 0.719 | 1 | As, P VERIFIED; B UNVERIFIED (blotted digit, C-07) |
| beta | 2.00 | 1.98 | 2.00 | 1 | VERIFIED |
| pc | - | - | 9.23e16 | cm^-3 | UNVERIFIED (blotted, C-07) |

Canali (canali1975). Eq. (2) laws read from the page image in this run (PDF p1 = printed p. 1045, rendered at
300 dpi): electrons mu = 1.42e9 T^-2.42, E_c = 1.01 T^1.55, beta = 2.57e-2 T^0.66; holes mu = 1.31e8 T^-2.2,
E_c = 1.24 T^1.68, beta = 0.46 T^0.17 (v in cm/s, E in V/cm, T in K). The paper prints no v_s law; v_s = mu E_c.

| Set | Carrier | beta | v_s (cm/s) | Source |
|---|---|---|---|---|
| eq2 (default, C-40d) | n | 1.1087 | 1.0035e7 (= 1.4342e9 T^-0.87) | own calc from eq. 2a, `mobility_ref.py` |
| eq2 | p | 1.2130 | 8.3674e6 (= 1.6244e8 T^-0.52) | own calc from eq. 2b |
| tableI | n | 1.30 | 1.05e7 | Table I printed p. 1046, VERIFIED |
| tableI | p | 1.21 | 8.10e6 | same, VERIFIED |

Table I also has 370 K and 430 K rows (constants.csv dev.canali.tableI.*.T370/T430, VERIFIED). Eq. (2) at 300 K
gives pure-Si mu_n 1437.7 and mu_p 465.2; the hole value is not in constants.csv yet (proposal for the checker:
add dev.canali.eq2.holes.mu_low 465.2, Ec 17988 V/cm, recomputed). Note that eq. (2)'s own mu only fixes v_s; in
our model mu_L comes from Masetti and only beta, v_s are taken from Canali (ch04 tab:dd-mob).

## 4. Boundary conditions
No change from D3: ohmic contacts fix n, p at charge-neutral values and psi at equilibrium plus bias. The edge
mobility is only used inside fluxes, so contact rows need nothing new. Gate (MOS) boundaries: the efield option
then sees the vertical field at the interface; ch04 has no surface-mobility model, so say "bulk Canali only" in the
README (a v1.2 item if MOSFETs come).

## 5. Pitfalls, each shown

| # | Pitfall | Evidence | Rule for our code |
|---|---|---|---|
| P1 | Built-in field artefact of the `efield` option: in a junction the field is ~1e6 V/cm at equilibrium, so mobility drops 24x (231 -> 9.7 cm^2/Vs at the junction edge) where drift and diffusion balance and carriers are not hot | DEVSIM diode, `d7_diode_table.out`: current -6.7 % (0.3 V), -12.6 % (0.5 V), -10.7 % (0.8 V), -13 % (-1 V) vs Masetti alone | keep `efield` as default (plan), print a warning when field mobility is on in a junction run; `qf` is the physical option |
| P2 | `qf` option with full Newton diverged in DEVSIM at the first 5 mV step from equilibrium, also with E0 = 100 V/cm and 5 mV steps | `devsim_logs/d7_diode_canaliF_eq2*.log` | implement `qf` as lagged (Picard): evaluate F from the previous Newton iterate, freeze it inside the Newton solve, iterate to a fixed point; do not claim parity with DEVSIM for `qf` |
| P3 | Canali derivative is singular at F = 0 when beta < 1: beta_n < 1 below 256.6 K, beta_p below 96 K | `mobility_ref.out` | always use F = sqrt(G^2 + E0^2), E0 = 1 V/cm (moves no current: bar parity unchanged at 1e-13) |
| P4 | Zero doping: (Cs/N)^beta and pc/N divide by zero | design | floor N_tot at 1 cm^-3 (strings use `Donors+Acceptors+1`) |
| P5 | Net vs total doping | referee item 6 | N_tot = N_A + N_D; at a compensated node |net| -> 0 would give mu_max |
| P6 | Inline model strings make DEVSIM's symbolic derivatives swell: the `qf` version never finished building in 3 min | this run | in DEVSIM, build layered edge models (F, then mu, then current), each with its own derivatives (script below) |
| P7 | Species for electrons in p-type regions: Masetti's electron sets are majority-carrier fits | Masetti title and Table I | name the species per run (C-07); use the n-side donor species everywhere and state it; minority mobility is a Klaassen-era item |
| P8 | DEVSIM 2.13.0 wheel needs BLAS/LAPACK: `DEVSIM_MATH_LIBS=/usr/lib/x86_64-linux-gnu/libblas.so.3:/usr/lib/x86_64-linux-gnu/liblapack.so.3` | this run | record it in `benchmarks/devsim/README` |

## 6. Tests with expected numbers

Numpy reference values (`mobility_ref.py`, run here):

| Test | Expected | Tolerance |
|---|---|---|
| Masetti As / P / B at 1e18 | 283.78 / 276.96 / 160.31 cm^2/Vs | 1e-4 relative (rounding of printed constants) |
| Masetti P at 1e15, 1e16, 1e17 | 1362.06, 1183.79, 721.31 | 1e-6 relative (self-consistency) |
| Canali eq2 at 300 K | beta_n 1.1087, v_sn 1.0035e7; beta_p 1.2130, v_sp 8.3674e6 | 1e-4 |
| Canali Table I at 300 K | 1.30, 1.05e7; 1.21, 8.10e6 | exact |
| v at N=1e17 (P electrons), E = 1e3, 1e4, 3e4, 1e5 V/cm, eq2 | 6.879e5, 4.485e6, 7.284e6, 9.117e6 cm/s | 1e-4 |
| same, Table I | 7.047e5, 4.992e6, 8.148e6, 9.885e6 | 1e-4 |
| v at N=1e17 (B holes), eq2 | 3.142e5, 2.553e6, 5.040e6, 7.214e6 | 1e-4 |
| same, Table I | 3.139e5, 2.530e6, 4.945e6, 7.014e6 | 1e-4 |
| Derivative dmu/dF vs central difference, F in [0, 1e6] incl. F=0 | finite everywhere | Taylor ratio 4 +/- 0.1 |

B4-R, uniform-bar parity (new, analytic truth). n-type P 1e17 bar (or p-type B 1e17), length 1 um (1e-4 cm),
1 nm uniform mesh, ohmic contacts, DEVSIM parity constants. With uniform doping n = N exactly and the SG flux
reduces to J = q mu(E) N E with E = V/L, independent of the mesh. DEVSIM 2.13.0 matches this to 9.6e-14 relative at
every bias (`d7_compare.out`); our code must too:

| V (V) | n, eq2 | n, Table I | n, Masetti only | p, eq2 | p, Table I |
|---|---|---|---|---|---|
| 0.1 | 1.10065e4 | 1.12752e4 | 1.15410e4 | 5.02689e3 | 5.02280e3 |
| 1.0 | 7.17646e4 | 7.98662e4 | 1.15410e5 | 4.08520e4 | 4.04877e4 |
| 3.0 | 1.16541e5 | 1.30363e5 | 3.46231e5 | 8.06456e4 | 7.91170e4 |
| 7.0 | 1.39713e5 | 1.52944e5 | 8.07872e5 | 1.07573e5 | 1.04800e5 |

(A/cm^2. Tolerance 1e-10 relative, design choice: well above the 1e-13 seen, far below any physics.) Above 7 V
(7e4 V/cm) DEVSIM's Newton failed with 0.05 V steps; not needed for the gate.

B4-D, diode parity (both codes, same strings). DEVSIM's B1 diode (0.1 um, see D4.md P1), tau 1e-8, Masetti P / B +
Canali eq2, `efield` option, total doping. Reference currents (`d7_diode_table.out`, top contact, A/cm^2):

| V | const mu | Masetti | Masetti + Canali (efield) |
|---|---|---|---|
| 0.4 | 4.48753e-4 | 3.42075e-4 | 3.03035e-4 |
| 0.5 | 1.81552e-2 | 1.33502e-2 | 1.16734e-2 |
| 0.6 | 7.98533e-1 | 5.82962e-1 | 5.11507e-1 |
| 0.8 | 1.54736e3 | 1.12782e3 | 1.00661e3 |

Compare only at >= 0.4 V and use the D4 tolerance rule (max(1e-6 |I|, 10 x DEVSIM's own top-bottom difference),
D4.md P2 and referee item 4): below 0.4 V DEVSIM's printed currents carry a rounding floor. The junction node here is
compensated like DEVSIM's (step(0) = 1 on both sides, D4.md P4), so N_tot there is 2e18: keep that node set for
parity. The -5 V row in the log is not usable: at -5 V the depletion region (about 0.12 um, depletion formula)
reaches the contacts of the 0.1 um device; at -1 V it is about 0.07 um and still fits.

## 7. DEVSIM code (installed and run)
- Version 2.13.0 (pip wheel; source clone commit 3542497a, 2026-12-18), UMFPACK 5.1, extended precision on.
- Script: `research/1219/guides/scripts/d7_devsim_mobility.py` (cases resn, resp, diode; mobility const, masetti,
  canaliE, canaliF; sets eq2, tableI). Logs and JSON: `guides/devsim_logs/d7_*`.
- The SG flux strings are DEVSIM's own (`python_packages/simple_dd.py` lines 48 and 69, `kahan3` sums); the
  edge mobility multiplies them. Layered models: `F_mun_e` (driving force) -> `mun_e` (mobility) -> current, each
  with `CreateEdgeModelDerivatives` (`model_create.py`).
- Plan's indicative strings (ch04 tab:dd-devsim-models) checked: `sgn` (separate one-line test), `pow`, `exp`,
  `abs` all parse in 2.13.0.
  Two changes are needed: use `Donors+Acceptors+1` in place of `NetDoping*sgn(NetDoping)`, and regularise the
  field with `pow(G^2+E0^2,0.5)`.
- Other open references: DEVSIM `python_packages/mos_physics.py` (element-edge field and current-direction field
  for 2D, after Laux & Byrnes 1985, DOI 10.1147/rd.293.0289, cited in `examples/diode/laux_common.py` lines 7-20)
  is the 2D route if D7 ever goes 2D; `Klaassen.py` is the T-dependent low-field option (models run).

## 8. Open questions, each with a default
1. Driving force: `efield` (plan) or `qf`? Default `efield` for v1.1 parity, with the P1 warning; `qf` (lagged) as
   an option, no DEVSIM parity claim.
2. Default Canali set (C-40d, the maintainer's choice): eq2 (plan) or Table I? Default eq2 as the plan says. At 1e17 doping and 1e4 V/cm
   the sets differ by 10 % for electrons and 1 % for holes, so the choice is visible in any high-field test.
3. Masetti boron alpha and pc (C-07): keep 0.719 and 9.23e16 (reproduce 160.3); a clean scan would settle it.
4. Temperature: Masetti is 300 K only (models run); Canali eq2 carries T. Default: refuse T != 300 K when Masetti is
   the low-field model, unless Klaassen is selected.
