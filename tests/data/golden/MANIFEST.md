# Golden reference set: what the device code must match (DEVSIM 2.13.0, Dec 19)

Everything here regenerates with `sh run_all.sh` (about 6 min on 4 cores; DEVSIM 2.13.0 pip wheel, commit 35c5fbf0,
UMFPACK 5.1, system LAPACK, Python 3.13; needs numpy, scipy, mpmath). Each script header says the exact inputs.
Files in `out/`: `*.csv` start with a `# units:` line; `*_meta.json` hold DEVSIM version, math libs, constants mode,
mesh node counts, solver tolerances and runtime of every run; `errors.log` lists runs that failed and were redone.

How to use: for parity tests (same equations, same constants, same nodes) compare against the column for DEVSIM's own
node set (`m1` / `mesh1` / `f11` mesh). For physics tests on your own mesh, compare against the `extrapolated` column
and allow the `finest_minus_extrap` size plus your own mesh error.

Constants modes (`golden_common.MODES`): `parity` = DEVSIM's simple_physics values (q 1.6e-19, k 1.3806503e-23,
eps0 8.85e-14, eps_Si 11.1, n_i 1e10, V_t 0.025887 V); `codata` = CODATA 2022 q, k, eps0 with eps_Si 11.7, n_i 1e10
(V_t 0.025852 V), which is what the ch04 benchmark tables use.

| Milestone / phase | Reference | Files | Key golden values | Mesh check |
|---|---|---|---|---|
| D0, B0 constants | DEVSIM stored values | `out/g0_constants_B0.csv` | all 13 parity values match ch04 Table dd-consts exactly; V_t 0.025887193125 V | n/a |
| D1 Bernoulli | DEVSIM B(), dBdx() vs 50-digit mpmath at 29 points | `out/g0_bernoulli.csv` | B: rel err <= 2.1e-16 (double), dBdx: 1.9e-6 at x = +-1e-10, 1.4e-11 at 1e-5 (double); <= 7.7e-17 extended | n/a |
| D2 junction 1e16/1e17 | DEVSIM equilibrium Poisson | `out/g2_conv.csv`, `out/g2_profile_*.csv` | codata: V_bi 0.7738435813 V (= U_T ln(NA ND/ni^2) to 3e-14); E_max 45319.534 V/cm (converged), 45319.180 on the plan's F11 mesh; psi(0) 0.32518395 V. parity: V_bi 0.7748970449, E_max 46539.297 | 5 meshes, ratio 3, order 2.00; finest - extrapolated 1.4e-3 V/cm (3e-8 rel) |
| D2 same-mesh check | plan prototype `figures/src/pn1d.py` on the F11 node set | `out/g2_profile_f11mesh_codata.csv` | DEVSIM and the plan's own prototype agree to 5.0e-14 V everywhere; both give E_max 45319.180 | same mesh |
| D3 diode 1e16/1e17, const mu 400/200 | DEVSIM DD, bias on p contact 0-0.8 V, 0.01 V steps, extended precision | `out/g3_d3_<mode>_<tau>.csv`, `..._slope.csv` | parity: J(0.4 V) SRH off 4.9138521e-4, tau 1e-8 1.2885509e-3, tau 1e-5 4.9218375e-4 A/cm^2. Slopes: SRH off 59.78-59.91 mV/dec (0.2-0.5 V); tau 1e-8 peak 109.22 mV/dec at 0.18 V; tau 1e-5 peak 64.69 at 0.09 V. codata: SRH off 59.70-59.84; tau 1e-8 peak 109.11 at 0.18 V | 4 meshes (135-3645 intervals, ratio 3), order 2.0, rel <= 4.8e-7 |
| D3 variants | Caughey-Thomas, Masetti (P/B), Auger (Dziewior-Schmid) as model strings, tau 1e-8, parity | `out/g3_d3_parity_tau1e-8_{ct,masetti,auger}.csv` | J(0.5 V): CT 7.1308573e-2, Masetti 7.5979740e-2, Auger 3.2290613e-2 (Auger changes 1e16/1e17 currents by <= 4e-7 rel, as expected at low injection) | as D3 |
| D4, B1 parity diode | shipped `diode_1d.py` device (0.1 um, 1e18/1e18, tau 1e-8) | `out/g3_b1_const.csv`, `out/g3_b1_const_float64.csv` | DEVSIM's own nodes, extended: 1.2059244520e-7, 1.1410028471e-6, 1.5927517197e-5, 4.4875411900e-4, 1.8155154839e-2 A/cm^2 at 0.1-0.5 V (both contacts agree to all digits). Float64 output (what the script prints): 1.1592e-7 at 0.1 V (-3.9 %), 4.48753e-4 at 0.4 V. Converged (mesh-independent): 1.2058398e-7, ..., 4.4873701e-4, 1.8154694e-2 | m = 1, 2, 4, 8, 16; the shipped mesh is 3.8e-5 (0.4 V) to 7.0e-5 (0.1 V) off the converged value |
| D4, B2 analytic | V_bi and ideality slopes | G2 and D3 rows above | V_bi to 3e-14; SRH-off slope within 0.3-0.6 % of 59.526 (codata) | |
| D4, B3 capacitor | shipped `cap1d.py`, run unmodified | `out/g4_cap1d.csv` | +-3.4515e-13 C/cm^2 = eps V/L exactly (printed to 5 decimals) | linear solution, mesh-exact |
| D5 MOS LF C-V | DEVSIM Poisson MOS (p 1e17, 10 nm, 1 um), C = dQ_gate/dV (1 mV) | `out/g5_mos_lf_{codata,parity}.csv`, `out/g5_meta.json` | codata: V_T 1.3150328 V (psi_s = 2 phi_F; formula 1.3150328); C_FB/C_ox 0.69883; LF minimum 0.2424478 at 1.1741357 V; C/C_ox within 5.8e-6 of the exact charge-integral curve at all 101 points (-2 to 3 V). parity: V_T 1.3037656, LF min 0.2374427 at 1.1637194 | 4 meshes, ratio 2, order 2.0; finest - extrapolated <= 1.6e-7 |
| D5 MOS HF C-V | not a DEVSIM equilibrium case | see "Not DEVSIM" below | | |
| D6 2D, y-uniform | DEVSIM 2D pn on G2's x nodes (M = 405) x 11 y lines | `out/g6_uniform_profile_y0.csv`, `out/g6_meta.json` | 2D minus 1D on the same x nodes: 5.6e-17 V max; spread along y 1.1e-16 V; Gauss balance 7e-14 | same nodes |
| D6 2D, lateral field | MOS strip, gates [0, 0.95] um at V_FB and [1.05, 2] um at V_FB + 1 V, 100 nm gap | `out/g6_lateral_conv.csv`, `out/g6_lateral_interface_profile.csv` | psi_s at gap centre 0.02241 V (+-2.6e-4), E_x there -15460 V/cm (+-160); psi_s under gate 2 0.6001521 V (= 1D MOS 0.6001520); Q_g2 1.341315e-11 C/cm; Gauss balance 2-3e-14 | 4 meshes, ratio 2: order 2.0 far from gate edges, order 1.06-1.12 at the gap centre (gate-edge singularity) |
| D7, B4 mobility models | Masetti + Canali (eq. 2 and Table I sets, edge field) as model strings | `out/g3_b4_*.csv`, mobility probes in `out/g3_meta.json` | diode J(0.5 V) on DEVSIM's nodes: Masetti 1.3350200e-2, +Canali eq2 1.1673424e-2, +Canali Table I 1.1920000e-2. Bars 1 um at 7 V: n Masetti 8.0787176e5, +eq2 1.3971292e5, +Table I 1.5294369e5; p Masetti 3.5738986e5, +eq2 1.0757327e5, +Table I 1.0479954e5 A/cm^2 | diode: 4 meshes, rel <= 1.5e-5; bars: uniform field, mesh-exact |
| D7 Auger on the B1 diode | model string, 1e18/1e18, tau 1e-8 | `out/g3_b1_auger.csv` | J(0.5 V) 1.8155156534e-2 on DEVSIM's nodes (+9.3e-8 rel vs no Auger); J(0.8 V) 1547.3572 | as B1 (m = 1-8) |
| D8, B5 AC | shipped `ssac_diode.py` device, sources on both contacts | `out/g8_ssac_C.csv`, `out/g8_ssac_Cf.csv`, `out/g8_meta.json` | C(0 V) 2.0872714e-7, C(0.5 V) 3.1267969e-7 F/cm^2 on DEVSIM's nodes (converged 2.0872443e-7, 3.1267592e-7); C flat from 1 Hz to 1e7 Hz. Laux sums on C: rows and columns 1.8e-11 of the largest entry; C12 = C21 to 3e-13 at 0 V | 4 meshes, order 2.0 |
| D9 studio | no numeric reference (figure regeneration, V5) | | | |

## Not DEVSIM (with the reference to use instead)

- **D1 Jacobian checker, Ruiz scaling, armijo / bank_rose damping:** algorithm unit tests; the references are the papers
  cited in ch04 and the scripts in `research/1219/guides/d03/`. DEVSIM has no equivalent output.
- **D5 HF C-V:** DEVSIM's equilibrium Poisson always lets minority carriers follow, so it gives LF only. HF needs either
  the delta-depletion / frozen-minority analytic curves (`tcad-plan/figures/src/F12_mos_cv.py`; frozen-minority numbers
  in `research/1219/guides/scripts/d5_mos_reference.py`: 0.2156 at 3 V) or a DEVSIM drift-diffusion AC run at high
  frequency, which the C-V run owns (`research/1219/cv/devsim/devsim_mos_ac.py`).
- **D6 structure-file reader and integration test:** file-format work, not a solver benchmark; see
  `research/1219/handoff/` and `research/1219/guides/scripts/d6_integration.py`.
- **D8 conductance (real part of Y):** DEVSIM's small-signal conductance carries an absolute noise of about 3e-5 S/cm^2
  on this device (at 0 V, where the true value is about 4e-9), and its row sums miss zero by 1.3e-4 relative at 0.5 V.
  Use DEVSIM only for C; test G's zero row and column sums against the code itself. Conflict C-16 (non-passive G on a
  20 um stack) is not settled by DEVSIM for the same reason.
- **D9:** nothing numeric.
