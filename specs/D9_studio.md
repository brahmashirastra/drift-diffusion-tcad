# Spec D9: studio

Status: draft from the research build guide (research/1219/guides/D9.md, Dec 19), copied into the repo by the reviewer so the repo is self-contained. Where the guide and the corrections below differ, the corrections win (research/1219/verify-report.md, "The one list").

Milestone: D9 (v1.1)

## Test rows (from tests/SPEC.md; test names there are the contract)

| test | inputs | expected | source | tol | runtime |
|---|---|---|---|---|---|
| `test_studio_pages_smoke` | Streamlit AppTest, each page | no exception; first caption contains "constants mode:" and "n_i source:" | D9-02, D9-04 | T8 | medium |
| `test_studio_b1_metric` | slider to 0.5 V | metric shows 1.8155e-02 | D9-02 | exact string | fast |
| `test_figures_reproducible` | matplotlib savefig with metadata CreationDate None | same SHA-256 twice (default metadata gives different bytes) | D9-03 | exact | fast |
| `test_figures` | F10-F14 scripts from a clean checkout | regenerate; caption conditions diff-checked | V5 | T6 | slow |

---

## Added from the contacts, traps and mesh runs (finished after the first draft)

**Contacts (D3 ohmic; Schottky and surface recombination are beyond v1.0, listed for when they land).** Source:
`contacts-report.md` sec. 3, own calc `contacts/ohmic_calc.out` agreeing with DEVSIM to 10 digits.

| test | inputs | expected | source | tol | runtime |
|---|---|---|---|---|---|
| `test_ohmic_contact_values` | parity constants, N = +1e20, -1e18, 0 | n 1e20, p 1.0, psi +0.596074650 V; n 100, p 1e18, psi -0.476859720 V; n = p = 1e10, psi 0 | contacts sec. 3.1 | T2 | fast |
| `test_ohmic_contact_equilibrium` | contact node at 0 V | zero current and zero space charge to 1e-6 of \|C\| | same | as stated | fast |
| `test_schottky_iv` (later) | n-Si 1e16, 3 um, phi_B 0.8 V, A** 110, eps 11.1 | +0.05 V 1.95681e-6, +0.20 V 7.35244e-4, -1.0 V -3.48990e-7 A/cm2; \|J(0)\| < 1e-12 | contacts sec. 3.2 (DEVSIM within 0.3-0.6 %) | 1 % | fast |
| `test_surface_recombination` (later) | n+p diode, N_A 1e16, 0.4 V, S = 0, 1e3, 1e4, 1e5 cm/s | J(S) - J(ohmic back) = -8.66968e-5, -7.92542e-5, -4.47103e-5, -8.34362e-6 A/cm2 | contacts sec. 3.4 | 1 % | fast |
| `test_symmetry_edge` | device mirrored about its symmetry plane | identical node values on both halves | contacts sec. 3.5 | T6 | fast |

**Oxide charge and interface traps (D5, non-ideal stacks).** Source: `traps-report.md` sec. 4.

| test | inputs | expected | source | tol | runtime |
|---|---|---|---|---|---|
| `test_qf_shift_every_psi` | D5 stack, Q_f 1e11 cm-2 | shift -46.398 mV at every psi_s | Sze eq. 62 (read), own calc | 1e-4 rel | fast |
| `test_dit_uniform` | D_it 1e12 cm-2 eV-1, full gap, 20 levels | +193.4 mV at psi_s = 2 phi_F; -193.2 mV at 0 | Nicollian eq. 7.15; DEVSIM agrees to 0.06 mV | 0.1 mV | fast |
| `test_dit_quadrature` | 4 vs 20 levels | 4 levels off by > 10 mV; 20 within 0.1 mV | DEVSIM run | as stated | fast |
| `test_mobile_ion_centroid` | N_m 2e10 at Si side, mid-oxide, gate | -9.28, -4.64, 0 mV | Gauss law, own calc | 1e-4 rel | fast |
| `test_charge_units_refused` | Q_f without units | error | suite units rule | T8 | fast |

**Mesh (D6).** Source: `mesh-report.md` sec. 7, scratch device (2 x 1 um, p 1e16, masked donor implant 1e14).

| test | inputs | expected | source | tol | runtime |
|---|---|---|---|---|---|
| `test_mesh_check_refuses` | a jittered mesh (0.25 cell) | refused (obtuse triangles, negative couplings) | mesh sec. 7 | T8 | fast |
| `test_mesh_areas` | any accepted mesh | node areas sum to the device area to 1e-12; every coupling > 0 | mesh `check.py` | T6 | fast |
| `test_tensor_vs_triangle_split` | same lines | identical to 1e-12 relative | mesh sec. 7 | T6 | fast |
| `test_2d_devsim_scratch` | uniform 20 nm lines | Q+ 8.434481275119 pC/cm, C 3.0643021231 pF/cm | DEVSIM run (mesh) | 1e-10 rel | fast (fixture) |
| `test_interface_devsim` | 10 nm oxide, gate over the mask edge | gate charge -2.691640586101 pC/cm at 0 V, 13.88295419327 at 1 V | DEVSIM run (mesh sec. 5) | 1e-10 rel | fast (fixture) |
| `test_mesh_convergence_rule` | graded rule beta 0.25, cap 6.25 nm | Q+ within 0.2 %, C within 0.1 % of 8.95 pC/cm / 3.089 pF/cm | mesh summary table | as stated | slow |
| (do not gate) contact charge at an ohmic contact | 40 -> 2.5 nm | -1.03 ... -1.87 pC/cm, not converged; use integrated charge or terminal current instead | mesh pitfall 6 | - | - |

The golden run (`research/1219/golden/`) is writing DEVSIM reference CSVs with meta files for the plan's benchmarks;
when it finishes, the fixture paths in this spec should point there, with `tests/devsim/fixture_*.json` kept as the
independent cross-check.

---

## Build guide (verbatim, process notes removed)

Plain summary: the studio adds no physics, so there is little to research. Two facts make it easy to build and test:
Streamlit's built-in test runner can drive a page headlessly (a stub page and test pass here on Streamlit 1.68.0),
and figure files are only byte-identical between runs if the PDF creation date is switched off.

Milestone (ch05 tab:ms-dev): "(v1.1) Streamlit studio | figure and demo regeneration | V5". Spec: ch04 sec
dd-studio (six pages; reads result files, never calls the solver; every page prints constants mode and n_i source)
and `test_figures.py` (F10-F14 regenerate from a clean checkout; output diff-checked).

## 1. What D9 delivers
1. `studio/app.py` plus one file per page: structure browser, equilibrium, bias sweep, C-V, mobility explorer,
   convergence (ch04 list).
2. A loader layer `studio/io.py` that reads the result HDF5 + JSON pair (ch04 Public API: results serialise like
   inputs) and returns plain arrays plus the provenance dict.
3. `tests/test_studio.py` (AppTest, below) and `tests/test_figures.py` (byte or tolerance diff).

## 2. Page -> data map (what each page reads)

| Page | Reads | Shows | Provenance line |
|---|---|---|---|
| Structure browser | `structure.h5` (D6 reader) | doping and regions | producer, version, parameter-set names |
| Equilibrium | `solve_equilibrium` result | bands, field, charge; toggle numerical vs the two depletion estimates | constants mode, n_i source |
| Bias sweep | `solve_bias` result list | I-V with 59.5 and 119 mV/dec guides, local slope, band diagram at slider bias | same + mobility model, dopant |
| C-V | `mos_cv` result | LF and HF with V_FB, C_min, V_T marked (ch04 tab:dd-mos) | same |
| Mobility explorer | no solver result: evaluates the mobility functions directly | four models, dopant named | parameter-set names (C-07, C-40d) |
| Convergence | residual history stored in each result | per-Newton-step norms, t_k, K_k | solver options |

The mobility explorer is the one page that calls package code (pure functions, no solve); that keeps the "never
calls the solver" rule. With D7 and D8 done, add a high-field tab (Canali eq2 vs Table I, `mobility_ref.py` values)
and an AC tab (G and C vs f from the D8 result file).

## 3. Versions and pinning (checked 2026-12-19)
- streamlit 1.68.0 is the newest on PyPI (`pip index versions streamlit`); h5py 3.16.0; plotly 7.2.0 (if used).
- Pin exact versions in an optional extra, e.g. `pip install drift-diffusion-tcad[studio]`, so the core install
  stays light (maintainer preference for a light install, recorded 2026-12-02).

## 4. Tests

T1 page smoke test with `streamlit.testing.v1.AppTest` (run here: `scripts/d9/test_studio_stub.py`, 1 passed on
Streamlit 1.68.0, 1.0 s). Pattern:

    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file('studio_stub.py').run(timeout=30)
    assert not at.exception
    assert 'constants mode: devsim_parity' in at.caption[0].value
    at.slider[0].set_value(2).run()
    assert at.metric[0].value == '1.8155e-02'

Use one such test per page: it checks the page runs, prints provenance, and reads values from the saved file. The
stub's numbers are DEVSIM's B1 currents at 0.3-0.5 V with constant mobility (D7 guide table), so the stub doubles
as a fixture.

T2 figure regeneration (V5). A matplotlib PDF is not byte-stable by default: two saves 1 s apart gave different
SHA-256, the same with `metadata={'CreationDate': None}` (`scripts/d9/fig_repro.out`, matplotlib 3.11.2). Rules:
save every figure with `metadata={'CreationDate': None}` (or set SOURCE_DATE_EPOCH), fix the font set, and compare
either bytes (same machine and library versions) or the caption file's numbers plus a raster diff with a tolerance
(across machines). ch04 says "output diff-checked"; say which of the two in the test.

T3 provenance: every page's first caption contains "constants mode:" and "n_i source:" (grep over AppTest output).

## 5. Pitfalls
- AppTest runs the script top to bottom per interaction; keep file reads behind `st.cache_data` keyed on the file
  path and its modification time, or tests will be slow on large results.
- Never import the solver in a page module (an import-lint test: grep `studio/` for `solve_`).
- Streamlit changes APIs between minor releases; pinning plus T1 catches it.

## 6. DEVSIM and other references
Not applicable: DEVSIM has no GUI; its examples write Tecplot or VTK files (`write_devices(type="tecplot")` in
`examples/diode/diode_1d.py`). If you want a viewer for DEVSIM parity runs, read those files into the same loader.

## 7. Open questions, each with a default
1. Plot library: matplotlib (default, same as the figure scripts, so the studio and the PDFs match) or plotly
   (interactive zoom).
2. Byte diff or tolerance diff for V5: byte diff in CI on a pinned image (default), tolerance diff locally.
