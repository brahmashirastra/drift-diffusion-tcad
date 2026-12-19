# NOTES d6-2d (D6: 2D mesh, 2D Poisson, 2D remap, 2D drift-diffusion)

Plain summary: the 2D solver matches DEVSIM to 15 digits on every case we have a DEVSIM number for (equilibrium,
oxide interface with the field along it, and a real 2D diode under forward bias), so 2D device work can build on it.

## Ready to merge (branch build/d6-2d)
| Module | What | Owner files |
|---|---|---|
| `mesh/grid2d.py` | `Mesh2D(x, y, material)` tensor grid, material per cell (nx-1, ny-1), None = void; half-face (arithmetic) permittivity rule; `graph()`, `graph_from_triangles()` (signed circumcentric couplings), `check_graph`/`check_mesh` (refuse obtuse/negative couplings, area sum, slivers, forced lines), graded rule `place_lines`/`rule_spacing`/`graded_lines` (mesh-report s7) | new |
| `structure2d.py` | `Contact2D(name, nodes, kind="ohmic"/"gate", phi_mi)`, `Device2D(mesh, Nd, Na, contacts, Qf, semiconductor, eps_r)`, `Result2D` | new (lead may re-export from `structure`) |
| `poisson/equilibrium2d.py` | `solve_equilibrium_2d(device, consts, gate_bias=None, tol=1e-12, bias=None, phi_n=0, phi_p=0, ...)`, `gate_charge`, `space_charge`, `Poisson2D`, `laplacian` | new |
| `mesh/remap2d.py` | `remap_2d` (layout "yx" file / "xy" device, built on d2's `overlap_matrix`), `dose_2d`, `depth_dose`, `check_dose_2d` (two-part check), `check_junction_2d`, `remap_doping_2d` | new (INTERFACE named `mesh.remap.remap_2d`; lead: add `from .remap2d import remap_2d` to remap.py, or update INTERFACE) |
| `dd/assemble2d.py`, `dd/solve2d.py` | `DDSystem2D` (same method names as `DDSystem1D`, so `dd.newton.newton_solve` and `resolve_models` are reused unchanged), `solve_bias_2d`, `sweep_2d`; oxide nodes carry psi only; gate and ohmic contacts; minority-current estimator generalised to 2D | new |

Gate convention: psi_gate = V - phi_mi, phi_mi = metal work function minus Si intrinsic-level work function (midgap
metal = DEVSIM oxide contact = 0). For a work-function difference phi_ms: `phi_mi_from_phi_ms(phi_ms, C_bulk, consts)`
gives psi_gate = V_G - phi_ms + psi_bulk (referee fix 1).
Axes: x lateral, y depth, node arrays [ix, iy] (INTERFACE sec. 3 shape). `remap_2d(..., layout="yx")` takes the
schema-1.1 file arrays [n_y, n_x] directly.

## Tests (all pass; numbers measured this round)
- `tests/test_poisson2d.py` (SPEC D6): test_2d_equals_1d (max 4e-15 V vs an independent 1D Newton in the test;
  V_bi to 1e-9), G6 golden uniform (DEVSIM 2D on G2's 405 sinh nodes, 1e-12 V), test_mms_poisson2d_interface
  (order 1.9988), test_harmonic_rule_rejected (order 1.053), test_parallel_dielectric (exact to 1e-12 for 2-32 rows;
  1.380600e-12 F/cm T2), test_gauss_law_2d, test_2d_devsim_parity (2959 and 4355 nodes: 3.7e-15 and 2.2e-15 V, src
  charge 1e-12 rel), G6 lateral strip (gate-2 charge 3e-16 rel vs DEVSIM m = 1; m = 2, 4 values to 1e-12),
  lateral convergence order (2.0 under gate 2, 1.06 at the gap centre; verify list A).
- `tests/test_mesh2d.py` (SPEC "Mesh (D6)"): test_mesh_check_refuses (jitter 0.25: refused, signed and abs),
  tensor faults (slivers, off-line forced lines, growth cap), test_mesh_areas (3 meshes incl. oxide + void),
  test_tensor_vs_triangle_split (operator identical to 1e-12, both diagonals), test_2d_devsim_scratch (Q+ and C to
  1e-10), test_interface_devsim (gate charge -2.691640586101 / 13.88295419327 pC/cm, 4e-14 / 7e-14 rel; harmonic values
  also reproduced), test_mesh_convergence_rule (62345 nodes, 9 s, marked medium).
- `tests/test_remap2d.py`: identity exact; dose 1e-12 (3 device grids, numpy trapezoid as the independent dose);
  column = d2's 1D remap; two-part dose check incl. refusals; junction guard.
- `tests/test_dd2d.py` (proposed SPEC rows): 2D extrusion of the D3 diode = DEVSIM extended table (T9a) and = 1D
  solver to 1e-12; **true 2D diode vs DEVSIM 2.13.0 extended precision: currents 0.2-0.6 V within 4e-15 rel, psi
  1.7e-16 V, n 1e-14 rel**; Kirchhoff; gated device with oxide and Q_f: zero bias = 2D Poisson to 1e-12 V; Jacobian
  Taylor ratios 4; **gated device with oxide vs DEVSIM extended precision: gate charge 2e-16, drain current 1.4e-13
  (V_G 1.5, V_D 0.1 and 0.5 V), psi 1e-15 V**; default codata ModelSet (Masetti) 2D = 1D to 1e-12; refusals
  (Canali/Klaassen not in 2D v1).
- Fixtures: `tests/data/devsim/d6_*.json` (made by `scripts/make_d6_fixtures.py` from research/1219 runs) and
  `d6_dd2d_scratch.json` (made by `benchmarks/devsim/d6_dd2d_devsim.py`, DEVSIM 2.13.0, 26 s), `d6_mos2d.json`
  (`benchmarks/devsim/d6_mos2d_devsim.py`, 6 s).

- `tests/test_mms_dd2d.py`: 2D drift-diffusion manufactured solution (psi, n, p in x and y, SRH; SymPy sources):
  order 1.95/1.96/1.97 uniform (N 32-128) and 2.001/2.000/2.000 on a nested sinh-graded family.
- `tests/test_integration_2d.py` (SPEC integration rows for 2D files): writer -> reader -> `device2d_from_structure`
  -> 2D Poisson vs DEVSIM extended precision on the same graded mesh (10137 nodes): **4.0e-15 V**, source charge
  1.4e-15 rel (guide: 2.1e-14); real implant 2D file mask2d_B: dose round trip 1e-12 and sidecar check, also on a
  refined mesh; 2D junction file: V_bi 0.77384 V (T2) and 2D = 1D chain (to_device1d + solve_equilibrium_1d) to
  1e-12 V.
- New `structure2d.device2d_from_structure(structure, mesh=None, contacts=..., gate=None, Qf=None)`: d9-handoff's
  `Structure.to_device2d(**kw)` can simply `return device2d_from_structure(self, **kw)` (it currently raises
  NotImplementedError and imports Device2D from the wrong module).

## SPEC / plan points with evidence (not blockers)
0. **DEVSIM 2.13.0 contact-on-interface artefact (new finding).** When an ohmic contact lies on a
   continuous-potential Si/SiO2 interface (oxide covering the contact edge), DEVSIM does not tie the oxide-side node
   to the contact potential: with oxide over the whole top of the gated device, the oxide node at each source/drain
   contact node floated 1.88 mV (source) and -1.96 mV (drain) off the silicon contact potential at V_G 1.5, V_D 0.5 V
   (benchmarks/devsim/d6_mos2d_devsim.py variant, printed node by node). Our shared-node treatment keeps them equal
   (the physical answer: one metal, one potential). Effect: drain current 2.9e-8 relative, gate charge 1.9e-8 here,
   below any result's uncertainty, but it breaks a 1e-9 parity test. The parity fixture keeps the oxide off the
   contacts (then agreement is 1.4e-13 on current, 2e-16 on gate charge). Anyone writing DEVSIM MOSFET references
   (D5/D8 2D, studio examples) should keep contacts off oxide interfaces or expect this.
1. The interface-parity numbers (-2.691640586101 pC/cm etc.) were made with eps0 = 8.8541878128e-14 (CODATA 2018,
   mesh/scripts/scratch2d.py and interface2d.py), not codata2022's 8.8541878188e-14. With the codata2022 value the
   charges move by about 7e-10 relative, above the 1e-10 gate. The tests set the 2018 eps0 explicitly and say why.
   Same for test_2d_devsim_scratch. Suggest the SPEC rows name the eps0 used.
2. mesh-report check "growth ratio <= r_max + 1e-9" is not met by its own `place_lines` rule: neighbour ratios reach
   1.28 for r_max 1.25 (Lipschitz envelope is continuous, cells are integrated). No result moves; the test gates 1.3.
3. d2's `remap_1d` (cumulative-integral form) carries about 1e-11 relative round-off on tail values 1e3 below the
   peak (the overlap-matrix form used in 2D is exact). Changes nothing beyond uncertainty; noted only.
4. SPEC D6 equilibrium rows are all here; the reader rows (test_reader_*, test_integration_*) belong to d9-handoff.
   `remap_doping_2d` and `Device2D` are what `Structure.to_device2d` should call.

## Interface requests (also on BOARD)
- conftest: `os.environ.setdefault("DEVSIM_MATH_LIBS", "liblapack.so.3:libblas.so.3")` before `import devsim`, or
  DEVSIM never loads here and every devsim-marked test is skipped (it prints a library error on every run).
- Re-export `Device2D, Contact2D, Result2D` from `structure`, and `remap_2d` from `mesh.remap`; top-level
  `solve_equilibrium` could dispatch on Device2D.
