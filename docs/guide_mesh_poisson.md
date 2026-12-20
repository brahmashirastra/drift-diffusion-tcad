# D2 as built: 1D mesh, dose-keeping remap, equilibrium Poisson

What this part of the package does, in the order you use it. Units: cm, V, cm^-3. Every example below runs as a test
(`tests/test_docs_d2.py`).

## 1. Make a mesh

Abrupt junction: let the doping rule place the lines and put the step between two nodes.

```python
import numpy as np
from drift_diffusion_tcad.constants import get_constants
from drift_diffusion_tcad.mesh import grid1d as g

c = get_constants("codata2022")
mesh = g.graded_mesh(-2e-4, 2e-4, lambda x: np.where(x < 0, 1e16, 1e17), steps=[0.0], consts=c)
g.check_mesh_1d(mesh)              # refuses slivers, growth > 1.25, volumes that do not add up
g.check_steps_off_nodes(mesh.x, [0.0])   # refuses a node on the step
```

The rule: spacing h = min(h_max, 0.25 N/|dN/dx|) with N = N_D + N_A, cap h_max = 0.25 L_D at the lightest doping
(10 nm at 1e16), neighbouring cells within 1.25x. The cell around an abrupt step is 0.25 L_D of the heavier side
(3.3 nm at 1e17); pass `h_step=` to change it. Other constructors: `sinh_mesh`, `junction_mesh(a, b, xj, h_min,
ratio, h_max)`, `refine(mesh, k)` (nested), `jitter(mesh, frac, seed)` (tests only), `plan_sinh_nodes` and
`sinh_nodes` (the plan's and the DEVSIM golden node families).

Why the step goes between nodes: with a node on the step, the largest edge field converges at order 1 only (the
potential is still order 2). Between nodes, the edge at the step carries the peak field at order 2, and our node
doping equals DEVSIM's.

## 2. Put doping on the nodes

```python
nd = g.node_doping(mesh, lambda x: np.where(x < 0, 0.0, 1e17))
na = g.node_doping(mesh, lambda x: np.where(x < 0, 1e16, 0.0))
```

`node_doping` gives each node its control-volume value with the doping lumped like the carriers: f(x_i) on every
node, except a node that sits on a step, which gets the half-volume-weighted mean of the two sides. Do not integrate
a smooth profile exactly over the cells (`cv_integral_doping`): with carriers lumped that is about 10x less accurate.

## 3. Doping from a process file (refine first, then remap)

```python
from drift_diffusion_tcad.mesh import remap as rm

xp = np.linspace(0.0, 1e-4, 1001)                                       # producer grid, 1 nm
nd_p = 5e14 / (np.sqrt(2 * np.pi) * 2e-6) * np.exp(-(xp - 5e-6) ** 2 / (2 * (2e-6) ** 2))
na_p = np.full_like(xp, 1e16)
dev_mesh = g.profile_mesh(xp, nd_p, na_p, consts=c)                     # lines from the profile's shape
dop = rm.remap_doping(xp, nd_p, na_p, dev_mesh.x)                       # donors and acceptors separately
assert abs(dop.provenance["donors"]["dose_new"] / dop.provenance["donors"]["dose_old"] - 1) <= 1e-12
```

The remap reads the producer's node values as control-volume averages, so its dose (equal to the trapezoid dose)
is kept to round-off. `remap_doping` also refuses a remap that moves a junction by more than one local cell or loses
one; dose alone does not catch a smeared tail, so refine the device grid to the profile first. 2D tensor grids:
`remap_tensor(C[y, x], y_old, x_old, y_new, x_new)`.

## 4. Solve equilibrium Poisson

```python
from drift_diffusion_tcad.poisson import equilibrium1d as eq
from drift_diffusion_tcad.structure import Contact, Device1D

dev = Device1D(mesh, nd, na, [Contact("p", 0), Contact("n", mesh.n_nodes - 1)])
res = eq.solve_equilibrium_1d(dev, c)
drop = res.state.psi[-1] - res.state.psi[0]          # 0.7738436 V = V_bi
E_edge = eq.face_field(res, dev)                     # V/cm on edge midpoints
assert abs(drop - eq.vbi(dev, c)) < 1e-12
assert abs(np.abs(E_edge).max() / 45319.534 - 1) < 1e-3   # exact 45319.534 V/cm; 398 nodes give +4.4e-4
```

Newton on psi with an Armijo line search from the charge-neutral guess; it stops when the update is below 1e-12 U_T
and the residual below 1e-12 of the largest flux term, else raises `ConvergenceError`. A wild `psi0` is clamped into
the band of charge-neutral potentials first (maximum principle). Contacts: ohmic psi = U_T asinh(C/2n_i); gate
psi = V_G - phi_ms + psi_bulk (`gate_bias={"gate": V}`), with SiO2 edges and `Device1D.Qf` at the interface node.

Fields: `face_field` is the edge field. At a node that sits on a junction use `gauss_field(res, dev, c, node)`
(discrete Gauss law, order 2). `poisson_residual(psi, dev, c, phi_n, phi_p)` returns the residual and Jacobian for
reuse; a contact's row equals minus that contact's charge (gate: F[0] = -Q_G).

## 5. What is checked (tests)

DEVSIM node potentials on its own nodes to 1e-12 V in both constants modes (five mesh levels and the plan's mesh);
exact peak field 45319.534 V/cm (derived without a mesh) within 1e-4; order 2 for the potential and the Gauss field;
manufactured solutions on uniform, graded and jittered meshes; dose kept to 1e-16; 1e14-1e20 junctions; the same
potential as the MOS (D5) and drift-diffusion (D3) solvers; a 2D process file through the reader and the 2D solver vs
DEVSIM on 12960 nodes (2e-14 V).
