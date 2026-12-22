# Silicon device simulation: drift-diffusion, MOS C-V and AC (`drift-diffusion-tcad`)

Python package for silicon devices: p-n diodes, MOS capacitors and 2D structures. It solves Poisson's equation and the
electron and hole drift-diffusion equations with the box method, Scharfetter-Gummel fluxes and a damped Newton
iteration, and returns band diagrams, carrier densities, I-V and C-V curves and small-signal admittance. Each model is
a named set from one source; inputs outside a source's range are refused, not extrapolated. On the same mesh the
results agree with DEVSIM 2.13 to about $`10^{-12}`$, and they are compared with measured mobility (Sproul and Green
1991) and C-V (Berman and Kerr 1974). The package is the device stage of a three-repository suite: it reads the
structure files the oxidation and implant repositories write.

<p align="center"><img src="docs/figures/demo_diode_bias.gif" width="100%" alt="A p-n diode swept from reverse to forward bias"></p>

The $`10^{16}/10^{17}\ \mathrm{cm^{-3}}`$ diode swept from −1 V to +0.65 V: band edges and quasi-Fermi levels, which
split by the applied bias; electron and hole densities; the bias point on the I-V curve. Constant mobility, SRH
lifetime $`10^{-8}`$ s.

**Live demo:** [brahmashirastra.github.io/drift-diffusion-tcad](https://brahmashirastra.github.io/drift-diffusion-tcad/).
Pyodide runs this package in the page. Each tab calls one function of `drift_diffusion_tcad.views`; the Validation tab sets every
published measurement beside the package, point by point.

<p align="center"><img src="docs/figures/live_page.png" width="100%" alt="The live page: conditions, plot, deviation from measurements and results"></p>

**Suite:** [oxidation](https://github.com/brahmashirastra/deal-grove-thermal-oxidation) ·
[implant](https://github.com/brahmashirastra/ion-implantation-ted-simulator) · device (this repository).

## Install

```bash
pip install git+https://github.com/brahmashirastra/drift-diffusion-tcad
```

Python 3.10-3.13; installs numpy and scipy. Extras: `[plot]` (matplotlib), `[io]` (h5py, to read structure files),
`[studio]` (Streamlit viewer), `[interactive]` (matplotlib, ipywidgets, for `examples/notebooks/`). From a checkout,
`pip install -e ".[dev]"` adds pytest, ruff and the rest the tests need. DEVSIM is not needed: its results are stored
in `tests/data/devsim/`.

## Quick start

A p-n diode at equilibrium and under forward bias:

```python
import drift_diffusion_tcad as ddt
from drift_diffusion_tcad.dd import constant_models, plan_diode, sweep
from drift_diffusion_tcad.poisson.equilibrium1d import vbi

c = ddt.get_constants("codata2022")              # or "devsim_parity" to compare with DEVSIM
dev = plan_diode(801, junction="node")          # abrupt p-n diode: 1e16 / 1e17 cm^-3, 4 um long
eq = ddt.solve_equilibrium(dev, c)
print(f"built-in voltage {vbi(dev, c):.5f} V, potential drop {eq.state.psi[-1] - eq.state.psi[0]:.5f} V")

for r in sweep(dev, "anode", [0.2, 0.4, 0.6], c, models=constant_models(tau=1e-8)):
    print(f"V = {r.bias['anode']:.1f} V   J = {r.current['anode']:.3e} A/cm^2")
```

```text
built-in voltage 0.77384 V, potential drop 0.77384 V
V = 0.2 V   J = 1.189e-05 A/cm^2
V = 0.4 V   J = 1.330e-03 A/cm^2
V = 0.6 V   J = 1.288e+00 A/cm^2
```

A MOS capacitor:

```python
import numpy as np
from drift_diffusion_tcad import get_constants, mos_cv
from drift_diffusion_tcad.mos.analytic import MOSStack
from drift_diffusion_tcad.mos.quasi_static import threshold_voltage

c = get_constants("codata2022")
stack = MOSStack(t_ox=10e-7, N_sub=1e17, sub_type="p")   # 10 nm oxide on p-type 1e17 silicon (cm)
cv = mos_cv(stack, np.linspace(-2, 3, 51), c)
print(f"C_ox = {cv.C_ox * 1e6:.4f} uF/cm^2, V_T = {threshold_voltage(stack, c):.4f} V")
print(f"LF minimum {min(cv.C_lf) / cv.C_ox:.3f} C_ox, HF in inversion {cv.C_hf[-1] / cv.C_ox:.3f} C_ox")
```

```text
C_ox = 0.3453 uF/cm^2, V_T = 1.3151 V
LF minimum 0.244 C_ox, HF in inversion 0.219 C_ox
```

(The minimum on this 0.1 V grid; Figure 6 resolves it at 0.2424 $`C_{ox}`$.) A model used outside its source's range
raises `RefusalError`:

```python
from drift_diffusion_tcad.errors import RefusalError
from drift_diffusion_tcad.physics.models import ModelSet

for call in (lambda: ddt.get_constants("codata2022", T=2000.0),
             lambda: sweep(dev, "anode", [float("nan")], c),
             lambda: sweep(dev, "anode", [0.3], ddt.get_constants("codata2022", T=400.0),
                           models=ModelSet(mobility="masetti"))):
    try:
        call()
    except RefusalError as e:
        print("refused:", e)
```

```text
refused: temperature 2000.0 K outside (0, 1687.0) K
refused: bias on 'anode' is not finite
refused: masetti is a 300 K fit; T = 400.0 K refused (choose 'klaassen')
```

Units: cm, V, s; densities in $`\mathrm{cm^{-3}}`$, current density in $`\mathrm{A/cm^2}`$ (1D) and A/cm (2D). The
potential $`\psi`$ is measured from the intrinsic level. Every result records its constants mode, $`n_i`$ source,
models and stopping figures.

Also: five worked scripts in [`examples/`](examples/) (diode, MOS capacitor, AC capacitance, process file to device,
2D potential); `python -m drift_diffusion_tcad run examples/diode_B30k.yaml` runs a device recipe from a process file;
`streamlit run src/drift_diffusion_tcad/studio/app.py` opens a viewer with a live playground.

## Models

[`docs/models.md`](docs/models.md) gives the equations, numerics, validation and limits of each module;
[`docs/parameter_sets.md`](docs/parameter_sets.md) lists every named set with source and range.
`scripts/make_figures.py` draws every figure (PNG, and PDF in `docs/figures/pdf/`) and recomputes and checks each
caption number on every run; `scripts/make_demos.py` draws the GIFs.

### Equations

```math
\nabla\cdot(\varepsilon\nabla\psi) = -q\,(p - n + N_D^+ - N_A^-), \qquad
\nabla\cdot\mathbf J_n = qR, \qquad \nabla\cdot\mathbf J_p = -qR
```

```math
\mathbf J_n = q\mu_n\,(n\mathbf E + U_T\nabla n), \qquad \mathbf J_p = q\mu_p\,(p\mathbf E - U_T\nabla p), \qquad U_T = kT/q
```

Boltzmann statistics; $`R = R_\mathrm{SRH} + R_\mathrm{Auger} + R_\mathrm{rad}`$. On each mesh edge the current is the
Scharfetter-Gummel flux (Scharfetter and Gummel 1969), with the Bernoulli function $`B(x) = x/(e^x - 1)`$:

```math
J_{n,i+1/2} = \frac{q\,\mu_n U_T}{h}\left[n_{i+1}\,B\!\left(\frac{\psi_{i+1} - \psi_i}{U_T}\right) - n_i\,B\!\left(\frac{\psi_i - \psi_{i+1}}{U_T}\right)\right]
```

The unknowns $`\psi, n, p`$ are scaled (Markowich) and solved together by Newton's method with Armijo or Bank-Rose
damping and bias continuation.

| kind | sets | default |
|---|---|---|
| constants | `codata2022` (CODATA 2022, $`\varepsilon_{Si}`$ 11.7), `devsim_parity` (DEVSIM's constants, $`\varepsilon_{Si}`$ 11.1); never mixed | `codata2022` |
| low-field mobility | `constant`, `caughey_thomas` (300 K), `masetti` (300 K), `arora`, `klaassen` | `masetti` |
| field mobility | `none`, `canali` (sets `eq2`, `tableI`) | `none` |
| recombination | SRH (constant or `selberherr1/2/3/5` doping-dependent lifetimes), Auger, radiative | SRH |
| band-gap narrowing | `none`, `klaassen`, `slotboom` (each needs its own $`n_i`$) | `none` |
| contacts | ohmic, Schottky (thermionic emission), MOS gate, circuit | ohmic |

### Equilibrium

<p align="center"><img src="docs/figures/F11_pn_equilibrium.png" width="100%" alt="p-n junction at equilibrium"></p>

**Figure 1.** Abrupt p-n junction, $`N_A = 10^{16}`$, $`N_D = 10^{17}\ \mathrm{cm^{-3}}`$, zero bias
(`poisson.equilibrium1d`, 1201 graded nodes, `codata2022`). (a) Band edges, intrinsic level and the flat Fermi level.
(b) Field from the solver and two depletion-approximation triangles: the plain one at $`V_{bi}`$, and the one
corrected by $`2kT/q`$ for the majority-carrier tails, which the solution follows. The potential drop equals
$`V_{bi} = 0.77384`$ V to the printed digits; the peak field from Gauss's law, 45 322 V/cm, is within $`10^{-4}`$ of the
plan's 45 319.5 V/cm. [PDF](docs/figures/pdf/F11_pn_equilibrium.pdf)

### Drift-diffusion in 1D

<p align="center"><img src="docs/figures/F15_junction_forward_bias.png" width="100%" alt="Junction at forward bias"></p>

**Figure 2.** The same diode at 0.6 V (`dd.sweep`, constant mobility 400/200 $`\mathrm{cm^2/V\,s}`$, SRH
$`\tau = 10^{-8}`$ s). (a) Quasi-Fermi levels, split by exactly 0.6 V. (b) Electron and hole densities against the net
doping: minority carriers injected on both sides. (c) Field. (d) Electron and hole currents; their sum is constant to
$`4\times10^{-9}`$ (continuity). Shaded: depletion region. [PDF](docs/figures/pdf/F15_junction_forward_bias.pdf)

<p align="center"><img src="docs/figures/F13_ideality.png" width="100%" alt="Diode ideality"></p>

**Figure 3.** I-V of the 4 µm plan diode without recombination and with SRH at $`\tau = 10^{-8}`$ s (a), and the local
slope $`dV/d\log_{10}J`$ (b) against 59.5 mV/decade ($`n = 1`$) and 119 mV/decade ($`n = 2`$). Without SRH the slope
stays within 0.6 % of 59.5 mV/decade over 0.2-0.5 V; with SRH it peaks at 109.1 mV/decade where depletion-region
recombination dominates. [PDF](docs/figures/pdf/F13_ideality.pdf)

### Mobility

<p align="center"><img src="docs/figures/F14_mobility.png" width="71%" alt="Low-field mobility"></p>

**Figure 4.** Low-field mobility at 300 K against total doping (`physics.mobility`): Masetti, Severi and Solmi 1983 for
electrons in P- and As-doped and holes in B-doped silicon, and Caughey and Thomas 1967.
[PDF](docs/figures/pdf/F14_mobility.pdf)

<p align="center"><img src="docs/figures/F20_mobility_measured_and_field.png" width="100%" alt="Mobility against measured data and at high field"></p>

**Figure 5.** (a) Klaassen's model (set `species`, lines) against Sproul and Green's measured minority-electron
mobility (1991 Table I, points with printed uncertainties) at 275-375 K: $`\chi^2/N = 0.16`$. Masetti is a 300 K fit
and is refused elsewhere. (b) Drift velocity against field, Canali `eq2` at 300 K: electrons saturate near
$`10^7`$ cm/s, holes near $`8\times10^6`$ cm/s; dotted: $`v = \mu E`$.
[PDF](docs/figures/pdf/F20_mobility_measured_and_field.pdf)

### MOS capacitor

<p align="center"><img src="docs/figures/demo_mos_gate.gif" width="100%" alt="MOS gate sweep"></p>

A 10 nm oxide on p-type $`10^{17}`$ silicon, gate swept from −2 V to +3 V: bands through accumulation, depletion and
inversion; surface holes, then electrons; the point on the low-frequency C-V curve.

<p align="center"><img src="docs/figures/F12_mos_cv.png" width="49%" alt="MOS C-V"></p>

**Figure 6.** Quasi-static C-V of that capacitor (`mos.quasi_static`): low frequency, and high frequency by Brews' rule.
$`C_{ox} = 0.3453\ \mu\mathrm{F/cm^2}`$, $`V_T = 1.3150`$ V (closed form and numerical); low-frequency minimum
0.2424 $`C_{ox}`$ at 1.174 V. [PDF](docs/figures/pdf/F12_mos_cv.pdf)

<p align="center"><img src="docs/figures/F18_mos_measured_and_charge.png" width="100%" alt="MOS against measured data and charge"></p>

**Figure 7.** (a) Berman and Kerr's measured high-frequency C-V (n-type, 100 kHz, 521 µm gate; Nicollian and Brews
1982, Fig. 4.27) against this package with two stated calibrations: $`t_{ox}`$ from the accumulation point (532.7 Å)
and one rigid flat-band shift (−0.353 V). Every point within 0.5 % of $`C_{ox}`$. (b) Electron (thick) and hole (thin)
densities near the surface of the 10 nm, $`10^{17}`$ capacitor in accumulation, depletion and inversion. (c) Band edges
against the body Fermi level. [PDF](docs/figures/pdf/F18_mos_measured_and_charge.pdf)

### AC small-signal

The AC solve linearises the DC state and solves $`(\mathbf J + i\omega\mathbf M)\,\delta\mathbf u = \mathbf b`$ for the
admittance $`Y = G + i\omega C`$.

<p align="center"><img src="docs/figures/F19_mos_cv_frequency.png" width="71%" alt="C-V against frequency"></p>

**Figure 8.** The MOS capacitor from the full AC solve (`ac.mos_ac.mos_ac_cv`, $`\tau = 10^{-6}`$ s) at six
frequencies. In inversion the capacitance falls from the low- to the high-frequency value between about $`10^{-3}`$ and
$`10^{-1}`$ Hz, where minority-carrier generation stops following the signal. Slowest curve against the quasi-static
limit: $`2\times10^{-8}\ C_{ox}`$; fastest against Brews' rule: $`2\times10^{-6}\ C_{ox}`$.
[PDF](docs/figures/pdf/F19_mos_cv_frequency.pdf)

<p align="center"><img src="docs/figures/F21_junction_capacitance.png" width="100%" alt="Junction capacitance"></p>

**Figure 9.** (a) Small-signal capacitance of the plan diode at 1 Hz (`ac.small_signal.junction_capacitance`):
depletion capacitance in reverse bias, diffusion capacitance in forward bias. (b) $`1/C^2`$ against bias (Mott-Schottky):
the slope gives $`9.090\times10^{15}\ \mathrm{cm^{-3}}`$ against the exact $`N_A N_D/(N_A + N_D) = 9.091\times10^{15}`$
(0.01 %). [PDF](docs/figures/pdf/F21_junction_capacitance.pdf)

### 2D

<p align="center"><img src="docs/figures/demo_2d_gate.gif" width="100%" alt="2D gate sweep"></p>

The implant repository's 2D file `mask2d_B` (boron through a mask edge at $`x = 0`$ into p-type silicon, 47 nm gate
oxide), gate swept from 0 to 1.5 V: potential map with boron contours at $`10^{16}`$ and $`10^{17}\ \mathrm{cm^{-3}}`$,
and surface band bending along $`x`$. The masked side reaches inversion ($`2\varphi_F`$) first; the change across the
mask edge is gradual, which a 1D simulation cannot show.

<p align="center"><img src="docs/figures/F22_2d_potential_vs_devsim.png" width="100%" alt="2D potential against DEVSIM"></p>

**Figure 10.** (a) Equilibrium potential of an n⁺ region (arsenic, $`10^{15}\ \mathrm{cm^{-2}}`$ through a mask edge) in
p-type $`10^{16}`$ silicon (`poisson.equilibrium2d`, 81 × 160 nodes); black: junction; white: equipotentials.
(b) Difference from DEVSIM 2.13 on the same 12 960 nodes and remapped doping: $`2.1\times10^{-14}`$ V at worst.
[PDF](docs/figures/pdf/F22_2d_potential_vs_devsim.pdf)

### From a process file to a device

`io.read_structure` reads `structure.h5` and its JSON sidecar (schema 1.2), checks units, version and hashes, and
refuses a newer minor version. Doping is remapped onto the device mesh with the dose conserved: a warning above 1 %
change, a refusal above 10 %.

<p align="center"><img src="docs/figures/F23_process_file_to_device.png" width="100%" alt="Process file to device"></p>

**Figure 11.** The implant repository's file `diode_B30k` (boron 30 keV into n-type $`10^{16}`$ silicon) read,
checked and turned into a device (`devsim_parity` constants, constant mobility, SRH). (a) Boron and donors from the
file and the net doping after the remap. (b) Bands at zero bias. (c) Forward I-V; circle: DEVSIM's current at 0.5 V on
the same file. Junction depth 383.5 nm, built-in drop 0.865349 V and $`J`$(0.5 V) match the DEVSIM run.
[PDF](docs/figures/pdf/F23_process_file_to_device.pdf)

### Numerics

<p align="center"><img src="docs/figures/F10_bernoulli.png" width="100%" alt="Bernoulli kernel accuracy"></p>

**Figure 12.** The Bernoulli function and its derivative against a 110-digit reference (mpmath). (a) $`B(x)`$ and
$`\lvert B'(x)\rvert`$ over $`-40 \le x \le 40`$. (b, c) Relative error for $`10^{-12} \le \lvert x\rvert \le 10^4`$:
worst $`2.2\times10^{-16}`$ for $`B`$, $`8.4\times10^{-15}`$ for $`B'`$; points with zero error are drawn in the band
marked "exact (0)". No overflow or division by zero on the grid. [PDF](docs/figures/pdf/F10_bernoulli.pdf)

<p align="center"><img src="docs/figures/F24_mesh_convergence.png" width="71%" alt="Mesh convergence"></p>

**Figure 13.** Error against cell size for manufactured solutions (an exact $`\psi, n, p`$ is chosen and the matching
source terms added): Poisson and the coupled system converge at order 2.00, as the box method should.
[PDF](docs/figures/pdf/F24_mesh_convergence.pdf)

## Comparison with DEVSIM and measurements

Measured data validate; DEVSIM is parity with one other simulator. DEVSIM 2.13 results (extended precision) are stored
in `tests/data/devsim/`; scripts and the full table are in [`validation/devsim/`](validation/devsim/)
([`PARITY.md`](validation/devsim/PARITY.md)); the measured comparisons are listed in
[`validation/measured/`](validation/measured/README.md). Measured comparisons are reported, not release gates
(tolerance class T11, [`LIMITATIONS.md`](LIMITATIONS.md)).

| comparison | kind | result |
|---|---|---|
| DEVSIM 2.13, 20 golden 1D groups, same nodes | code | worst relative current difference $`9.4\times10^{-13}`$ (gate $`10^{-9}`$) |
| DEVSIM 2.13, 2D equilibrium, 12 960 nodes | code | worst $`\lvert\Delta\psi\rvert = 2.1\times10^{-14}`$ V |
| DEVSIM 2.13, process file `diode_B30k` | code | $`x_j`$, built-in drop and $`J`$(0.5 V) to $`10^{-6}`$ relative |
| Sproul and Green 1991, minority-electron mobility, 275-375 K | measurement | Klaassen $`\chi^2/N = 0.16`$ |
| Sproul and Green 1991, five 300 K diodes | measurement | base current within 2 combined $`\sigma`$ at every cell |
| Berman and Kerr 1974, HF C-V | measurement | every point within 0.5 % of $`C_{ox}`$ (two stated calibrations) |

<p align="center"><img src="docs/figures/F16_diode_vs_devsim.png" width="100%" alt="Diode against DEVSIM"></p>

**Figure 14.** DEVSIM's diode example (`diode_1d.py`, 0.1 µm, 465 nodes) and a 1 µm version (4651 nodes), solved on
DEVSIM's node lists with DEVSIM's constants. (a) Current: lines from this package, circles from DEVSIM. (b) Relative
difference at each bias: $`5\times10^{-15}`$ and $`4\times10^{-14}`$ at worst, double-precision rounding; the
$`10^{-17}`$ point marks a difference below that. [PDF](docs/figures/pdf/F16_diode_vs_devsim.pdf)

<p align="center"><img src="docs/figures/F17_devsim_agreement.png" width="100%" alt="Agreement with DEVSIM"></p>

**Figure 15.** Worst relative difference from DEVSIM over 0-0.5 V on the coarsest mesh of each of the 20
extended-precision golden groups and the AC junction capacitance (`scripts/devsim_parity_report.py`): DEVSIM's diode
and uniform bars with constant, Masetti and Canali mobility, Auger, and the plan diode in both constants modes at three
lifetimes. Worst $`9.4\times10^{-13}`$, the rounding level of a Newton solve. `PARITY.md` adds every mesh level
(worst $`1.1\times10^{-12}`$, AC capacitance) and the finest-mesh current against DEVSIM's Richardson-extrapolated
value. [PDF](docs/figures/pdf/F17_devsim_agreement.pdf)

## Scope, refusals and limits

In scope: 1D drift-diffusion (main path), 2D equilibrium Poisson and drift-diffusion on tensor meshes, MOS C-V
(quasi-static and AC), 1D small-signal AC. Not modelled: impact ionisation, tunnelling, transient simulation, lattice
heating, quantum confinement, Fermi-Dirac statistics in the Newton solve.

Refused (`RefusalError`):

- temperature outside $`0 < T < 1687`$ K; non-finite or out-of-range bias (100 V limit);
- `masetti` and `caughey_thomas` away from 300 K; Canali `tableI` away from 300, 370 and 430 K;
- a band-gap-narrowing set with another set's $`n_i`$, or with Fermi-Dirac statistics; the quasi-Fermi driving force in
  the Newton solve;
- a structure file with a newer minor schema version, missing units or a hash mismatch; a doping remap that loses
  more than 10 % of a dose.

Warned: Canali field mobility driven by the plain electric field lowers the current by 7-13 % in built-in fields where
carriers are not hot (DD-20). [`LIMITATIONS.md`](LIMITATIONS.md) lists every limit; [`DISPUTES.md`](DISPUTES.md) the
open source conflicts.

## Repository layout

```text
src/drift_diffusion_tcad/       the library
    constants.py, materials.py, scaling.py   constants modes, materials, Markowich scaling
    kernels/                                  Bernoulli function, Newton, damping, Jacobian checks
    mesh/                                     1D and 2D meshes, dose-conserving remap
    poisson/  dd/                             equilibrium Poisson; 1D and 2D drift-diffusion
    physics/                                  mobility, recombination, band-gap narrowing, contacts
    mos/  ac/                                 MOS closed forms, quasi-static C-V, traps; AC small-signal
    io/                                       structure-file reader, result files
    interactive.py                            plot functions for the notebook
    views.py, viewkit.py                      curves and tables of the live page (no matplotlib)
    paperstyle.py                             figure settings, identical in the three repositories
    studio/                                   Streamlit viewer and playground
examples/                       worked scripts, a device recipe; notebooks/
scripts/make_figures.py         every figure in docs/figures/ with its caption checks
scripts/make_demos.py           the three GIFs
scripts/make_site.py            data files of the live page; its tabs and controls are in site_config.py
site/                           live page, published by .github/workflows/pages.yml
validation/devsim/              DEVSIM comparison scripts and PARITY.md
validation/measured/            the measured-data comparisons
docs/                           models.md, parameter_sets.md, guide_mesh_poisson.md, figures/, build-notes/
tests/                          pytest suite; stored DEVSIM and measured data; independent reference solvers
specs/                          one spec per milestone (D0-D9)
```

## Testing

```bash
pip install -e ".[dev]"
ruff check .
pytest -q                            # about 3 minutes
python scripts/make_figures.py       # every figure; exits 1 if a caption number fails its check
```

The tests cover every row of the milestone specs, the DEVSIM parity (from stored fixtures), manufactured-solution
convergence, the measured comparisons (`pytest -m measured`), the figures, examples, GIFs, notebook, plot functions
and the studio. Expected values come from printed sources, closed forms, DEVSIM or the independent reference solvers
in `tests/reference/`, never from this code's own output. CI runs ruff and pytest on Python 3.10-3.13, redraws every
figure with its caption checks, and redraws the GIFs.

## Provenance, decisions and the suite

[`PROVENANCE.md`](PROVENANCE.md): value, source and status word of every constant and model parameter (a hand-written
table; no checker rebuilds it yet). [`DECISIONS.md`](DECISIONS.md): every choice a source left open.
[`specs/`](specs/): the milestone specs the code implements. [`CHANGELOG.md`](CHANGELOG.md): versions (tag v0.0.N =
package 0.0.N).

```mermaid
flowchart LR
    OX["Oxidation<br/>oxide growth, OED"] -->|thermal_history.json| IMP["Implant<br/>profiles, anneal, TED"]
    OX -->|structure.h5 + JSON| DEV["Device (this repository)<br/>Poisson, drift-diffusion, C-V"]
    IMP -->|structure.h5 + JSON| DEV
```

The repositories never import each other. This package reads `structure.h5` and its JSON sidecar from the oxidation
and implant repositories (grid, each dopant, net doping, oxide, sets used, warnings) and refuses a file it cannot
trust.

Cite with [`CITATION.cff`](CITATION.cff) and cite the physics sources below and in `PROVENANCE.md`. Licence: MIT
([`LICENSE`](LICENSE)).

## References

1. S. M. Sze, Y. Li and K. K. Ng, *Physics of Semiconductor Devices*, 4th edition (2021).
2. D. L. Scharfetter and H. K. Gummel, "Large-signal analysis of a silicon Read diode oscillator," *IEEE Trans.
   Electron Devices* **16** (1969) 64-77.
3. DEVSIM 2.13.0, <https://devsim.org>. Reference simulator for every parity test.
4. G. Masetti, M. Severi and S. Solmi, "Modeling of carrier mobility against carrier concentration in arsenic-,
   phosphorus-, and boron-doped silicon," *IEEE Trans. Electron Devices* **30** (1983) 764-769.
5. D. M. Caughey and R. E. Thomas, "Carrier mobilities in silicon empirically related to doping and field,"
   *Proc. IEEE* **55** (1967) 2192-2193.
6. D. B. M. Klaassen, "A unified mobility model for device simulation," parts I and II, *Solid-State Electronics*
   **35** (1992).
7. C. Canali, G. Majni, R. Minder and G. Ottaviani, "Electron and hole drift velocity measurements in silicon and
   their empirical relation to electric field and temperature," *IEEE Trans. Electron Devices* **22** (1975).
8. A. B. Sproul and M. A. Green, *J. Appl. Phys.* **70** (1991) 846, DOI 10.1063/1.349645.
9. E. H. Nicollian and J. R. Brews, *MOS (Metal Oxide Semiconductor) Physics and Technology* (1982). Brews'
   high-frequency rule; Fig. 4.27 reprints Berman and Kerr's 1974 measured C-V.
10. J. D. Plummer and P. B. Griffin, *Integrated Circuit Fabrication: Science and Technology*. Process physics behind
    the structure files this package reads.
