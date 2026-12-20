# Silicon device simulation: drift-diffusion, MOS C-V and AC (`drift-diffusion-tcad`)

This Python package simulates silicon devices: p-n diodes, MOS capacitors and 2D structures. It solves the same
equations a commercial device simulator does (Poisson's equation for the potential and the drift-diffusion equations
for electrons and holes) with the box method and Scharfetter-Gummel fluxes, and reports band diagrams, carrier
densities, current-voltage curves, capacitance-voltage curves and small-signal admittance. On the same mesh it
agrees with the open-source simulator [DEVSIM](https://devsim.org) to about 1e-12, a thousand times tighter than its
own test gate. It is the device part of a three-repository suite: it reads the structure files that the
[oxidation](https://github.com/brahmashirastra/deal-grove-thermal-oxidation) and
[implant](https://github.com/brahmashirastra/ion-implantation-ted-simulator) repositories write.

![A p-n diode swept from reverse to forward bias](docs/figures/demo_diode_bias.gif)

The 1e16/1e17 cm⁻³ diode swept from −1 V to +0.65 V. Left: the band edges and the two quasi-Fermi levels, which split
by exactly the applied bias. Middle: electron and hole densities; in forward bias minority carriers flood across the
junction. Right: where the bias point sits on the current-voltage curve (constant mobility, SRH lifetime 1e-8 s).

## How the pieces fit

```mermaid
flowchart LR
    OX["Oxidation repo<br/>oxide thickness, thermal history"] -->|thermal_history.json| IMP
    IMP["Implant repo<br/>dopant profiles, anneal, TED"] -->|structure.h5 + JSON| DEV
    OX -->|structure.h5 + JSON| DEV
    subgraph DEV["This repo: device simulation"]
        R[read and check the file] --> M[mesh + remap doping<br/>dose kept]
        M --> P[Poisson: equilibrium]
        P --> D[drift-diffusion: bias]
        P --> C[MOS C-V]
        D --> A[AC small-signal]
    end
    DEV --> OUT["band diagrams, I-V, C-V,<br/>capacitance, 2D maps"]
```

The three repositories never import each other. They exchange files that carry units, a schema version and the
parameter sets used, and the reader here refuses a file it cannot trust (wrong schema, dose lost on the remap,
missing units).

## What it does, at a glance

| capability | figures | checked against |
|---|---|---|
| 1D equilibrium: bands, field, depletion | [F11](#equilibrium) | closed-form V_bi, Gauss's law, DEVSIM |
| 1D drift-diffusion: I-V, ideality, current split | [F13, F15, F16](#drift-diffusion-in-1d) | DEVSIM on its own nodes (1e-14) |
| agreement with DEVSIM, all 20 golden tables | [F17](#how-well-it-matches-devsim) | DEVSIM 2.13, extended precision |
| mobility: Masetti, Caughey-Thomas, Klaassen, Canali | [F14, F20](#mobility) | Sproul and Green 1991 measured data |
| MOS capacitor: LF and HF C-V, V_T | [F12, F18](#mos-capacitor) | Berman and Kerr 1974 measured C-V |
| AC small-signal: C and G against frequency | [F19, F21](#ac-small-signal) | quasi-static limits, DEVSIM |
| 2D equilibrium Poisson (and 2D drift-diffusion) | [F22](#2d) | DEVSIM on the same 12 960 nodes |
| process files in, devices out | [F23](#from-a-process-file-to-a-device) | DEVSIM runs on the same files |
| numerics: second-order accurate, exact kernels | [F10, F24](#numerics) | manufactured solutions, 110-digit reference |

## Install

```bash
pip install git+https://github.com/brahmashirastra/drift-diffusion-tcad
```

This installs the library with numpy and scipy. Figures need `matplotlib` (`[plot]`), the visual studio needs
`streamlit` (`[studio]`) and reading process files needs `h5py` (`[io]`). From a checkout,
`pip install -e ".[dev,studio]"` installs everything, pytest included. Python 3.10 to 3.13. DEVSIM is never needed to
run the package; it was only used to make the comparison data, which is stored in `tests/data/`.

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

Inputs that make no physical sense, and models used outside the range their source covers, are refused rather than
extrapolated:

```text
RefusalError: masetti is a 300 K fit; T = 400.0 K refused (use mobility='klaassen' for temperature sweeps; ...)
RefusalError: bias on 'anode' not finite
RefusalError: temperature 2000.0 K outside (0, 1687.0) K
```

Units inside the solver are cm, V, s, cm⁻³, cm²/(V s), A/cm² in 1D and A/cm in 2D. The potential ψ is measured from
the intrinsic level. Every result carries its provenance: constants mode, n_i source, models and stopping figures.

## See it, try it

- **Live playground.** `streamlit run src/drift_diffusion_tcad/studio/app.py` opens the studio on its Playground
  page. Move the sliders for doping, bias, oxide thickness or gate voltage and the solver reruns, redrawing the band
  diagram, carriers, field, currents and the point on the I-V or C-V curve. Other pages browse stored results and
  structure files (a bundled example opens when no file is given), explore the mobility models and show solver
  convergence. `python -m drift_diffusion_tcad studio RESULT` opens it on your own result.
- **Worked examples.** [`examples/`](examples/) has five short scripts, each printing its key numbers and saving one
  figure: a p-n diode, a MOS capacitor, AC capacitance with the Mott-Schottky plot, a process file turned into a
  device, and a 2D potential map. Each runs in a few seconds.
- **Animations.** Three GIFs in this README (the diode above, the MOS gate sweep and the 2D gate sweep below), made by
  `scripts/make_demos.py`.
- **Recipes and command line.** `python -m drift_diffusion_tcad run examples/diode_B30k.yaml` runs a whole device
  recipe from a process file and writes a result file (here `examples/out/`; `--figures` also draws it); `inspect` checks a structure file; `figures` draws a result.

## Models and figures

`scripts/make_figures.py` draws every figure below from the package's own functions and the stored DEVSIM and
measured data; no curve is typed in. Each figure's caption numbers are recomputed and checked on every run (the
script exits with an error if one fails), and `tests/test_figures.py` regenerates them. Each figure also has a PDF in
[`docs/figures/pdf/`](docs/figures/pdf/). F10 to F14 are the figures the suite's plan (Vol I, chapter 4) asks for;
F15 to F24 were added to show the rest of the package.

### Equilibrium

![p-n junction at equilibrium](docs/figures/F11_pn_equilibrium.png)

**F11.** An abrupt p-n junction, N_A 1e16 on the left and N_D 1e17 cm⁻³ on the right, at zero bias
(`poisson.equilibrium1d`, 1201 graded nodes, CODATA 2022 constants). (a) Band edges, the intrinsic level and the flat
Fermi level. (b) The field from the solver and two depletion-approximation triangles: the plain one at V_bi, and the
one corrected by 2kT/q for the majority-carrier tails, which the solution follows. The potential drop equals
V_bi = 0.77384 V to the printed digits, and the peak field from Gauss's law, 45 322 V/cm, is within 1e-4 of the plan's
45 319.5 V/cm. [PDF](docs/figures/pdf/F11_pn_equilibrium.pdf)

### Drift-diffusion in 1D

![Junction at forward bias](docs/figures/F15_junction_forward_bias.png)

**F15.** The same diode at 0.6 V forward bias (`dd.sweep`, constant mobility 400/200 cm²/V s, SRH lifetime 1e-8 s).
(a) The quasi-Fermi levels E_Fn and E_Fp separate by exactly 0.6 V across the device. (b) Electron and hole densities
against the net doping: minority carriers are injected on both sides. (c) The field, much lower than at zero bias.
(d) Electron and hole currents along the device; each changes as carriers recombine, but their sum is constant to
4e-9 (continuity). The shaded band is the depletion region. [PDF](docs/figures/pdf/F15_junction_forward_bias.pdf)

![Diode ideality](docs/figures/F13_ideality.png)

**F13.** Current-voltage curves of the 4 µm plan diode without recombination and with SRH at τ = 1e-8 s (a), and the
local slope dV/d log₁₀ J (b) against the ideal 59.5 mV/decade (n = 1) and 119 mV/decade (n = 2) lines. Without SRH
the slope stays within 0.6 % of 59.5 mV/decade from 0.2 to 0.5 V; with SRH it peaks at 109.1 mV/decade where
recombination in the depletion region dominates. [PDF](docs/figures/pdf/F13_ideality.pdf)

![Diode vs DEVSIM](docs/figures/F16_diode_vs_devsim.png)

**F16.** DEVSIM's own diode example (`diode_1d.py`) and its 1 µm version, solved by this package on DEVSIM's exact
node lists (465 and 4651 nodes) with DEVSIM's constants. (a) Current: lines from this package, circles from DEVSIM
2.13 in extended precision (stored in `tests/data/devsim/`). (b) The relative difference at each bias, 5e-15 and
4e-14 at worst: a few units of double-precision rounding, far below the 1e-9 test gate.
[PDF](docs/figures/pdf/F16_diode_vs_devsim.pdf)

### How well it matches DEVSIM

![Agreement with DEVSIM](docs/figures/F17_devsim_agreement.png)

**F17.** The worst relative difference from DEVSIM over every bias from 0 to 0.5 V, for all 20 extended-precision
golden tables (`scripts/devsim_parity_report.py`; table in [`benchmarks/devsim/PARITY.md`](benchmarks/devsim/PARITY.md)):
DEVSIM's diode and uniform n- and p-type bars with constant, Masetti and Canali field-dependent mobility, Auger
recombination, and the plan diode in both constants modes at three lifetimes, plus the AC junction capacitance. All
sit near 4e-13, the rounding level of a Newton solve; the worst is 1.1e-12. On finer meshes (in PARITY.md) the
current also matches DEVSIM's Richardson-extrapolated value to 1.5e-5 or better.
[PDF](docs/figures/pdf/F17_devsim_agreement.pdf)

### Mobility

![Low-field mobility](docs/figures/F14_mobility.png)

**F14.** Low-field mobility at 300 K against total doping: Masetti, Severi and Solmi 1983 for electrons in phosphorus-
and arsenic-doped silicon and holes in boron-doped silicon, and Caughey and Thomas 1967 (`physics.mobility`).
[PDF](docs/figures/pdf/F14_mobility.pdf)

![Mobility vs measured data and at high field](docs/figures/F20_mobility_measured_and_field.png)

**F20.** (a) Klaassen's model (lines) against Sproul and Green's measured minority-electron mobility (points, with
their printed uncertainties; Table I of the 1991 paper) at five temperatures from 275 to 375 K: χ²/N = 0.16, every
point within 2σ. Masetti is a 300 K fit and is refused at other temperatures. (b) Drift velocity against field with
Canali's model: electrons saturate near 1e7 cm/s and holes near 8e6 cm/s, where the dotted lines (v = μE) would keep
rising. [PDF](docs/figures/pdf/F20_mobility_measured_and_field.pdf)

### MOS capacitor

![MOS gate sweep](docs/figures/demo_mos_gate.gif)

A 10 nm oxide on p-type 1e17 silicon with the gate swept from −2 V to +3 V: the bands bend through accumulation,
depletion and inversion (left), the surface fills first with holes and then with electrons (middle), and the point
moves along the low-frequency C-V curve (right).

![MOS C-V](docs/figures/F12_mos_cv.png)

**F12.** Quasi-static C-V of that capacitor (`mos.quasi_static`): low frequency, where minority carriers follow the
signal, and high frequency by Brews' rule. C_ox = 0.3453 µF/cm², V_T = 1.3150 V (closed form and numerical), and the
low-frequency minimum is 0.2424 C_ox at 1.174 V. [PDF](docs/figures/pdf/F12_mos_cv.pdf)

![MOS vs measured data and charge](docs/figures/F18_mos_measured_and_charge.png)

**F18.** (a) Berman and Kerr's measured high-frequency C-V of an n-type gate (100 kHz, 521 µm diameter, as reprinted
in Nicollian and Brews 1982, figure 4.27) against this package, with two stated calibrations only: the oxide
thickness from the one accumulation point (532.7 Å) and one rigid flat-band shift. Every point is within 0.5 % of
C_ox. (b) Electron (thick) and hole (thin) densities near the surface of the 10 nm, 1e17 capacitor in accumulation,
depletion and inversion. (c) The matching band edges against the body Fermi level.
[PDF](docs/figures/pdf/F18_mos_measured_and_charge.pdf)

### AC small-signal

![C-V against frequency](docs/figures/F19_mos_cv_frequency.png)

**F19.** The same MOS capacitor from the full AC small-signal solve (`ac.mos_ac.mos_ac_cv`, lifetime 1e-6 s) at six
frequencies. In inversion the capacitance falls from the low-frequency value to the high-frequency value between
about 1e-3 and 1e-1 Hz, as generation of minority carriers stops keeping up with the signal. The slowest curve equals
the quasi-static low-frequency limit to 2e-8 C_ox and the fastest equals Brews' high-frequency curve to 2e-6 C_ox.
[PDF](docs/figures/pdf/F19_mos_cv_frequency.pdf)

![Junction capacitance](docs/figures/F21_junction_capacitance.png)

**F21.** (a) Small-signal capacitance of the plan diode at 1 Hz (`ac.small_signal.junction_capacitance`): depletion
capacitance in reverse bias, and the rise from stored minority carriers (diffusion capacitance) in forward bias.
(b) 1/C² against bias is a straight line (Mott-Schottky); its slope gives back the doping, 9.090e15 cm⁻³ against the
exact N_A N_D/(N_A + N_D) = 9.091e15 (0.01 %). [PDF](docs/figures/pdf/F21_junction_capacitance.pdf)

### 2D

![2D gate sweep](docs/figures/demo_2d_gate.gif)

The implant repository's 2D file `mask2d_B` (boron implanted through a mask edge at x = 0 into p-type silicon, under a
47 nm gate oxide), with the gate swept from 0 to 1.5 V. Left: the potential map; the lines are boron at 1e16 and
1e17 cm⁻³. Right: surface band bending along x. The lightly doped masked side reaches inversion (2φ_F) first while the
implanted opening holds back, with a gradual change across the mask edge that a 1D simulation cannot show.

![2D potential vs DEVSIM](docs/figures/F22_2d_potential_vs_devsim.png)

**F22.** (a) Equilibrium potential of an n⁺ region (arsenic at 1e15 cm⁻², implanted through a mask edge) in p-type
1e16 silicon (`poisson.equilibrium2d`, 81 × 160 nodes); the black line is the junction and the white lines are
equipotentials. (b) The difference from DEVSIM 2.13 on the same 12 960 nodes and the same remapped doping: 1.9e-14 V
at worst, rounding level everywhere. [PDF](docs/figures/pdf/F22_2d_potential_vs_devsim.pdf)

### From a process file to a device

![Process file to device](docs/figures/F23_process_file_to_device.png)

**F23.** The implant repository's file `diode_B30k` (boron at 30 keV into n-type 1e16 silicon) read with
`read_structure`, checked, and turned into a device. (a) Boron and donors from the file, and the net doping after the
dose-conserving remap onto the device mesh. (b) Bands at zero bias. (c) Forward I-V; the circle is DEVSIM's current at
0.5 V on the same file. The junction depth (383.5 nm), the built-in potential drop (0.865349 V) and J(0.5 V) match the
DEVSIM run. [PDF](docs/figures/pdf/F23_process_file_to_device.pdf)

### Numerics

![Kernel accuracy](docs/figures/F10_bernoulli.png)

**F10.** The Bernoulli function B(x) = x/(eˣ − 1) at the heart of the Scharfetter-Gummel flux, and its derivative,
against a 110-digit reference for |x| from 1e-12 to 1e4: worst relative error 2.2e-16 for B and 8.4e-15 for B′, with
no overflow or division by zero anywhere. [PDF](docs/figures/pdf/F10_bernoulli.pdf)

![Mesh convergence](docs/figures/F24_mesh_convergence.png)

**F24.** Error against cell size for manufactured solutions: an exact potential (and exact densities) is chosen, the
matching source terms are added, and the solver has to recover it. Poisson alone and the coupled drift-diffusion
system (ψ, n, p) all converge at order 2.00, as the box method should.
[PDF](docs/figures/pdf/F24_mesh_convergence.pdf)

## Limits

- Physics: drift-diffusion with SRH, Auger and radiative recombination, doping- and field-dependent mobility and
  band-gap narrowing. Not modelled: impact ionization, tunnelling, time-domain (transient) simulation, lattice heating
  and quantum confinement.
- 1D drift-diffusion is the main path; 2D has equilibrium Poisson and drift-diffusion on rectangular meshes.
- Canali's field-dependent mobility driven by the plain electric field lowers the current in built-in junction fields
  where carriers are not hot (7 to 13 % on a diode); the package warns when this combination is used.
- Masetti's mobility is a 300 K fit and is refused at other temperatures; use Klaassen for temperature sweeps.
- The measured-data comparisons (F18, F20) are reported, not release gates, until the open choices in
  `DECISIONS.md` are settled.

## Repository layout

```text
src/drift_diffusion_tcad/   the package
    constants.py, materials.py, scaling.py   constants modes (CODATA 2022, DEVSIM parity), materials
    kernels/                                  Bernoulli function, Newton, damping, Jacobian checks
    mesh/                                     1D and 2D meshes, dose-conserving remap
    poisson/                                  1D and 2D equilibrium Poisson
    dd/                                       1D and 2D drift-diffusion, contacts, currents
    physics/                                  mobility, recombination, band-gap narrowing, contacts
    mos/                                      MOS closed forms, quasi-static C-V, oxide charge, traps
    ac/                                       AC small-signal: admittance, junction capacitance, MOS AC
    io/                                       structure-file reader, result files
    studio/                                   Streamlit studio, Playground page, bundled example
examples/                   worked examples and a device recipe
scripts/                    make_figures.py, make_demos.py, DEVSIM fixture makers, parity report
docs/figures/               figures (PNG; PDF in pdf/) and demo GIFs
docs/build-notes/           per-agent notes from the build
specs/                      one specification per milestone (D0-D9)
benchmarks/devsim/          DEVSIM comparison scripts and PARITY.md
tests/                      tests, stored DEVSIM and measured data, independent reference solvers
```

## Testing

```bash
python3 -m pytest -q            # about 3 minutes; DEVSIM-marked tests run only where devsim is installed
python3 scripts/make_figures.py # redraw every figure and recheck its caption numbers
python3 scripts/make_demos.py   # redraw the GIFs
```

The tests cover every row of the milestone specs (119), the agreement with DEVSIM (from stored fixtures, so DEVSIM is
not needed), manufactured-solution convergence, the measured-data comparisons, the figures, the examples, the GIFs and
the studio. Expected values come from printed sources, closed forms, DEVSIM or the independent reference solvers in
`tests/reference/`, never from this code's own output. No automatic CI runs on GitHub.

## Decisions, specs and the suite

[`DECISIONS.md`](DECISIONS.md) records every choice a source left open, with its evidence. [`specs/`](specs/) holds the
milestone specs the code implements; the plan they come from lives in the suite's planning repository (Vol I,
chapter 4). [`docs/build-notes/`](docs/build-notes/) keeps the notes from the parallel build.

Cite this package with [`CITATION.cff`](CITATION.cff), and cite the physics sources below. The licence is MIT
([`LICENSE`](LICENSE)).

## References

1. S. M. Sze, Y. Li and K. K. Ng, *Physics of Semiconductor Devices*, 4th edition (2021).
2. D. L. Scharfetter and H. K. Gummel, "Large-signal analysis of a silicon Read diode oscillator," *IEEE Trans.
   Electron Devices* **16** (1969) 64-77. The exponentially fitted flux.
3. DEVSIM 2.13.0, <https://devsim.org>. The reference simulator for every parity test.
4. G. Masetti, M. Severi and S. Solmi, "Modeling of carrier mobility against carrier concentration in arsenic-,
   phosphorus-, and boron-doped silicon," *IEEE Trans. Electron Devices* **30** (1983) 764-769.
5. D. M. Caughey and R. E. Thomas, "Carrier mobilities in silicon empirically related to doping and field,"
   *Proc. IEEE* **55** (1967) 2192-2193.
6. D. B. M. Klaassen, "A unified mobility model for device simulation," parts I and II, *Solid-State Electronics*
   **35** (1992).
7. C. Canali, G. Majni, R. Minder and G. Ottaviani, "Electron and hole drift velocity measurements in silicon and
   their empirical relation to electric field and temperature," *IEEE Trans. Electron Devices* **22** (1975).
8. A. B. Sproul and M. A. Green, *J. Appl. Phys.* **70** (1991) 846, DOI 10.1063/1.349645. Measured data in F20.
9. E. H. Nicollian and J. R. Brews, *MOS (Metal Oxide Semiconductor) Physics and Technology* (1982). Brews'
   high-frequency rule; figure 4.27 reprints Berman and Kerr's 1974 measured C-V (F18).
10. J. D. Plummer and P. B. Griffin, *Integrated Circuit Fabrication: Science and Technology*. The process physics
    behind the structure files this package reads.
