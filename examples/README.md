# Worked examples

Short scripts to read top to bottom. Each prints a few key numbers and saves one figure (PNG) to `./example_out/`,
or to the folder given with `--outdir`. Every number is computed by the package (or read from the stored files in
`tests/data/handoff`); no result is entered by hand. Each runs in a few seconds.

| Script | What it shows | Run |
|---|---|---|
| `01_pn_diode.py` | Abrupt 1e16/1e17 p-n diode: built-in voltage, peak field and depletion width at equilibrium, then a forward I-V sweep and its ideality factor (1 to 2 as recombination takes over) | `python examples/01_pn_diode.py` |
| `02_mos_capacitor.py` | 10 nm oxide on 1e17 p-Si: C_ox, threshold voltage (numerical and textbook), low- and high-frequency C-V across accumulation, depletion and inversion | `python examples/02_mos_capacitor.py` |
| `03_ac_capacitance.py` | Junction capacitance vs reverse bias from a small-signal AC solve, and the Mott-Schottky (1/C^2) line that gives the doping and built-in voltage back | `python examples/03_ac_capacitance.py` |
| `04_process_to_device.py` | Reads the implant repo's structure files: diode_B30k (junction depth, built-in voltage, current at 0.5 V) and chan_B (gate C-V, V_T), each beside the stored DEVSIM result for the same file | `python examples/04_process_to_device.py` |
| `05_2d_potential.py` | 2D Poisson on a masked boron implant under a gate (mask2d_B): potential map and surface band bending across the mask edge at V_G = 0 and 1 V | `python examples/05_2d_potential.py` |

`diode_B30k.yaml` is a device recipe for the command-line tool, not a script: `python -m drift_diffusion_tcad run examples/diode_B30k.yaml`.

These scripts are run by `tests/test_examples.py` (`python -m pytest -q tests/test_examples.py`).
