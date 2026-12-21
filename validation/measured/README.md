# Comparison with measured data

These tests compare the solver with published measurements. They carry the pytest marker `measured` and tolerance class
**T11**: agreement within 2 combined $`\sigma`$ of the measurement and its stated calibration. They are reported and are not
release-blocking (`tests/tolerance.py`). Only these comparisons validate; the DEVSIM comparison in `validation/devsim/` is
parity with another simulator.

```
python3 -m pytest -m measured -q -s
```

`-s` prints the per-point numbers. Last run for v0.0.0: 23 passed, 2 skipped (Streamlit not installed; DEVSIM not
installed), 744 deselected.

## Datasets

| Data | File in `tests/data/measured/` | Source | Test |
|---|---|---|---|
| Minority-electron diffusivity $`D_n`$, base current $`I_{01}`$ and $`n_i`$ of 21 n$`^+`$p cells, 275-375 K | `sproul1991_tableI.csv` | Sproul and Green 1991, Table I (PDF p. 5) | `test_sproul_temperature.py`, `test_mobility_measured.py` |
| The five 300 K cells of the same table | `tests/data/sproul1991_tableI_300K.csv` | Sproul and Green 1991, Table I | `test_sproul_diode.py` |
| High-frequency C-V of an Al-gate MOS capacitor, 100 kHz, n-type (100), $`N_D`$ 4.55e15 cm$`^{-3}`$ | `berman_kerr_1974_fig4_27.csv` (also `tests/data/berman_kerr_fig4_27.csv`) | Berman and Kerr 1974, as reprinted in Nicollian and Brews 1982, Fig. 4.27; digitised, reading error about 0.3 pF and 0.01 V | `test_mos_measured.py`, `test_ac.py` |
| 25 ideal saturation-current points of heavily doped n$`^+`$p diodes, 322-359 K | `neugroschel1979_table2_4.csv`, `neugroschel1979_table2_5.csv` | Neugroschel and Lindholm 1979, Tables 2.4 and 2.5a-d | `test_neugroschel_bgn.py` |

## What is compared

**Sproul and Green, 300 K diodes.** One-dimensional n$`^+`$p cell with the measured $`D_n`$ as input, $`n_i`$ = 1.0e10 cm$`^{-3}`$
(the project lock), no narrowing. The base current $`I_{01} - I_{0e}`$ agrees within 2 combined $`\sigma`$ at all five cells, where
$`\sigma`$ is Sproul's one-$`\sigma`$ on $`n_i^2`$. The solver differs from the measurement by +6.7, +1.6, -7.1, -5.9 and -9.0 %,
against one-$`\sigma`$ values of 8.2, 8.0, 11.5, 11.7 and 23.3 % (`tests/test_sproul_diode.py`). A separate row checks the
solver against an independent analytic short-base current within 1 %.

**Sproul and Green, 275-375 K.** Nothing measured enters except the structure, so the $`n_i(T)`$ law and Klaassen's minority
mobility are both under test. The $`n_i`$ law lies within 2 printed $`\sigma`$ at every point. The Klaassen mobility gives
$`\chi^2/N`$ = 0.16 against the measured $`D_n(T)`$ (`species` and `devsim` sets). `masetti` is refused off 300 K. The
Klaassen lattice mobility is within 5 % of Canali's Table I values at 300, 370 and 430 K. The cell current, as
$`I_{01}`$ predicted over measured minus 1, lies between -0.18 and +0.10 against $`\sigma(n_i^2)`$ of 0.08-0.25.

**Berman and Kerr, high-frequency C-V.** Brews' fixed-inversion-charge rule, $`\varepsilon_{Si}`$ 11.7, $`n_i`$ = 1.0e10 cm$`^{-3}`$,
300 K. Two calibrations, neither tuned on the gate: $`t_{ox}`$ = 532.7 Å from the accumulation point at +4.046 V, and one rigid
$`V_{FB}`$ shift (the authors aligned the voltage axis to their own theory curve). Gates: $`\lvert C_{model} - C_{meas}\rvert`$
within 3 % of $`C_{ox}`$ at every digitised point (measured: within 0.5 %); doping from the $`1/C^2`$ slope within 2 % of
the printed value. The same data check the AC solver (`test_ac.py`). Printed device values are 2-digit ($`C_{ox}`$
6.5e-8 F/cm$`^2`$).

**Neugroschel and Lindholm, band-gap narrowing.** Emitter doping 3e19-2.1e20 cm$`^{-3}`$, base 2e17 cm$`^{-3}`$, no fitting.
$`J_0`$ is read at 0.4 V. The 2$`\sigma`$ band is a factor 2.13: $`\sigma_{\log} = \sqrt{0.23^2 + 0.30^2} = 0.378`$, from Sproul's
largest $`\sigma(n_i^2)`$ and an assumed $`\pm 30`$ % base minority mobility. Without narrowing the predicted-to-measured ratio
is 0.10-0.32 at every point. With the `klaassen` bundle it is 0.43-1.005, every point moves toward the measurement,
22 of 25 points lie inside the band, and the three outside belong to device UF8-2 at 322-332 K. Narrowing is off in every other test (DD-19).

## Limits of these comparisons

- The 30 % mobility uncertainty above is an assumption of the test, not a measured value.
- The Berman and Kerr curve is digitised from a reprint; the voltage axis is shifted by the authors.
- The Neugroschel and Lindholm comparison uses one narrowing model, and nothing in the repository tests Slotboom's set against measurements.
- Comparisons for the 2D solver, Schottky contacts and interface-trap AC conductance are absent.
- Each test's docstring holds the full structure and the data-page locators.
