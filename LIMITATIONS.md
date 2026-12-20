# Limitations

## Physics not modelled

- Impact ionisation, band-to-band and gate tunnelling, and breakdown. Currents and capacitances are valid below those regimes.
- Transient simulation. Time dependence enters only as the small-signal AC solve (1D diode and MOS).
- Self-heating: temperature is one uniform input, 0 to 1687 K exclusive.
- Quantum confinement. The MOS inversion layer is classical.
- Fermi-Dirac statistics in the Newton solve (refused); band-gap narrowing is an apparent shift fitted under Boltzmann statistics and is refused with Fermi-Dirac.
- Schenk band-gap narrowing (paywalled, not implemented) and the Lombardi surface-mobility term (shipped as a function only, constants disputed, not in the solver).
- Interface traps in the DC solve: $`Q_f`$ is a fixed sheet charge. Traps enter only the AC solve (`InterfaceTraps`); border traps are absent.
- 2D small-signal AC and Schottky contacts in the AC solve.

## Parameter limits

- `masetti` and `caughey_thomas` are 300 K fits and are refused at other temperatures; `canali_set="tableI"` has rows at 300, 370 and 430 K only.
- Masetti boron $`\alpha`$ and $`p_c`$ are second-hand (C-07).
- Arora's two reprints disagree by up to 7 %; the original paper is paywalled.
- Klaassen mobility is taken from DEVSIM's source, not from the paper (not in the library). DEVSIM's own file uses the arsenic row for every donor; `klaassen_set="species"` does not.
- The Canali field dependence is applied to the plain parallel field (DD-20). A diode with this combination has 7-13 % lower current where carriers are not hot (D7 guide P1); the code warns. The quasi-Fermi driving force is refused in Newton.
- $`\varepsilon_{Si}`$ is 11.7 in `codata2022` and 11.1 in `devsim_parity`; 11.9 is an open alternative (C-49), a 1.7 % change in permittivity.
- $`n_i`$ is locked at $`1.0\times10^{10}`$ cm$`^{-3}`$ (C-19). A band-gap-narrowing bundle with another $`n_i`$ is refused.
- Oxide charge defaults ($`Q_f`$ 1e10 cm$`^{-2}`$, high case 3e11) are the maintainer's choice (DD-17); the process-history rules are read from a schematic ($`\pm 2\times`$).

## Numerics

- Bank-Rose $`\delta`$ = 1e-4 is a placeholder (C-17).
- The terminal current has a floor of about $`\varepsilon J_0`$ at zero bias (C-18, `PROVENANCE.md`).
- 2D structures are tensor meshes; the Si/SiO$`_2`$ interface edge uses the arithmetic half-face permittivity (DD-16).
- Dose after a remap is checked, not enforced: warning above 1 %, refusal above 10 %.

## Validation

- Comparisons with DEVSIM are parity checks with one other simulator, not validation. The low-frequency AC parity is informative only (C-37).
- Measured comparisons (Sproul and Green 1991, Berman and Kerr 1974, Neugroschel and Lindholm 1979) are reported and not release-blocking (tolerance class T11). `validation/measured/README.md` lists them.
- The 2D solver, the Schottky contact and the trap AC solve are checked against analytic and DEVSIM references only; `validation/measured/README.md` lists what is compared with measurements.
- The provenance record is a hand-written table (`PROVENANCE.md`); no checker rebuilds it. Values marked UNVERIFIED there are second-hand.
