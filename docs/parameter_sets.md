# Named parameter sets

Each set comes from one source and is chosen by name: in a `ModelSet` (`mobility`, `field_mobility`, `canali_set`,
`arora_variant`, `klaassen_set`, `recombination`, `lifetime_set`, `bgn`, `driving_force`), in
`get_constants(mode)`, in the solver option `damping`, and in the contact `kind`. The values sit in the code beside their
source, and `PROVENANCE.md` traces each number and gives its status. The table is the registry written out;
`tests/test_docs_sets.py` keeps the two in step and checks that every name is accepted and every default is the
code's default.

| kind | set | source | range enforced by the code | default |
|---|---|---|---|---|
| `constants.mode` | `codata2022` | CODATA 2022 $`q`$, $`k`$, $`\varepsilon_0`$; $`\varepsilon_{Si}`$ 11.7 (C-49 open); $`n_i`$ locked at $`1.0\times10^{10}`$ cm$`^{-3}`$ with the Misiakos $`T`$ shape | $`T`$ in (0, 1687) K | yes |
| `constants.mode` | `devsim_parity` | DEVSIM `simple_physics.py`: $`q`$ 1.6e-19, $`k`$ 1.3806503e-23, $`\varepsilon_0`$ 8.85e-14, $`\varepsilon_{Si}`$ 11.1, $`\mu`$ 400 / 200, $`\tau`$ 1e-5 | $`T`$ in (0, 1687) K; never mixed with `codata2022` values | |
| `mobility.low_field` | `constant` | DEVSIM 400 / 200 cm$`^2`$/V s unless `mu_n`, `mu_p` are given | overrides must be positive | |
| `mobility.low_field` | `caughey_thomas` | Caughey and Thomas 1967, Table I (verified in print) | 300 K only, refused elsewhere | |
| `mobility.low_field` | `masetti` | Masetti et al. 1983, Table I (arsenic, phosphorus, boron); boron $`\alpha`$ and $`p_c`$ second-hand (C-07) | 300 K only, refused elsewhere; dopant named for electrons | yes |
| `mobility.low_field` | `arora` | Arora 1982 as reprinted in Selberherr 1984, eq 4.1-24 and 4.1-25 (variant `selberherr`) | $`T`$ in (0, 1687) K | |
| `mobility.low_field` | `klaassen` | Klaassen 1992 as coded in DEVSIM `Klaassen.py` (source read); lattice mobility $`\mu_{max}\,t^{-\theta}`$ | $`T`$ in (0, 1687) K; $`n + p > 0`$ | |
| `mobility.field` | `none` | no field dependence | | yes |
| `mobility.field` | `canali` | Canali et al. 1975, $`\mu = \mu_L / [1 + (\mu_L F / v_s)^\beta]^{1/\beta}`$ | set-dependent, see below; $`E_0`$ = 1 V/cm regulariser | |
| `mobility.canali_set` | `eq2` | Canali 1975, eq 2a and 2b temperature laws (page read); $`v_s = \mu_L E_c`$ | $`T`$ in (0, 1687) K | yes |
| `mobility.canali_set` | `tableI` | Canali 1975, Table I (verified in print) | 300, 370 and 430 K only, refused elsewhere | |
| `mobility.arora_variant` | `selberherr` | Selberherr 1984, eq 4.1-24 and 4.1-25 (page read) | $`T`$ in (0, 1687) K | yes |
| `mobility.arora_variant` | `comsol` | COMSOL reprint of Arora 1982 (text only); differs from `selberherr` by up to 7 % | $`T`$ in (0, 1687) K | |
| `mobility.klaassen_set` | `species` | donor row chosen per species (phosphorus or arsenic) | | yes |
| `mobility.klaassen_set` | `devsim` | DEVSIM's own file: arsenic row for every donor, $`N_{ref1,h}`$ 2.2e17, $`s_1`$ 0.892333 (parity only) | | |
| `mobility.driving_force` | `efield` | plain parallel electric field | | yes |
| `mobility.driving_force` | `qf` | quasi-Fermi gradient, lagged; no DEVSIM parity claim (DD-20) | refused in the Newton solve | |
| `recombination.path` | `srh` | Shockley-Read-Hall, mid-gap level, $`n_1 = p_1 = n_i`$ | $`\tau`$ positive | yes |
| `recombination.path` | `auger` | Dziewior and Schmid 1977, Table I: $`C_n`$ 2.8e-31, $`C_p`$ 9.9e-32 cm$`^6`$/s | coefficients non-negative | |
| `recombination.path` | `radiative` | $`B`$ 4.73e-15 cm$`^3`$/s, Trupke et al. 2003, Table I (text only) | | |
| `recombination.lifetime_set` | `selberherr1` | Selberherr 1984, p. 119, row 1: $`\tau_0`$ 5e-5 s, $`N_{ref}`$ 5e16 cm$`^{-3}`$ | used with `lifetime="doping"` | |
| `recombination.lifetime_set` | `selberherr2` | Selberherr 1984, p. 119, row 2 | used with `lifetime="doping"` | |
| `recombination.lifetime_set` | `selberherr3` | Selberherr 1984, p. 119, row 3: $`\tau_{n0}`$ 3.95e-4 s, $`\tau_{p0}`$ 3.52e-5 s, $`N_{ref}`$ 7.1e15 cm$`^{-3}`$ | used with `lifetime="doping"` | yes |
| `recombination.lifetime_set` | `selberherr5` | Selberherr 1984, p. 119, row 5: $`\tau_0`$ 1e-5 s, $`N_{ref}`$ 3e17 cm$`^{-3}`$ | used with `lifetime="doping"` | |
| `bgn.bundle` | `none` | no narrowing | $`n_i`$ must be the locked 1.0e10 cm$`^{-3}`$ at 300 K | yes |
| `bgn.bundle` | `klaassen` | Taur and Ning, eq 9.18: $`V_1`$ 6.92 mV, $`N_0`$ 1.3e17 cm$`^{-3}`$, $`C`$ 0.5 | needs $`n_i`$ = 1.0e10 cm$`^{-3}`$; refused with Fermi-Dirac | |
| `bgn.bundle` | `slotboom` | Slotboom and de Graaff 1976, eq 18: 9 mV, 1e17 cm$`^{-3}`$, 0.5 | needs its own $`n_{i0}`$ = 1.19e10 cm$`^{-3}`$ (`slotboom_constants`); refused with Fermi-Dirac | |
| `material.varshni` | `icf` | Plummer and Griffin, p. 600: 1.17 eV, 4.73e-4 eV/K, 636 K | $`T`$ in (0, 1687) K | yes |
| `material.varshni` | `sze` | Sze and Ng 2007, p. 89: 1.169 eV, 4.9e-4 eV/K, 655 K | $`T`$ in (0, 1687) K | |
| `material.varshni` | `selberherr` | Selberherr 1984, p. 36: 1.17 eV, 7.02e-4 eV/K, 1108 K | $`T`$ in (0, 1687) K | |
| `contact.kind` | `ohmic` | ideal ohmic, stable majority-first densities (DD-05); optional surface recombination $`S`$ | | yes |
| `contact.kind` | `schottky` | thermionic emission, Richardson 110 / 30 A/cm$`^2`$K$`^2`$, image-force lowering | barrier height given | |
| `contact.kind` | `gate` | MOS gate, $`\psi = V_G - \varphi_{ms} + \psi_{bulk}`$ (DD-15) | oxide in the mesh; $`\varphi_{ms}`$ given | |
| `contact.drive` | `voltage` | $`V_c`$ fixed at the value | | |
| `contact.drive` | `current` | $`I_c`$ fixed at the value (start from a voltage-driven solution) | | |
| `contact.drive` | `resistor` | source voltage through $`R`$ (ohm cm$`^2`$): $`V_c = V - R I_c`$ | $`R > 0`$ | |
| `contact.drive` | `floating` | $`I_c = 0`$ | | |
| `newton.damping` | `armijo` | Armijo backtracking, $`c_1 = 10^{-4}`$, positivity cap 0.9 | at most 20 halvings | yes |
| `newton.damping` | `bank_rose` | Bank and Rose 1981, $`t = 1/(1 + K\lVert g\rVert)`$, $`\delta`$ = 1e-4 | at most 40 tries | |

Rules that cross sets:

- `contact.drive` is an optional extra circuit row (`CircuitDrive`); a contact without one is held at its bias, and no drive is marked as default.
- Mobility models read the total doping $`N_D + N_A`$; charge reads the net doping (DD-13).
- `masetti` and `caughey_thomas` are 300 K fits. For a temperature sweep use `klaassen` or `arora`, and `canali_set="eq2"`.
- A band-gap-narrowing bundle is matched to its own $`n_i`$. A mixed bundle raises `ProvenanceError` (DD-19).
- `ModelSet()` is Masetti mobility, SRH recombination, no narrowing, Boltzmann statistics. `models=None` selects
  that set in `codata2022` and DEVSIM's simple physics in `devsim_parity` (DD-14).
- Schenk's narrowing, the Lombardi surface term and Fermi-Dirac statistics in the Newton solve are not provided.
