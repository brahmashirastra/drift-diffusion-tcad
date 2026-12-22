# Provenance

Every physical constant and model parameter that the code in `src/drift_diffusion_tcad/` uses, with its source and
status. The planning repository (not public) keeps the register `constants/constants.csv`; the **Registry** column
gives its id and its status word there: `VERIFIED` (value read on a page image), `recomputed` (own calculation),
`UNVERIFIED`, or `none` (no record). The **Status** column uses the suite's words (SUITE-STYLE): *verified in print*,
*second-hand*, *own calculation*, *design choice*. A status is never raised above the registry's: a value with no
registry record, or an `UNVERIFIED` one, is *second-hand* and says whose statement it rests on.

`sze_li_ng2021`, `trupke2003` and `klaassen1992` have no entry in the planning repository's bibliography; they are cited as the
code comments name them.

Citations: "Author Year, Table or eq N, page". A page is the PDF page of the planning library unless it says "printed".
Unqualified "eq" numbers never appear here.

Scope of v0.0.0: this file is written by hand. There is no `provenance.yaml` and no checker that rebuilds each chain
from the printed text (the oxidation repository has one); that is left for a later version. `tests/test_docs_sets.py`
keeps `docs/parameter_sets.md` in step with the code registries, and `tests/test_constants.py` and
`tests/test_mobility.py` hold the values below to their printed digits.

## Sources

| key | work | used for |
|---|---|---|
| codata2022 | NIST SP 961 (May 2024), CODATA 2022 recommended values | $`q`$, $`k`$, $`\varepsilon_0`$ |
| devsim_simple_physics | DEVSIM 2.13.0 `simple_physics.py`, lines 34-44, 140-141, 257 (source read) | `devsim_parity` constants, SRH form |
| sze_ng2007 | Sze and Ng, *Physics of Semiconductor Devices*, 3rd ed. (2007), pp. 89, 397, 1429, 1436 | band gap, affinity, $`\varepsilon_{ox}`$ |
| (no key) | Sze, Li and Ng, *Physics of Semiconductor Devices*, 4th ed. (2021) | Richardson constants (p. 317), contact equations, general reference |
| plummer2023icf | Plummer and Griffin, *Integrated Circuit Fabrication* (ICF) | Varshni set `icf` (p. 600), oxide charge (Fig. 6.22) |
| selberherr1984 | Selberherr, *Analysis and Simulation of Semiconductor Devices* (1984), pp. 36, 100-101, 119 | Arora mobility, Varshni set, lifetime sets |
| caughey1967 | Caughey and Thomas, *Proc. IEEE* 55 (1967) 2192, Table I | `caughey_thomas` |
| masetti1983 | Masetti, Severi and Solmi, *IEEE Trans. Electron Devices* 30 (1983) 764, Table I | `masetti` |
| thurber1980b | Thurber et al., *J. Electrochem. Soc.* 127 (1980) 2291, Table III (boron) | Masetti boron $`\alpha`$, $`p_c`$ (as read by the models run) |
| canali1975 | Canali et al., *IEEE Trans. Electron Devices* 22 (1975) 1045, eq 2a, 2b, Table I | `canali` |
| (no key) | Klaassen, *Solid-State Electron.* 35 (1992) 953 and 961 (not in the planning library) | `klaassen` (as coded in DEVSIM `Klaassen.py`, lines 18-217) |
| dziewior1977 | Dziewior and Schmid, *Appl. Phys. Lett.* 31 (1977) 346, Table I | Auger coefficients |
| (no key) | Trupke et al., *J. Appl. Phys.* 94 (2003) 4930, Table I | radiative coefficient |
| slotboom1976 | Slotboom and de Graaff, *Solid-State Electron.* 19 (1976) 857, eq 18 and eqs 4-7 | `slotboom` band-gap narrowing |
| taur_ning_3e | Taur and Ning, *Fundamentals of Modern VLSI Devices*, 3rd ed., eq 9.18 (PDF p. 397) | `klaassen` band-gap narrowing |
| misiakos1993 | Misiakos and Tsamakis, *J. Appl. Phys.* 74 (1993) 3293, eq 5 | $`n_i(T)`$ shape |
| sproul1991 | Sproul and Green, *J. Appl. Phys.* 70 (1991) 846, Table I | $`n_i`$ at 300 K; measured data |
| green1990 | Green, *J. Appl. Phys.* 67 (1990) 2944, Table I | $`N_c`$, $`N_v`$ |
| bank_rose1981 | Bank and Rose, *Numer. Math.* 37 (1981) 279 | damping rule |
| nicollian1982 | Nicollian and Brews, *MOS Physics and Technology* (1982), eq 5.7a,b, Fig. 4.27 | interface-trap check, measured C-V |
| (no key) | DEVSIM 2.13.0, <https://devsim.org> (the 2.12 web manual is `devsim_manual`) | reference simulator for every parity test (stored fixtures; not a runtime dependency) |
| scharfetter1969 | Scharfetter and Gummel, *IEEE Trans. Electron Devices* 16 (1969) 64 | edge flux discretisation |
| gummel1964 | Gummel, *IEEE Trans. Electron Devices* 11 (1964) 455 | Gummel start before Newton |
| markowich1986 | Markowich, *The Stationary Semiconductor Device Equations* (1986), eqs 2.4.9-2.4.17 | scaling (`scaling.py`) |
| ruiz2001 | Ruiz, RAL-TR-2001-034 (2001), Algorithm 2.1 | row and column equilibration (`kernels/equilibrate.py`) |
| laux1985_ted | Laux, *IEEE Trans. Electron Devices* 32 (1985) 2028, eqs 9-13 | AC small-signal solve (`ac/small_signal.py`) |
| pierret1996_partial | Pierret, *Semiconductor Device Fundamentals* (1996), eqs 7.28-7.29a | diode admittance check (`tests/test_ac.py`) |

## Fundamental constants and material values

| Item | Value | Units | Source | Registry | Status |
|---|---|---|---|---|---|
| $`q`$, mode `codata2022` | 1.602176634e-19 | C | codata2022, p. 1 (exact) | `fund.q.C`, VERIFIED | verified in print |
| $`k`$, mode `codata2022` | 1.380649e-23 | J/K | codata2022, p. 1 (exact) | `fund.k.J_K`, VERIFIED | verified in print |
| $`\varepsilon_0`$, mode `codata2022` | 8.8541878188e-14 | F/cm | codata2022, p. 1 | `fund.eps0.F_cm`, VERIFIED | verified in print |
| $`q`$, mode `devsim_parity` | 1.6e-19 | C | devsim_simple_physics, lines 34-44 | `fund.q.devsim`, UNVERIFIED | second-hand (DEVSIM source read) |
| $`k`$, mode `devsim_parity` | 1.3806503e-23 | J/K | devsim_simple_physics, lines 34-44 | `fund.k.devsim`, UNVERIFIED | second-hand |
| $`\varepsilon_0`$, mode `devsim_parity` | 8.85e-14 | F/cm | devsim_simple_physics, lines 34-44 | `fund.eps0.devsim`, UNVERIFIED | second-hand |
| $`\varepsilon_{Si}`$, mode `codata2022` | 11.7 | 1 | textbook value; open choice 11.7 against 11.9 (C-49, DD-04) | `mat.eps_r.si.textbook`, UNVERIFIED | second-hand |
| $`\varepsilon_{Si}`$, mode `devsim_parity` | 11.1 | 1 | devsim_simple_physics, line 38 | `mat.eps_r.si.devsim`, UNVERIFIED | second-hand |
| $`\varepsilon_{ox}`$, both modes | 3.9 | 1 | sze_ng2007, p. 1436 (room temperature, amorphous) | `mat.eps_r.sio2.sze`, VERIFIED | verified in print |
| $`n_i`$ at 300 K, both modes | 1.0e10 | cm$`^{-3}`$ | project lock (C-19, DD-03); DEVSIM default; sproul1991 prints $`1.00(3)\times10^{10}`$, p. 8 | lock `mat.ni.300K.lock`, UNVERIFIED; backing `mat.ni.300K.sproul1991`, VERIFIED | second-hand (the lock); the Sproul value is verified in print |
| $`n_i(T)`$ shape: exponent $`p`$ and $`E`$ | $`p`$ = 2, $`E`$ = 6880 K | 1, K | misiakos1993, eq 5, p. 5; the fit's own prefactor 9.15e19 is replaced by the lock | `mat.ni.fit.misiakos.eq5.p`, `.E`, VERIFIED | verified in print |
| Varshni set `icf` ($`E_{g0}`$, $`\alpha`$, $`\beta`$) | 1.17 eV, 4.73e-4 eV/K, 636 K | | plummer2023icf, p. 600 | `mat.Eg.varshni.icf.*`, VERIFIED | verified in print |
| Varshni set `sze` | 1.169 eV, 4.9e-4 eV/K, 655 K | | sze_ng2007, p. 89 | `mat.Eg.varshni.sze2007.*`, VERIFIED | verified in print |
| Varshni set `selberherr` | 1.17 eV, 7.02e-4 eV/K, 1108 K | | selberherr1984, p. 36 | `mat.Eg.varshni.selberherr.*`, VERIFIED | verified in print |
| $`E_g`$ for drawing bands and the trap span | 1.12 | eV | textbook; the same 1.12 eV is printed in sze_ng2007, p. 1429 (`mat.Eg.si.300K.sze2007`, VERIFIED), but the code cites the textbook row | `mat.Eg.si.300K.textbook`, UNVERIFIED | second-hand |
| $`\chi_{Si}`$ (electron affinity) | 4.05 | eV | sze_ng2007, p. 1429 (also p. 397) | `mat.chi.si`, UNVERIFIED (the same number is a separate VERIFIED row, `mat.chi.si.sze2007`) | second-hand as used |
| $`N_c`$, $`N_v`$ at 300 K (Schottky contacts) | 2.86e19, 3.10e19 | cm$`^{-3}`$ | green1990, p. 4 | `mat.Nc.300K.green1990`, `mat.Nv.300K.green1990`, VERIFIED | verified in print |
| Si melting point (refusal limit) | 1687 | K | physical-limit rule of the suite; the register has no row | none (UNVERIFIED) | second-hand (code comment, `constants.py`) |

An $`n_i`$ bundle ($`N_c`$, $`N_v`$, $`E_g`$) that does not reproduce its printed $`n_i`$ to 1 % is refused
(`materials.check_ni_bundle`): the Sze values 2.8e19, 2.65e19 and 1.12 eV give 1.066e10 against 9.65e9 printed
(DD-03).

## Mobility

| Item | Value | Units | Source | Registry | Status |
|---|---|---|---|---|---|
| `constant`, $`\mu_n`$, $`\mu_p`$ | 400, 200 | cm$`^2`$/V s | devsim_simple_physics, lines 41-44 | `dev.devsim.mu_n`, `.mu_p`, UNVERIFIED | second-hand |
| `caughey_thomas`, electrons ($`\mu_{max}`$, $`\mu_{min}`$, $`\alpha`$, $`N_{ref}`$) | 1330, 65, 0.72, 8.5e16 | cm$`^2`$/V s, cm$`^{-3}`$ | caughey1967, Table I | `dev.ct.elec.*`, VERIFIED | verified in print |
| `caughey_thomas`, holes | 495, 47.7, 0.76, 6.3e16 | | caughey1967, Table I | `dev.ct.holes.*`, VERIFIED | verified in print |
| `masetti`, arsenic ($`\mu_0`$, $`\mu_{max}`$, $`\mu_1`$, $`C_r`$, $`C_s`$, $`\alpha`$, $`\beta`$) | 52.2, 1417, 43.4, 9.68e16, 3.43e20, 0.680, 2.00 | | masetti1983, Table I | `dev.masetti.elec_As.*`, VERIFIED | verified in print |
| `masetti`, phosphorus | 68.5, 1414, 56.1, 9.20e16, 3.41e20, 0.711, 1.98 | | masetti1983, Table I | `dev.masetti.elec_P.*`, VERIFIED | verified in print |
| `masetti`, boron (holes), $`\mu_0`$, $`\mu_{max}`$, $`\mu_1`$, $`C_r`$, $`C_s`$, $`\beta`$ | 44.9, 470.5, 29.0, 2.23e17, 6.10e20, 2.00 | | masetti1983, Table I | `dev.masetti.holes.*`, VERIFIED | verified in print |
| `masetti`, boron $`\alpha`$ and $`p_c`$ | 0.719, 9.23e16 | 1, cm$`^{-3}`$ | masetti1983 digits blotted in the library scan; read in thurber1980b, Table III by the models run (C-07) | `dev.masetti.holes.alpha`, `.pc`, UNVERIFIED | second-hand |
| `arora` variant `selberherr`, electrons: $`\mu = 88\,t^{-0.57} + 1252\,t^{-2.33}/[1 + N/(1.432\times10^{17}\,t^{2.546})]`$, $`t = T/300`$ | 88, 1252, 1.432e17 | cm$`^2`$/V s, cm$`^{-3}`$ | selberherr1984, eq 4.1-24 and 4.1-25, pp. 100-101 | `dev.mu.arora.n.*`, VERIFIED | verified in print |
| `arora` variant `selberherr`, holes: $`54.3\,t^{-0.57} + 407\,t^{-2.23}/[1 + N/(2.67\times10^{17}\,t^{2.546})]`$ | 54.3, 407, 2.67e17 | cm$`^2`$/V s, cm$`^{-3}`$ | selberherr1984, eq 4.1-24 and 4.1-25, pp. 100-101 | `dev.mu.arora.p.*`, VERIFIED | verified in print |
| `arora` variant `comsol`: same prefactors, $`\alpha = 0.88\,t^{-0.146}`$ as exponent of $`N/N_{ref}`$, $`N_{ref}`$ = 1.26e17 (n), 2.35e17 (p) times $`t^{2.4}`$, hole $`t^{-2.33}`$ | 88, 1252, 54.3, 407 | cm$`^2`$/V s | COMSOL reprint, text only; Arora 1982 itself is paywalled | none (UNVERIFIED) | second-hand |
| `klaassen`, electron rows (phosphorus, arsenic) and hole row ($`\mu_{min}`$, $`\mu_{max}`$, $`N_{ref1}`$, $`\alpha_1`$, $`\theta`$, $`m`$) | the Masetti rows above; $`\theta_n`$ 2.285, $`m_n`$ 1.0; $`\theta_p`$ 2.247, $`m_p`$ 1.258 | | klaassen1992 as coded in DEVSIM `Klaassen.py`, lines 18-78 (source read) | none (UNVERIFIED; the register holds only Altermatt's lattice mobilities) | second-hand |
| `klaassen`, screening and cluster constants $`f_{BH}`$, $`f_{CW}`$, $`c_D`$, $`c_A`$, $`N_{ref,D}`$, $`N_{ref,A}`$, $`s_1`$ to $`s_7`$, $`r_1`$ to $`r_6`$ | 3.828, 2.459, 0.21, 0.50, 4.0e20, 7.2e20; 0.89233, 0.41372, 0.19778, 0.28227, 0.005978, 1.80618, 0.72169; 0.7643, 2.2999, 6.5502, 2.3670, $`-0.01552`$, 0.6478 | | DEVSIM `Klaassen.py`, lines 88-217 (source read) | none (UNVERIFIED) | second-hand |
| `klaassen` set `devsim` differences | donor row arsenic for every donor, $`N_{ref1,h}`$ 2.2e17, $`s_1`$ 0.892333 | | DEVSIM `Klaassen.py` (source read); kept for parity only | none | second-hand |
| `canali`, set `tableI`, electrons at 300, 370, 430 K ($`\beta`$, $`v_s`$) | (1.30, 1.05e7), (1.44, 8.55e6), (1.66, 7.45e6) | 1, cm/s | canali1975, Table I, p. 1046 | `dev.canali.tableI.elec.*`, VERIFIED | verified in print |
| `canali`, set `tableI`, holes | (1.21, 8.10e6), (1.25, 7.87e6), (1.28, 6.86e6) | 1, cm/s | canali1975, Table I, p. 1046 | `dev.canali.tableI.holes.*`, VERIFIED | verified in print |
| `canali`, set `eq2`, temperature laws | electrons $`\mu_L`$ 1.42e9 $`T^{-2.42}`$, $`E_c`$ 1.01 $`T^{1.55}`$, $`\beta`$ 2.57e-2 $`T^{0.66}`$; holes $`\mu_L`$ 1.31e8 $`T^{-2.2}`$, $`E_c`$ 1.24 $`T^{1.68}`$, $`\beta`$ 0.46 $`T^{0.17}`$; $`v_s = \mu_L E_c`$ | | canali1975, eq 2a, 2b, p. 1045 (page read by the models run; the paper prints no $`v_s`$ law) | exponents: none; 300 K results `dev.canali.eq2.elec.*`, recomputed; `dev.canali.eq2.holes.beta`, UNVERIFIED | second-hand (laws); own calculation (300 K electron values) |
| Canali field regulariser $`E_0`$ | 1 | V/cm | keeps $`d\mu/dF`$ finite at $`F = 0`$; moves no current (D7 guide P3) | none | design choice |
| Lombardi surface term | no constants shipped | | the free reprints disagree by 10 times for holes; Lombardi 1988 is paywalled | none | not used |

## Recombination and band-gap narrowing

| Item | Value | Units | Source | Registry | Status |
|---|---|---|---|---|---|
| SRH, single mid-gap level, $`n_1 = p_1 = n_i`$ | form | | devsim_simple_physics, line 257 | none | second-hand (DEVSIM source read) |
| SRH lifetime, mode `devsim_parity` and fallback | $`10^{-5}`$ | s | devsim_simple_physics, lines 140-141 | `dev.srh.tau.devsim`, UNVERIFIED | second-hand |
| SRH lifetime of the DEVSIM diode example | $`10^{-8}`$ | s | `diode_1d.py` | `dev.srh.tau.diode1d`, UNVERIFIED | second-hand |
| Lifetime set `selberherr1` ($`\tau_{n0}`$, $`N_{ref,n}`$, $`\tau_{p0}`$, $`N_{ref,p}`$) | 5.0e-5 s, 5.0e16, 5.0e-5 s, 5.0e16 cm$`^{-3}`$ | | selberherr1984, p. 119, row 1 | `dev.srh.tauN.set1.*`, VERIFIED | verified in print |
| `selberherr2` | 3.94e-4 s, 7.1e15, 3.94e-5 s, 7.1e15 | | selberherr1984, p. 119, row 2 | `dev.srh.tauN.set2.*`, VERIFIED | verified in print |
| `selberherr3` (default of the doping-dependent lifetime) | 3.95e-4 s, 7.1e15, 3.52e-5 s, 7.1e15 | | selberherr1984, p. 119, row 3 | `dev.srh.tauN.set3.*`, VERIFIED | verified in print |
| `selberherr5` | 1.0e-5 s, 3.0e17, 1.0e-5 s, 3.0e17 | | selberherr1984, p. 119, row 5 | `dev.srh.tauN.set5.*`, VERIFIED | verified in print |
| Auger $`C_n`$, $`C_p`$ | 2.8e-31, 9.9e-32 | cm$`^6`$/s | dziewior1977, Table I, 300 K | `dev.auger.Cn`, `.Cp`, VERIFIED | verified in print |
| Radiative $`B`$ | 4.73e-15 | cm$`^3`$/s | trupke2003, Table I (text only) | none (UNVERIFIED) | second-hand |
| `klaassen` narrowing ($`V_1`$, $`N_0`$, $`C`$) | 6.92 mV, 1.3e17 cm$`^{-3}`$, 0.5 | | taur_ning, eq 9.18, PDF p. 397 (the Klaassen originals are not in the library) | `bgn.klaassen.*`, VERIFIED | verified in print (the Taur and Ning printing) |
| `slotboom` narrowing ($`V_1`$, $`N_0`$, $`C`$) | 9 mV, 1e17 cm$`^{-3}`$, 0.5 | | slotboom1976, eq 18, p. 5 | `dev.bgn.slotboom.*`, VERIFIED | verified in print |
| `slotboom` own $`n_{i0}`$: $`C_s`$, $`V_{g0}`$ | 9.6e32 cm$`^{-6}`$K$`^{-3}`$, 1.206 V | | slotboom1976, eqs 4-7, p. 858; gives $`n_{i0}`$ = 1.19e10 cm$`^{-3}`$ at 300 K | none (inputs secondary) | second-hand |

## Contacts, oxide charge and interface traps

| Item | Value | Units | Source | Registry | Status |
|---|---|---|---|---|---|
| Richardson constants $`A^{**}`$, n-Si and p-Si | 110, 30 | A/cm$`^2`$K$`^2`$ | sze_li_ng2021, p. 317 (read by the contacts run; not re-read here); same defaults as Genius | none | second-hand |
| Schottky and image-force equations | forms | | sze_li_ng2021, p. 300 eq 33-36, p. 311 eq 58-60, p. 316 eq 81-83 | none | second-hand (read by the contacts run) |
| DEVSIM contact density offset (mode `devsim_parity`) | 1e-10 | cm$`^{-3}`$ | devsim_simple_physics, lines 31-32 | none | second-hand |
| $`Q_f`$ default, no process history | 1e10 | cm$`^{-2}`$ | sze_ng2007, p. 393, (100); the maintainer's choice of default (DD-17) | `ox.charge.Qf.sze.100`, VERIFIED | verified in print (the 1e10); design choice (its use as default) |
| $`Q_f`$ high case | 3e11 | cm$`^{-2}`$ | the maintainer's pick (DD-17) | none | design choice |
| $`Q_f`$ after a final inert anneal | 1e10 (100), 5e10 (111) | cm$`^{-2}`$ | sze_ng2007, p. 393 | `ox.charge.Qf.sze.100`, `.111`, VERIFIED | verified in print |
| $`Q_f`$ after a last dry O$`_2`$ step | $`Q_f(111) = 10^{12 - (T - 600)/600}`$, divided by 3 for (100), $`T`$ in $`^\circ`$C, band $`\times 2`$ | cm$`^{-2}`$ | plummer2023icf, Fig. 6.22 (schematic, $`\pm 2\times`$) | `ox.charge.Qf.icf.111.range_lo`, `.range_hi`, VERIFIED (the axis bounds only) | second-hand (the interpolation is the traps run's reading of a schematic) |
| $`D_{it}`$ at midgap, reported in provenance only | 1e10 (100), 5e10 (111) after a hydrogen anneal (350-500 $`^\circ`$C, up to 30 min); 3e11 (100) without | cm$`^{-2}`$eV$`^{-1}`$ | nicollian1982, p. 782 and plummer2023icf, Fig. 6.23 (read by the traps run) | none | second-hand |
| Capture cross sections $`\sigma_n`$, $`\sigma_p`$ and thermal velocity $`v_{th}`$ of `InterfaceTraps` | 8.1e-16, 4.3e-16 cm$`^2`$, 1e7 cm/s | | (100) steam oxide; traps report, sze_ng2007 p. 390 (read in that run, not re-read here) | none | second-hand |
| Trap neutral level | $`E_i`$ (level energies are given from $`E_i`$) | | `InterfaceTraps` convention | none | design choice |

## Numerics and design constants

| Item | Value | Source | Registry | Status |
|---|---|---|---|---|
| Bernoulli seams | $`\lvert x\rvert`$ = 0.02, 37, 745 | D1 spec (DD-07); measured seam jumps at rounding level | none | design choice |
| Newton update tolerance | $`10^{-10}`$ on $`\max(\lvert du\rvert, \lvert dn\rvert/n, \lvert dp\rvert/p)`$ | DD-11 | `num.newton.tol`, UNVERIFIED (design choice, not a literature value) | design choice |
| Continuity residual gate | $`10^{-12}`$ of the largest flux term | DD-11, `dd/stopping.py` | none | design choice |
| Armijo constant, positivity cap, halvings | $`c_1 = 10^{-4}`$, factor 0.9, at most 20 | `kernels/damping.py` | none | design choice |
| Bank-Rose rule | $`t = 1/(1 + K\lVert g\rVert)`$, $`K`$: 0, then 1, then $`\times 10`$ on failure, $`/10`$ on success; $`\delta = 10^{-4}`$ | bank_rose1981, p. 9; $`\delta`$ is a placeholder (C-17) | `num.bankrose.*`, VERIFIED (the $`K`$ rules); $`\delta`$ none | verified in print ($`K`$ rules); design choice ($`\delta`$) |
| Bias continuation | first step 0.1 V, $`\times 1.5`$ after success, halved after failure, minimum $`10^{-4}`$ V | `dd/solve.py` (D3 spec section 4) | none | design choice |
| Zero-volt flux floor $`\varepsilon J_0`$ | 4.6e-11 A/cm$`^2`$ (largest face current at 0 V on the plan diode: 4.6e-9 A/cm$`^2`$ = 13 $`\varepsilon J_0`$) | own derivation, `specs/D3_drift_diffusion1d.md` P3 (C-18) | `num.flux_floor`, UNVERIFIED | own calculation (the registry marks it UNVERIFIED) |
| Dose check after a remap (`REMAP_WARN`, `REMAP_RAISE`) | warn above 1 %, refuse above 10 % | plan table `tab:dd-struct` (DD-18) | none | design choice |
| Largest accepted $`\lvert V\rvert`$ in a recipe (`V_LIMIT`) | 100 V | `recipe.py`; outside every v1.0 benchmark and a likely unit slip | none | design choice |
| First silicon cell of a MOS mesh | refused above 0.1 nm; default 0.01 nm | `mos_mesh`; D5 spec item 16 | none | design choice |
| Floor on doping inside mobility models | 1 cm$`^{-3}`$ | `physics/mobility.py` (D7 guide P4) | none | design choice |
| Quantities in the interactive page: mesh sizes (241, 201, 150 + 20 nodes), bias grids | | `interactive.py` | none | design choice (speed; DD-23) |

## Not in this file

Constants in the sibling repositories (oxide growth, diffusivities, range tables) are not used here. Structure files
carry their own provenance block, which the reader copies into the result. The `specs/` files hold the evidence
behind each registry id (page images, own calculations).
