# Models, scope and known limits

Notes behind the README: the equations each module solves, the numerics, what is validated against what, and the scope.
Numbers are taken from `specs/`, `DECISIONS.md`, `validation/devsim/PARITY.md`, the tests and the README figure
captions; each is named with its place. Every constant is traced in [`PROVENANCE.md`](../PROVENANCE.md), every choice a
source left open is in [`DECISIONS.md`](../DECISIONS.md), and the named parameter sets are in
[`parameter_sets.md`](parameter_sets.md).

## Equations

All quantities are in cm, s, V, A units. $`U_T = kT/q`$. Net doping $`C = N_D - N_A`$; mobility models read the total
$`N_D + N_A`$ (DD-13).

**Poisson** (1D, 2D, with oxide and gate):

```math
\nabla\cdot(\varepsilon\nabla\psi) = -q\,(p - n + C) - q\,Q_f\,\delta_{\mathrm{interface}}
```

**Carrier continuity**:

```math
\nabla\cdot\mathbf J_n = q\,R, \qquad \nabla\cdot\mathbf J_p = -q\,R
```

**Currents**, Boltzmann statistics, plain electric-field driving force (DD-20):

```math
\mathbf J_n = q\,\mu_n\,(n\,\mathbf E + U_T\nabla n), \qquad \mathbf J_p = q\,\mu_p\,(p\,\mathbf E - U_T\nabla p)
```

**Equilibrium and contacts.** The equilibrium potential solves Poisson with $`n = n_i e^{\psi/U_T}`$, $`p = n_i e^{-\psi/U_T}`$.
An ohmic contact sets $`\psi`$ and both densities from charge neutrality in the stable majority-first form (DD-05). A
Schottky contact uses thermionic emission with image-force lowering. A MOS gate sets
$`\psi = V_G - \varphi_{ms} + \psi_{bulk}`$ (DD-15).

**Recombination**, $`R = R_{SRH} + R_{Auger} + R_{rad}`$:

```math
R_{SRH} = \frac{np - n_i^2}{\tau_p\,(n + n_1) + \tau_n\,(p + p_1)}, \qquad n_1 = p_1 = n_i
```

```math
R_{Auger} = (C_n n + C_p p)(np - n_i^2), \qquad R_{rad} = B\,(np - n_i^2)
```

SRH lifetimes are constant or doping dependent, $`\tau = \tau_0/(1 + N/N_{ref})`$ (`selberherr1/2/3/5`). With band-gap
narrowing $`n_i`$ becomes $`n_{ie} = n_i\,e^{\Delta E_g/2kT}`$.

**Band-gap narrowing**, $`F = \ln(N/N_0)`$:

```math
\Delta E_g = V_1\left(F + \sqrt{F^2 + C}\right)
```

Sets `klaassen` (Taur and Ning eq 9.18) and `slotboom` (Slotboom and de Graaff eq 18); each is valid only with its own $`n_i`$.

**Mobility.** `caughey_thomas`: $`\mu = \mu_{min} + (\mu_{max} - \mu_{min})/[1 + (N/N_{ref})^\alpha]`$. `masetti`: Masetti, Severi
and Solmi 1983 form with a clustering term. `arora`: Selberherr's eq 4.1-24 and 4.1-25 with $`T`$ laws. `klaassen`:
Klaassen 1992 as coded in DEVSIM, with majority and minority carriers, screening and lattice scattering. The field
dependence is Canali's:

```math
\mu = \frac{\mu_L}{\left[1 + (\mu_L F/v_s)^{\beta}\right]^{1/\beta}}
```

with the `eq2` temperature laws or the `tableI` rows; $`F`$ is the parallel field with a 1 V/cm regulariser.

**Scaling.** Markowich scaling (1986): $`x = L\hat x`$, $`\psi = U_T\hat\psi`$, $`(n, p, C) = C_0(\hat n, \hat p, \hat C)`$, with $`\lambda^2 = \varepsilon U_T/(q C_0 L^2)`$ and $`\delta^2 = n_i/C_0`$. Newton unknowns are $`\psi`$, $`n`$, $`p`$ (scaled per node).

## Numerics

- **Box method.** Finite volumes on a node mesh: node areas sum to the device area to $`10^{-12}`$ relative (`check_graph`). 1D meshes are
  `sinh`, graded, junction-refined or nested; 2D meshes are tensor products, with the arithmetic half-face permittivity
  on Si/SiO$`_2`$ interface edges (DD-16).
- **Scharfetter-Gummel flux.** The Bernoulli function $`B(x) = x/(e^x - 1)`$ has five branches with seams at $`\lvert x\rvert`$ = 0.02, 37 and
  745 (DD-07). F10 shows the worst relative error against a 110-digit reference: 2.2e-16 for $`B`$ and 8.4e-15 for $`B'`$.
- **Coupled Newton.** Unknowns are scaled per node (DD-11). Damping is Armijo backtracking with a positivity cap
  (default) or Bank-Rose. Dirichlet nodes are eliminated (DD-06). The stop is a scaled update of 1e-10 and a continuity
  residual of at most $`10^{-12}`$ of the largest flux term.
- **Continuation and start.** The bias is stepped from 0.1 V, multiplied by 1.5 after a success, halved after a failure,
  down to $`10^{-4}`$ V. An optional Gummel start precedes Newton.
- **Terminal current.** The minority-flux form (minority currents plus the recombination sum), not the contact-edge flux (DD-12).
- **AC small-signal.** The DC state is linearised with quasi-Fermi unknowns; admittance is solved at each frequency
  (`ac.small_signal`, `ac.mos_ac`). `InterfaceTraps` add discrete trap levels at one node.
- **MOS.** Quasi-static C-V from closed forms and the 1D solve. The high-frequency curve follows Brews' fixed-inversion-charge rule (DD-15).
- **Structure files.** Schema 1.2 (DD-18). The reader remaps the doping from the producer's grid onto the device mesh
  conserving dose; it warns above 1 % change and refuses above 10 %.
- **Refusals.** Temperatures outside (0, 1687) K, $`\lvert V\rvert`$ above 100 V in a recipe, mixed band-gap-narrowing bundles
  and a 300 K fit used at another temperature raise `RefusalError` or `ProvenanceError`.

## Validation

Three kinds of evidence, kept apart.

| Kind | What | Where | Result |
|---|---|---|---|
| Manufactured solutions | an exact $`\psi`$, $`n`$, $`p`$ is chosen and the source terms are added | `tests/test_mms_*.py`, F24 | order 2.00 for Poisson and the coupled 1D and 2D system |
| Closed forms | depletion approximation, Mott-Schottky, $`C_{ox}`$, $`V_T`$, short-base diode | `tests/test_pn_equilibrium.py`, `tests/test_mos_cv.py`, F11, F12, F21 | $`V_{bi}`$ = 0.77384 V; $`C_{ox}`$ = 0.3453 µF/cm$`^2`$; $`V_T`$ = 1.3150 V; doping 9.090e15 against 9.091e15 cm$`^{-3}`$ |
| Parity with DEVSIM 2.13 | the same node sets, constants and models, stored extended-precision fixtures | `validation/devsim/PARITY.md`, F16, F17, F22 | gate T9a, relative 1e-9 on terminal current; 20 golden groups pass; worst 5.0e-13 against DEVSIM on the same nodes, up to 1.5e-5 finest-mesh against the extrapolated value (T10, 1e-4); AC capacitance worst 1.1e-12; 2D potential 1.9e-14 V |
| Measured data | Sproul and Green 1991, Berman and Kerr 1974, Neugroschel and Lindholm 1979 | `validation/measured/README.md`, F18, F20 | class T11, reported and not release-blocking |

Agreement with DEVSIM is parity with one other simulator, not validation. Only the measured rows validate.

Tolerance classes are defined in `tests/tolerance.py`: T1 exact, T2 half a last digit, T6 identity $`10^{-10}`$, T7 order
within 0.2, T8 refusal, T9a parity $`10^{-9}`$, T9b $`\max(10^{-6}\lvert I\rvert, 10\times`$ DEVSIM spread$`)`$, T10 mesh-converged $`10^{-4}`$, T11 measured within 2 combined $`\sigma`$.

## Scope

In scope:

- 1D drift-diffusion for diodes and MOS stacks; equilibrium Poisson and drift-diffusion on 2D tensor meshes.
- Constants modes `codata2022` (default) and `devsim_parity`, never mixed.
- Low-field mobility (`constant`, `caughey_thomas`, `masetti`, `arora`, `klaassen`) with Canali field dependence.
- SRH, Auger and radiative recombination; two matched band-gap-narrowing sets.
- Quasi-static and AC small-signal capacitance of diodes and MOS capacitors, with interface traps.
- Reading the structure files of the implant and oxidation repositories (schema 1.2).

Out of scope, with the reason:

| Item | Reason |
|---|---|
| Impact ionisation, tunnelling, breakdown | not implemented |
| Transient | AC small-signal is the only time dependence |
| Self-heating | one uniform temperature |
| Quantum confinement | classical statistics throughout |
| Fermi-Dirac in Newton | refused; the narrowing sets are apparent shifts fitted under Boltzmann statistics |
| Schenk narrowing, Lombardi surface mobility | the original papers are paywalled (not read); Lombardi is a function only |
| 2D AC | not implemented |

The full list with the disputes is in [`LIMITATIONS.md`](../LIMITATIONS.md) and [`DISPUTES.md`](../DISPUTES.md).

## References

Sources and the pages read are listed in [`PROVENANCE.md`](../PROVENANCE.md#sources). The README numbers them as it cites them.
