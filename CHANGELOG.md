# Changelog

## Unreleased (2026-12-20, presentation pass; no physics or number changes)
- README rewritten in the style of the oxidation and implant repositories, with a figure gallery and demo GIFs.
- Figures F15-F24 (scripts/figures_gallery.py, drawn by scripts/make_figures.py) and three GIFs (scripts/make_demos.py),
  committed in docs/figures/ (PNG) and docs/figures/pdf/; every caption number is recomputed and checked on each run.
- Studio: a live Playground page (diode and MOS capacitor solved as sliders move), a bundled example result so every
  page opens with no file, plain-language notes on each page.
- examples/: five short runnable worked examples (diode, MOS, AC capacitance, process file to device, 2D map).
- scripts/devsim_parity_report.py and benchmarks/devsim/PARITY.md (from the build's parity branch; were not on main).
- Build notes moved from the top level to docs/build-notes/; LICENSE (MIT) and CITATION.cff as in the sibling repos.

## 0.1.0.dev0 (2026-12-19, overnight build; not released)
- D0 constants modes, materials registry, Markowich scaling.
- D1 kernels: Bernoulli, Taylor Jacobian checker, Ruiz equilibration, armijo and Bank-Rose damping, Newton driver.
- D2 1D meshes (sinh, graded, junction, refine, jitter), conservative remap, 1D equilibrium Poisson with oxide and gate.
- D3 coupled 1D drift-diffusion (Scharfetter-Gummel, scaled Newton, Gummel start, bias continuation, minority-flux
  terminal current).
- D4 DEVSIM parity: DEVSIM node sets, JSON fixtures, B0-B4 parity tests.
- D5 MOS closed forms and quasi-static C-V (in progress at the time of writing; see STATUS.md).
- D6 2D mesh, 2D equilibrium Poisson, 2D remap, structure-file reader (schema 1.2).
- D7 Masetti, Caughey-Thomas, Klaassen, Arora mobility; SRH, Auger, radiative; BGN sets; Canali field mobility.
- Per-milestone state at the stop: /mnt/project-files/device-build/STATUS.md.
