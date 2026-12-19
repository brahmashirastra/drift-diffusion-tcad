# drift-diffusion-tcad

Silicon device solver of the three-repo TCAD suite: constants modes (`codata2022`, `devsim_parity`), Scharfetter-Gummel
drift-diffusion in 1D, equilibrium Poisson in 1D and 2D, quasi-static MOS C-V, structure-file reader.
Specification: tcad-plan vol1 ch04; build guides and test spec: research/1219 (DEVICE-START-HERE.md, tests/SPEC.md).

Install (one line): `python3 -m pip install -e ".[dev]"`. Test: `python3 -m pytest -q`.

Units inside the solver: cm, V, s, cm^-3, cm^2/(V s), A/cm^2 (1D), A/cm (2D).
