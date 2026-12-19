# drift-diffusion-tcad

Silicon device solver of the three-repo TCAD suite (tcad-plan vol1 ch04). Box method, Scharfetter-Gummel
drift-diffusion in 1D, equilibrium Poisson in 1D and 2D, quasi-static MOS C-V, a reader for the process codes'
structure files, and a DEVSIM parity mode that matches DEVSIM to 1e-9 or better on the same mesh.

Install (one line): `python3 -m pip install -e ".[dev]"`. Test: `python3 -m pytest -q` (DEVSIM-marked tests run only
where `pip install devsim` is done; everything else runs from stored fixtures).

```python
import drift_diffusion_tcad as ddt
from drift_diffusion_tcad.dd import plan_diode

c = ddt.get_constants("codata2022")          # or "devsim_parity" for DEVSIM comparison
dev = plan_diode(801, junction="node")       # 1e16/1e17 abrupt diode, 4 um
eq = ddt.solve_equilibrium(dev, c)            # psi, n, p at zero bias
r = ddt.solve_bias(dev, {"anode": 0.5}, c)    # A/cm^2 per contact in r.current
print(r.current["anode"], r.provenance["mobility_model"])
```

Units inside the solver: cm, V, s, cm^-3, cm^2/(V s), A/cm^2 (1D), A/cm (2D). psi is measured from the intrinsic
level. Every result carries provenance (constants mode, n_i source, models, stopping figures).

Design choices: DECISIONS.md. Specifications: specs/ (one per milestone). Build notes per module: NOTES-*.md.
