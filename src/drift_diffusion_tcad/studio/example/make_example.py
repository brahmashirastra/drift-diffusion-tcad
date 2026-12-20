"""Rebuild the studio's bundled example results (opened when no result file is given).

Two runs of the package's own recipe runner (recipe.run_recipe) on structure files copied from tests/data/handoff:
  diode_B30k  p+/n diode from the implant repo's handoff (B 30 keV 1e14 cm^-2 into n 1e16, TED anneal), DEVSIM parity
              physics: equilibrium, forward I-V 0-0.6 V with stored states, junction C at 0/-1/-2 V
  mos_ox      MOS capacitor on the oxidation repo's handoff (oxide on uniform boron substrate): LF/HF C-V -3..3 V
Run from anywhere:  python src/drift_diffusion_tcad/studio/example/make_example.py
"""
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent

RECIPES = {
    "diode_B30k": {
        "recipe_version": "1.0", "name": "diode_B30k", "structure": "diode_B30k", "constants": "devsim_parity",
        "device": {"mesh": {"kind": "graded", "fine_nm": 2, "fine_depth_um": 0.6, "depth_um": 2.0, "n_deep": 300}},
        "analyses": {"equilibrium": True, "iv": {"contact": "top", "start": 0.0, "stop": 0.6, "step": 0.025},
                     "cj": {"V": [0.0, -1.0, -2.0], "dV": 0.01}},
        "output": "result_diode"},
    "mos_ox": {
        "recipe_version": "1.0", "name": "mos_ox", "structure": "ox_structure",
        "analyses": {"cv": {"start": -3.0, "stop": 3.0, "step": 0.05}}, "output": "result_mos"},
}


def main():
    from drift_diffusion_tcad.recipe import run_recipe
    cwd = os.getcwd()
    os.chdir(HERE)
    try:
        for name, rec in RECIPES.items():
            f = HERE / f"recipe_{name}.json"
            f.write_text(json.dumps(rec, indent=2) + "\n")
            out = run_recipe(f.name)
            print(name, "->", out["result"], out["summary"])
    finally:
        os.chdir(cwd)


if __name__ == "__main__":
    main()
