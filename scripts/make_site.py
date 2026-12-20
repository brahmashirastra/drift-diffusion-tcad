"""Write site/panels.json, the settings of the live slider page (site/, published on GitHub Pages).

The page in site/ is the same in all three suite repos; only PAGE and GROUPS below differ. Each panel calls one
function of the package's ``interactive`` module with the control values as keyword arguments, so the page and
the notebook in examples/notebooks/ draw the same figures. Run after building the wheel into site/wheels/:

    pip wheel . --no-deps -w site/wheels && python scripts/make_site.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site"
sys.path.insert(0, str(ROOT / "src"))

from drift_diffusion_tcad import interactive as ix  # noqa: E402

DEV_REPO = "https://github.com/brahmashirastra/drift-diffusion-tcad"
OX_REPO = "https://github.com/brahmashirastra/deal-grove-thermal-oxidation"
OX_DEMO = "https://brahmashirastra.github.io/deal-grove-thermal-oxidation/"
IM_REPO = "https://github.com/brahmashirastra/ion-implantation-ted-simulator"
IM_DEMO = "https://brahmashirastra.github.io/ion-implantation-ted-simulator/"


def slider(name, label, value, lo, hi, step, unit="", kind="slider", digits=None):
    c = {"name": name, "label": label, "kind": kind, "value": value, "min": lo, "max": hi, "step": step, "unit": unit}
    if digits is not None:
        c["digits"] = digits
    return c


def select(name, label, value, options):
    return {"name": name, "label": label, "kind": "select", "value": value, "options": list(options)}


def log(name, label, value, lo_exp, hi_exp, step, unit=""):
    """A slider that moves in powers of ten; min and max are given as exponents."""
    return slider(name, label, value, 10.0 ** lo_exp, 10.0 ** hi_exp, step, unit, kind="log")


PAGE = {
    "kicker": "Silicon device simulation · drift-diffusion",
    "title": "Drift-diffusion devices: interactive figures",
    "lede": "Pyodide runs the package's own code; every panel calls one public plot function with the controls as "
            "arguments.",
    "module": "drift_diffusion_tcad.interactive",
    "packages": ["numpy", "scipy", "matplotlib"],
    "download": "about 25 MB",
    "links": [
        {"label": "Code on GitHub", "href": DEV_REPO},
        {"label": "Notebooks", "href": DEV_REPO + "/tree/main/examples/notebooks"},
        {"label": "PROVENANCE.md", "href": DEV_REPO + "/blob/main/PROVENANCE.md"},
        {"label": "Thermal oxidation, interactive", "href": OX_DEMO},
        {"label": "Implant and anneal, interactive", "href": IM_DEMO},
    ],
    "footer": [
        {"label": "Runtime.", "text": "Pyodide 0.29.5 (jsdelivr) runs in a worker thread. The first visit downloads "
                                      "about 25 MB (Python, numpy, scipy, matplotlib, the package wheel); the "
                                      "browser caches it afterwards. Meshes are coarser than in the figure scripts "
                                      "so that a redraw takes about a second (DD-23)."},
        {"label": "Notebooks.", "text": "The same functions drive the ipywidgets notebook",
         "links": [{"label": "explore_device.ipynb",
                    "href": DEV_REPO + "/blob/main/examples/notebooks/explore_device.ipynb"}]},
        {"label": "Provenance.", "text": "Every constant and model parameter is listed in",
         "links": [{"label": "PROVENANCE.md", "href": DEV_REPO + "/blob/main/PROVENANCE.md"}]},
    ],
}

GROUPS = [
    {"title": "Junctions", "text": "", "panels": [
        {"id": "diode", "fn": "pn_diode", "title": "p-n diode at bias",
         "caption": ("Band edges with the quasi-Fermi levels, carrier densities, the current-voltage curve with the "
                     "bias point, and the electron and hole currents. Drift-diffusion with SRH recombination, 300 K."),
         "controls": [
             log("na_cm3", "Acceptor doping, p side", 1e16, 14, 19, 0.25, "cm⁻³"),
             log("nd_cm3", "Donor doping, n side", 1e17, 14, 19, 0.25, "cm⁻³"),
             slider("bias_v", "Bias on the p side", 0.4, -2.0, 0.9, 0.05, "V"),
             log("tau_s", "SRH lifetime τ", 1e-8, -9, -5, 0.5, "s"),
             select("mobility", "Mobility model", "constant", ix.MOBILITY_MODELS),
         ]},
        {"id": "cj", "fn": "junction_capacitance", "title": "Junction capacitance and Mott-Schottky line",
         "caption": ("Small-signal capacitance from the AC solve, and 1/C² against bias. The slope of the line "
                     "gives back the junction's effective doping, the product of the two dopings over their sum."),
         "controls": [
             log("na_cm3", "Acceptor doping, p side", 1e16, 14, 19, 0.25, "cm⁻³"),
             log("nd_cm3", "Donor doping, n side", 1e17, 14, 19, 0.25, "cm⁻³"),
             log("freq_hz", "Frequency", 1.0, 0, 9, 0.5, "Hz"),
         ]},
    ]},
    {"title": "MOS capacitor", "text": "", "panels": [
        {"id": "mos", "fn": "mos_capacitor", "title": "MOS capacitor: C-V and bands",
         "caption": ("Low- and high-frequency C-V of an ideal MOS capacitor (work-function difference 0, no oxide charge), the "
                     "band diagram at the chosen gate voltage and the carriers near the surface."),
         "controls": [
             slider("t_ox_nm", "Oxide thickness", 10, 2, 50, 0.5, "nm"),
             log("n_sub_cm3", "Substrate doping", 1e17, 14, 18, 0.25, "cm⁻³"),
             select("sub_type", "Substrate type", "p", ix.SUB_TYPES),
             slider("vg_v", "Gate voltage", 1.0, -5, 5, 0.1, "V"),
         ]},
    ]},
    {"title": "Transport", "text": "", "panels": [
        {"id": "mobility", "fn": "mobility_models", "title": "Low-field mobility models",
         "caption": ("Mobility against doping at one temperature and against temperature at one doping. "
                     "Caughey-Thomas and Masetti are 300 K fits and are drawn only at 300 K."),
         "controls": [
             select("carrier", "Carrier", "n", ix.CARRIERS),
             select("dopant", "Donor species (electrons)", "phosphorus", ix.DONORS),
             slider("temperature_k", "Temperature", 300, 250, 450, 10, "K"),
             log("doping_cm3", "Doping for panel (b)", 1e17, 14, 20, 0.25, "cm⁻³"),
         ]},
        {"id": "velocity", "fn": "drift_velocity", "title": "Drift velocity at high field",
         "caption": ("Canali's field dependence on the Klaassen low-field mobility. The velocity saturates at "
                     "Canali's saturation velocity. Table I has rows at 300, 370 and 430 K only; other temperatures are refused."),
         "controls": [
             select("carrier", "Carrier", "n", ix.CARRIERS),
             slider("temperature_k", "Temperature", 300, 250, 450, 10, "K"),
             log("doping_cm3", "Doping", 1e14, 13, 19, 0.25, "cm⁻³"),
             select("canali_set", "Canali set", "eq2", ix.CANALI_SETS),
         ]},
    ]},
]


def config(wheel: str) -> dict:
    return {**PAGE, "wheel": wheel, "groups": GROUPS}


def main() -> None:
    wheels = sorted((SITE / "wheels").glob("*.whl"))
    if len(wheels) != 1:
        sys.exit(f"expected one wheel in site/wheels/, found {len(wheels)}; run: pip wheel . --no-deps -w site/wheels")
    out = SITE / "panels.json"
    text = json.dumps(config(f"wheels/{wheels[0].name}"), ensure_ascii=False, indent=1)
    out.write_text(text + "\n", encoding="utf-8")
    print(f"wrote {out.relative_to(ROOT)} ({sum(len(g['panels']) for g in GROUPS)} panels, wheel {wheels[0].name})")


if __name__ == "__main__":
    main()
