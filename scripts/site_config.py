"""Texts, tabs and controls of this package's live page; scripts/make_site.py writes them to site/panels.json.

A tab names one function of ``drift_diffusion_tcad.views`` and its controls. ``layout`` is ``bench`` (conditions,
plots, values) or ``record`` (tables of data sets whose rows set the argument named by ``select``). Control kinds:
``select`` (options are [value, label]), ``check`` and ``number``; a number may have ``scale: log``, ``slider: False``
or ``integer: True``. ``when`` ({control, in}) shows a control only for some values of another; ``sets`` ({value:
{name: value}}) changes other controls with it; ``only`` ({control, map}) limits a select to the options that exist
for the value of another control; ``group`` starts a section.
"""
from __future__ import annotations

from importlib.metadata import version

HOME = "https://brahmashirastra.github.io/"
REPO = "https://github.com/brahmashirastra/drift-diffusion-tcad"


def number(name, label, value, lo, hi, step, unit="", **more):
    return {"kind": "number", "name": name, "label": label, "value": value, "min": lo, "max": hi, "step": step, "unit": unit, **more}


def select(name, label, value, options, **more):
    return {"kind": "select", "name": name, "label": label, "value": value,
            "options": [list(o) if isinstance(o, tuple) else [o, str(o)] for o in options], **more}


def check(name, label, value=True, **more):
    return {"kind": "check", "name": name, "label": label, "value": value, **more}


PAGE = {
    "name": "Drift-diffusion device simulator", "package": "drift_diffusion_tcad", "version": version("drift-diffusion-tcad"),
    "author": "drift-diffusion-tcad contributors", "repo": REPO, "download": "20 MB",
    "packages": ["numpy", "scipy"],
    "links": [{"label": "Thermal oxidation of silicon", "href": HOME + "deal-grove-thermal-oxidation/"},
              {"label": "Ion implantation and diffusion", "href": HOME + "ion-implantation-ted-simulator/"}],
}


def doping(name, label, value, hi=1e19, **more):
    return number(name, label, value, 1e14, hi, 1, "cm⁻³", scale="log", **more)


CARRIER = [("n", "Electrons"), ("p", "Holes")]
DONOR = [("phosphorus", "Phosphorus"), ("arsenic", "Arsenic")]

TABS = [
    {"id": "mos", "label": "MOS capacitor", "view": "mos_capacitor", "layout": "bench", "reset": {"label": "Reset to 1974 conditions"}, "controls": [
        select("sub_type", "Substrate", "n", [("n", "n-type silicon"), ("p", "p-type silicon")], group="Structure"),
        doping("n_sub_cm3", "Substrate doping", 4.55e15, 1e18, figures=3),
        number("t_ox_nm", "Oxide thickness", 53.268, 1, 100, 0.1, "nm"),
        number("v_fb", "Flat-band voltage", -0.3535, -2, 2, 0.01, "V", slider=False),
        number("vg_v", "Gate voltage", -0.5, -5, 5, 0.05, "V", group="Bias"),
        check("show_low", "Show low-frequency curve", group="Display"), check("show_measured", "Show measurements")]},
    {"id": "diode", "label": "Diode", "view": "diode", "layout": "bench", "controls": [
        doping("na_cm3", "Acceptors, p side", 1e16, group="Structure"), doping("nd_cm3", "Donors, n side", 1e17),
        number("bias_v", "Voltage on the p side", 0.4, -2, 0.95, 0.05, "V", group="Bias"),
        number("tau_s", "Carrier lifetime", 1e-8, 1e-10, 1e-4, 1, "s", scale="log", group="Model"),
        select("mobility_set", "Mobility", "constant", [("constant", "Constant"), ("caughey_thomas", "Caughey and Thomas 1967"), ("masetti", "Masetti et al. 1983"), ("klaassen", "Klaassen 1992")])]},
    {"id": "capacitance", "label": "Junction capacitance", "view": "junction_capacitance", "layout": "bench", "controls": [
        doping("na_cm3", "Acceptors, p side", 1e16, group="Structure"), doping("nd_cm3", "Donors, n side", 1e17),
        number("freq_hz", "Frequency", 1, 1, 1e9, 1, "Hz", scale="log", group="Signal")]},
    {"id": "mobility", "label": "Mobility", "view": "mobility", "layout": "bench", "controls": [
        select("carrier", "Carrier", "n", CARRIER, group="Conditions"),
        select("dopant", "Donor", "phosphorus", DONOR, when={"control": "carrier", "in": ["n"]}),
        number("temperature_k", "Temperature", 300, 250, 450, 5, "K"), doping("doping_cm3", "Doping", 1e17, 1e20)]},
    {"id": "velocity", "label": "Drift velocity", "view": "drift_velocity", "layout": "bench", "controls": [
        select("carrier", "Carrier", "n", CARRIER, group="Conditions"),
        number("temperature_k", "Temperature", 300, 250, 450, 5, "K"), doping("doping_cm3", "Doping", 1e14),
        select("canali_set", "Canali parameters", "eq2", [("eq2", "Temperature laws, eq. 2"), ("tableI", "Table I (300, 370, 430 K)")], group="Model")]},
    {"id": "validation", "label": "Validation", "view": "validation", "layout": "record", "select": "dataset", "start": {"dataset": "cv"}, "controls": []},
]
