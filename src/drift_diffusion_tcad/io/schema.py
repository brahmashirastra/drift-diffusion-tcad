"""Suite structure-file schema, device side (D6 reader; tcad-plan vol1 ch01 sec:suite:contract, ch04 tab:dd-struct).

The handoff pair is `<stem>.h5` (arrays) + `<stem>.json` (sidecar), tied by the sidecar's SHA-256 in the HDF5 root
attribute `sidecar_sha256`. Frozen v0.0.1 writers: implant `export.py` (schema 1.0 in 1D, 1.1 in 2D) and oxidation
`io.py` (schema 1.0). This module holds the schema constants, the version and units rules, the device's dopant type
table, and `write_structure`, a writer for tests that produces byte-for-byte the same layout as those writers plus the
optional schema 1.2 blocks (research/1219/handoff/INTERFACE.md, A1-A5 approved by the maintainer 2026-12-18, DD-18; the
`h2_anneal` field, traps-report P1, default yes):

  A1 sidecar fields[i].dopant_type "n" | "p"
  A2 sidecar background {type, concentration_cm3} also from the oxidation writer (substrate not a species field)
  A3 sidecar checks.dose_check.<species>.dose_lost_to_oxide_cm2 (expected = recipe - lost - Gaussian shortfall)
  A4 sidecar oxide {thickness_um, source: "thermal_history" | "caller", thermal_history_sha256}
  A5 sidecar interface {orientation, final_anneal {T_C, ambient, duration_min}, cool_ambient, h2_anneal {T_C,
     duration_min, pct_H2}}

All five are optional: a 1.0 / 1.1 file without them reads as before. The device package imports nothing from the
process repos (C-22); the rules below are re-implemented from the suite contract, not copied code.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from ..errors import RefusalError

READER_SCHEMA_VERSION = "1.2"          # highest structure schema this reader knows (ch01: refuse a higher MINOR)
KNOWN_MAJOR = 1
FIRST_2D_VERSION = (1, 1)              # implant export STRUCTURE_SCHEMA_VERSION_2D
UNITS_1D = {"x": "um", "concentration": "cm^-3", "thickness": "um"}
UNITS_2D = dict(UNITS_1D, y="um")
SUPERSATURATION_UNIT = "1"
UM_TO_CM = 1e-4                        # the only unit conversion, done once in the reader (ch01 tab:suite:units)
NET_DOPING_RTOL = 1e-12                # ch01 invariant 3
DOSE_RTOL = 1e-10                      # ch01 invariant 4, class T6: reader trapezoid vs sidecar checks.dose_cm2
OXIDE_MATCH_UM = 1e-6                  # A4: layers thickness vs oxide block / thermal history, um
ACTIVATION = "assumed_full"            # the only activation the v0.0.1 writers emit (C-11, C-31)

# Device type table (ch04 tab:dd-struct: donors and acceptors stored separately). Same membership as both writers'
# tables (implant diffusivity.DOPANT_TYPE, oxidation io.DONORS/ACCEPTORS); A1 lets the file state it too.
DOPANT_TYPE = {"boron": "p", "indium": "p", "aluminum": "p", "gallium": "p",
               "phosphorus": "n", "arsenic": "n", "antimony": "n"}
NON_DOPANT_FIELDS = ("net_doping", "interstitial_supersaturation")
OXIDE_SOURCES = ("thermal_history", "caller")
ORIENTATIONS = ("100", "110", "111")
AMBIENTS = ("dry", "wet", "inert", "N2", "Ar", "forming_gas", "H2")


class SchemaError(RefusalError):
    """A structure file that breaks the suite contract; refused rather than read (tolerance class T8)."""


# ---------------------------------------------------------------- versions
def parse_version(v) -> tuple[int, int]:
    try:
        a, b = (int(s) for s in str(v).split("."))
    except ValueError as e:
        raise SchemaError(f"schema version {v!r} is not MAJOR.MINOR") from e
    return a, b


def check_version(file_version, reader_version: str = READER_SCHEMA_VERSION, what: str = "structure file") -> tuple:
    """ch01 Versioning (and both writers): same MAJOR, MINOR not above the reader's; otherwise refuse naming both.
    ch04's "minor mismatch warns" contradicts ch01; ch01 is followed (handoff M1, verify list G2)."""
    fm, fn = parse_version(file_version)
    rm, rn = parse_version(reader_version)
    if fm != rm or fn > rn:
        raise SchemaError(f"{what} schema {file_version} is not readable by this reader (schema {reader_version}): "
                          f"MAJOR must be {rm} and MINOR must not exceed {rn}")
    return fm, fn


def check_units(file_units: dict, dimension: int) -> None:
    """Refuse any units entry other than the suite's (no silent conversion)."""
    expected = UNITS_2D if dimension == 2 else UNITS_1D
    if not isinstance(file_units, dict):
        raise SchemaError("sidecar has no units block")
    for key, unit in expected.items():
        if file_units.get(key) != unit:
            raise SchemaError(f"units entry {key!r} is {file_units.get(key)!r}, expected {unit!r}; "
                              "not converted silently")
    if "supersaturation" in file_units and file_units["supersaturation"] != SUPERSATURATION_UNIT:
        raise SchemaError(f"units entry 'supersaturation' is {file_units['supersaturation']!r}, expected '1'")


def dataset_units_key(path: str) -> str:
    """Sidecar `units` key that a dataset's `units` attribute must equal (ch01 invariant 1)."""
    if path == "/fields/interstitial_supersaturation":
        return "supersaturation"
    if path.startswith("/fields/"):
        return "concentration"
    if path.startswith("/layers/"):
        return "thickness"
    if path in ("/mesh/x", "/mesh/y"):
        return path[-1]
    raise SchemaError(f"unexpected dataset {path!r} (no units entry in the suite schema)")


def sidecar_text(sidecar: dict) -> str:
    """The writers' sidecar serialisation (indent 2, sorted keys, trailing newline); the hash covers these bytes."""
    return json.dumps(sidecar, indent=2, sort_keys=True) + "\n"


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stem_paths(path) -> tuple[Path, Path]:
    """`x`, `x.h5` or `x.json` -> (x.h5, x.json)."""
    p = Path(path)
    stem = p.with_suffix("") if p.suffix in (".h5", ".json") else p
    return stem.with_name(stem.name + ".h5"), stem.with_name(stem.name + ".json")


# ---------------------------------------------------------------- 1.2 optional blocks
def validate_optional_blocks(side: dict) -> None:
    """Shape checks for the A1-A5 blocks (each optional). Values are checked again where they are used."""
    for f in side.get("fields", []):
        t = f.get("dopant_type")
        if t is not None and t not in ("n", "p"):
            raise SchemaError(f"fields[{f.get('name')!r}].dopant_type must be 'n' or 'p', got {t!r}")
    bg = side.get("background")
    if bg is not None:
        if bg.get("type") not in ("n", "p"):
            raise SchemaError(f"background.type must be 'n' or 'p', got {bg.get('type')!r}")
        c = bg.get("concentration_cm3")
        if not isinstance(c, (int, float)) or not np.isfinite(c) or c < 0:
            raise SchemaError(f"background.concentration_cm3 must be finite and >= 0, got {c!r}")
    for name, chk in (side.get("checks", {}).get("dose_check") or {}).items():
        lost = chk.get("dose_lost_to_oxide_cm2")
        if lost is not None and (not isinstance(lost, (int, float)) or not np.isfinite(lost) or lost < 0):
            raise SchemaError(f"{name}: dose_lost_to_oxide_cm2 must be finite and >= 0, got {lost!r}")
    ox = side.get("oxide")
    if ox is not None:
        t = ox.get("thickness_um")
        if not isinstance(t, (int, float)) or not np.isfinite(t) or t < 0:
            raise SchemaError(f"oxide.thickness_um must be finite and >= 0, got {t!r}")
        if ox.get("source") not in OXIDE_SOURCES:
            raise SchemaError(f"oxide.source must be one of {OXIDE_SOURCES}, got {ox.get('source')!r}")
        if ox["source"] == "thermal_history" and not ox.get("thermal_history_sha256"):
            raise SchemaError("oxide.source is 'thermal_history' but oxide.thermal_history_sha256 is missing")
    itf = side.get("interface")
    if itf is not None:
        if "Qf" in itf or "Qf_cm2" in itf:
            raise SchemaError("interface block carries no Q_f value (INTERFACE.md A5): the device maps the anneal "
                              "history to Q_f itself")
        o = itf.get("orientation")
        if o is not None and str(o) not in ORIENTATIONS:
            raise SchemaError(f"interface.orientation must be one of {ORIENTATIONS}, got {o!r}")
        for key in ("final_anneal", "h2_anneal"):
            blk = itf.get(key)
            if blk is None:
                continue
            for k in ("T_C", "duration_min"):
                v = blk.get(k)
                if not isinstance(v, (int, float)) or not np.isfinite(v) or v < 0:
                    raise SchemaError(f"interface.{key}.{k} must be finite and >= 0, got {v!r}")
            if blk["T_C"] + 273.15 >= 1687.0:
                raise SchemaError(f"interface.{key}.T_C = {blk['T_C']} C is at or above the Si melting point")
            if key == "h2_anneal":
                pct = blk.get("pct_H2")
                if pct is not None and not (0.0 < float(pct) <= 100.0):
                    raise SchemaError(f"interface.h2_anneal.pct_H2 must lie in (0, 100], got {pct!r}")


# ---------------------------------------------------------------- writer for tests
def write_structure(path, x_um, species: dict, *, y_um=None, background=None, oxide_thickness_um=0.0,
                    x_original_surface_um=0.0, schema_version=None, dose_checks=None, extra=None,
                    producer=None, net_doping=None, units=None, interstitial_supersaturation=None):
    """Write a structure pair in the frozen v0.0.1 layout (plus any 1.2 blocks in ``extra``) for tests.

    Arrays in um and cm^-3 as at the suite API. 2D when ``y_um`` is given: fields are [n_y, n_x], x is lateral and y
    is depth (implant AXES_2D). ``dose_checks`` {species: block} goes to checks.dose_check verbatim. ``net_doping``
    overrides the computed net (to build invariant-3 violations). Returns (h5 path, json path).
    """
    import h5py

    two_d = y_um is not None
    x = np.asarray(x_um, float)
    depth = np.asarray(y_um, float) if two_d else x
    if schema_version is None:
        schema_version = "1.1" if two_d else "1.0"
    net = np.zeros((depth.size, x.size) if two_d else x.size)
    doses, fields = {}, []
    for name in sorted(species):
        c = np.asarray(species[name], float)
        sign = 1.0 if DOPANT_TYPE.get(name, "n") == "n" else -1.0
        net = net + sign * c
        integ = np.trapezoid(c, depth * UM_TO_CM, axis=0)
        doses[name] = float(np.max(integ)) if two_d else float(integ)
        fields.append({"name": name, "kind": "chemical"})
    if background:
        net = net + (1.0 if background["type"] == "n" else -1.0) * float(background["concentration_cm3"])
    if net_doping is not None:
        net = np.asarray(net_doping, float)
    fields.append({"name": "net_doping", "kind": "net", "activation": ACTIVATION})
    u = dict(units if units is not None else (UNITS_2D if two_d else UNITS_1D))
    u.setdefault("supersaturation", SUPERSATURATION_UNIT)
    side = {
        "schema_version": schema_version, "kind": "structure", "dimension": 2 if two_d else 1,
        "producer": producer or {"repo": "drift-diffusion-tcad-tests", "package": "tests", "version": "0"},
        "created_utc": "2026-12-19T00:00:00Z",
        "constants": {"mode": "exact", "kelvin_offset": 273.15, "kB_eV_per_K": 8.617333262e-05},
        "parameter_sets": {}, "units": u, "fields": fields, "warnings": [],
        "checks": {"dose_cm2": doses, "dose_kind": ("maximum over x of the depth integral" if two_d
                                                    else "trapezoid integral over the mesh"),
                   "net_doping_rtol": NET_DOPING_RTOL},
    }
    if two_d:
        side["axes"] = {"y": "depth from the current Si/SiO2 interface, y >= 0",
                        "x": "lateral position, mask edge at x = 0, mask on x < 0 (lateral.py)"}
    if background:
        side["background"] = {"type": background["type"], "concentration_cm3": float(background["concentration_cm3"])}
    if dose_checks:
        side["checks"]["dose_check"] = dose_checks
    for k, v in (extra or {}).items():
        if k == "fields_dopant_type":
            for f in side["fields"]:
                if f["name"] in v:
                    f["dopant_type"] = v[f["name"]]
        else:
            side[k] = v
    h5, js = stem_paths(path)
    text = sidecar_text(side)
    js.write_text(text, encoding="utf-8")
    with h5py.File(h5, "w") as f:
        f.attrs["schema_version"] = schema_version
        f.attrs["producer"] = json.dumps(side["producer"], sort_keys=True)
        f.attrs["sidecar_sha256"] = sha256_text(text)
        f.attrs["dimension"] = side["dimension"]
        arrays = {"/mesh/x": (x, u["x"])}
        if two_d:
            arrays["/mesh/y"] = (depth, u["y"])
        for name in sorted(species):
            arrays[f"/fields/{name}"] = (np.asarray(species[name], float), u["concentration"])
        arrays["/fields/net_doping"] = (net, u["concentration"])
        if interstitial_supersaturation is not None:
            arrays["/fields/interstitial_supersaturation"] = (np.asarray(interstitial_supersaturation, float), "1")
        arrays["/layers/oxide_thickness"] = (np.float64(oxide_thickness_um), u["thickness"])
        arrays["/layers/x_original_surface"] = (np.float64(x_original_surface_um), u["thickness"])
        for p, (val, unit) in arrays.items():
            ds = f.create_dataset(p, data=val)
            ds.attrs["units"] = unit
        f["/fields/net_doping"].attrs["activation"] = ACTIVATION
    return h5, js
