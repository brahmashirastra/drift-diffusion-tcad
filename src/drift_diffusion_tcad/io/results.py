"""Device result files (ch04 Public API: "results serialise like inputs"; D9 studio loader reads them).

Same pattern as the suite structure pair: `<stem>.h5` holds arrays, `<stem>.json` the sidecar (provenance, the
recipe, scalars, units), tied by the sidecar's SHA-256 in the HDF5 root attribute `sidecar_sha256`. Arrays are in
solver units (cm, V, cm^-3, A/cm^2, F/cm^2); every dataset carries a `units` attribute that must equal the sidecar's
`units[path]` entry. Version rule as the structure files: same MAJOR, MINOR not above the reader's.

Layout (each group present only when the analysis ran):
  /equilibrium/{x, psi, n, p, Nd, Na}          zero-bias state
  /iv/{V, J}, /iv/history/{iterations}          terminal current density per bias (contact named in the sidecar)
  /iv/states/{psi, n, p}                        [n_bias, n_nodes] (optional)
  /cj/{V, C}                                    junction capacitance from the integrated p-side charge
  /cv/{V, C_lf, C_hf, psi_s}                    MOS quasi-static C-V (when the MOS module is present)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .schema import SchemaError, check_version, sha256_text, sidecar_text, stem_paths

RESULT_SCHEMA_VERSION = "1.0"
KIND = "device_result"


def _jsonable(v):
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    if isinstance(v, (str, int, float, bool)) or v is None:
        return v
    return str(v)


def write_results(path, arrays: dict, sidecar: dict):
    """Write a result pair. ``arrays`` maps an HDF5 path to (values, units string). Returns (h5, json) paths."""
    import h5py

    h5, js = stem_paths(path)
    h5.parent.mkdir(parents=True, exist_ok=True)
    side = _jsonable(dict(sidecar))
    side["schema_version"] = RESULT_SCHEMA_VERSION
    side["kind"] = KIND
    side["units"] = {p: u for p, (_, u) in sorted(arrays.items())}
    text = sidecar_text(side)
    js.write_text(text, encoding="utf-8")
    with h5py.File(h5, "w") as f:
        f.attrs["schema_version"] = RESULT_SCHEMA_VERSION
        f.attrs["kind"] = KIND
        f.attrs["sidecar_sha256"] = sha256_text(text)
        for p, (val, unit) in arrays.items():
            ds = f.create_dataset(p, data=np.asarray(val, float))
            ds.attrs["units"] = unit
    return h5, js


def read_results(path) -> dict:
    """Read a result pair with the hash, version and units checks. Returns {"arrays": {path: ndarray},
    "sidecar": dict}."""
    import h5py

    h5, js = stem_paths(path)
    text = js.read_text(encoding="utf-8")
    side = json.loads(text)
    with h5py.File(h5, "r") as f:
        def a(k):
            v = f.attrs.get(k)
            return v.decode() if isinstance(v, bytes) else v
        if a("sidecar_sha256") != sha256_text(text):
            raise SchemaError("result sidecar hash does not match the HDF5 root attribute (stale or edited)")
        check_version(a("schema_version"), RESULT_SCHEMA_VERSION, "result.h5")
        check_version(side.get("schema_version"), RESULT_SCHEMA_VERSION, "result.json")
        if side.get("kind") != KIND or a("kind") != KIND:
            raise SchemaError(f"not a device result file (kind {side.get('kind')!r})")
        arrays = {}

        def visit(name, obj):
            if isinstance(obj, h5py.Dataset):
                p = "/" + name
                u = obj.attrs.get("units")
                u = u.decode() if isinstance(u, bytes) else u
                if side["units"].get(p) != u:
                    raise SchemaError(f"{p}: units {u!r} differ from the sidecar's {side['units'].get(p)!r}")
                arrays[p] = np.asarray(obj[()])
        f.visititems(visit)
    return {"arrays": arrays, "sidecar": side}


def result_files_exist(path) -> bool:
    h5, js = stem_paths(path)
    return Path(h5).is_file() and Path(js).is_file()
