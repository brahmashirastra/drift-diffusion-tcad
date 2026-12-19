"""Device recipes: process structure files in, device results out (D9 tooling; ch04 Public API, sec. dd-studio).

A device recipe (YAML or JSON) names a process structure file and the analyses to run on it. `run_recipe(path)`
reads the structure with every suite-contract check (io.structure_reader), builds the device, runs the analyses with
the package's own solvers, and writes one result pair (io.results) with the recipe, the structure provenance and
the solver provenance. Command line: `python -m drift_diffusion_tcad run RECIPE` (cli.py).

Recipe keys (recipe_version 1.0; unknown keys are refused, so a typo never silently does nothing):

  recipe_version: "1.0"
  name: diode_B30k_iv                     # result stem default: <name>_result next to the recipe
  structure: diode_B30k                   # stem or .h5/.json path, relative to the recipe file
  thermal_history: ox_thermal_history.json   # optional: oxide cross-check (A4)
  constants: codata2022 | devsim_parity   # default codata2022
  temperature_K: 300.0
  device:
    mesh: file                            # or {kind: uniform, depth_um, n} or {kind: graded, fine_nm, fine_depth_um,
                                          #     depth_um, n_deep}
    gate: auto | true | false             # auto: gate when the file has an oxide
    phi_ms_V: 0.0
    Qf_cm2: default | high | <number>     # default: from the sidecar interface block, else 1e10 (Adé, Dec 18)
    contacts: [top, bottom]               # names (two ohmic) or [gate, substrate] (MOS); optional
  models: {mobility: constant, recombination: [srh], tau_n: 1e-5, tau_p: 1e-5}   # physics.models.ModelSet kwargs
  analyses:
    equilibrium: true
    iv: {contact: top, start: 0.0, stop: 0.5, step: 0.05}       # or V: [list]
    cj: {V: [0.0, -2.0], dV: 0.01}
    cv: {start: -2.0, stop: 3.0, step: 0.1}                      # MOS; needs the mos module
    ac: {contact: top, V: [0.0, -1.0], f_Hz: [1e3, 1e6, 1e9]}  # small-signal C and G (D8; two ohmic contacts)
  output: out/diode                       # result stem (relative to the recipe file)
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from . import __version__
from .constants import MODES, get_constants
from .errors import RefusalError

RECIPE_VERSION = "1.0"
TOP_KEYS = {"recipe_version", "name", "structure", "thermal_history", "constants", "temperature_K", "device",
            "models", "analyses", "output", "description"}
DEVICE_KEYS = {"mesh", "gate", "phi_ms_V", "Qf_cm2", "contacts"}
ANALYSES = {"equilibrium", "iv", "cj", "cv", "ac"}
V_LIMIT = 100.0          # |V| above this is refused: outside any v1.0 benchmark and a likely unit slip (mV vs V)


def load_recipe(path) -> dict:
    """Read a recipe file (.yaml/.yml or .json), validate it, and return it with `_dir` and `_sha256` added."""
    p = Path(path)
    raw = p.read_bytes()
    if p.suffix in (".yaml", ".yml"):
        import yaml
        rec = yaml.safe_load(raw.decode("utf-8"))
    elif p.suffix == ".json":
        rec = json.loads(raw.decode("utf-8"))
    else:
        raise RefusalError(f"recipe must be .yaml, .yml or .json, got {p.name}")
    if not isinstance(rec, dict):
        raise RefusalError("recipe must be a mapping")
    validate_recipe(rec)
    rec = dict(rec)
    rec["_dir"] = str(p.resolve().parent)
    rec["_path"] = p.name
    rec["_sha256"] = hashlib.sha256(raw).hexdigest()
    return rec


def _num(v, what, lo=-math.inf, hi=math.inf):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise RefusalError(f"{what} must be a finite number, got {v!r}")
    if not lo <= v <= hi:
        raise RefusalError(f"{what} = {v} outside [{lo}, {hi}]")
    return float(v)


def _voltages(spec: dict, what: str) -> list:
    if "V" in spec:
        vs = spec["V"]
        if not isinstance(vs, (list, tuple)) or not vs:
            raise RefusalError(f"{what}.V must be a non-empty list of voltages")
        out = [_num(v, f"{what}.V", -V_LIMIT, V_LIMIT) for v in vs]
    else:
        for k in ("start", "stop", "step"):
            if k not in spec:
                raise RefusalError(f"{what} needs V: [...] or start, stop and step")
        a, b = _num(spec["start"], f"{what}.start", -V_LIMIT, V_LIMIT), _num(spec["stop"], f"{what}.stop",
                                                                              -V_LIMIT, V_LIMIT)
        s = _num(spec["step"], f"{what}.step", 1e-6, V_LIMIT)
        n = math.floor(abs(b - a) / s + 1e-9)
        out = [a + math.copysign(s, b - a) * k for k in range(n + 1)]
        if abs(out[-1] - b) > 1e-12:
            out.append(b)
        out = [round(v, 12) for v in out]
    return out


def validate_recipe(rec: dict) -> None:
    unknown = set(rec) - TOP_KEYS
    if unknown:
        raise RefusalError(f"unknown recipe keys {sorted(unknown)}; accepted: {sorted(TOP_KEYS)}")
    v = str(rec.get("recipe_version", ""))
    try:
        major, minor = (int(s) for s in v.split("."))
    except ValueError as e:
        raise RefusalError(f"recipe_version {v!r} is not MAJOR.MINOR") from e
    rm, rn = (int(s) for s in RECIPE_VERSION.split("."))
    if major != rm or minor > rn:
        raise RefusalError(f"recipe_version {v} not readable by this runner (recipe {RECIPE_VERSION})")
    if not rec.get("structure"):
        raise RefusalError("recipe needs `structure`: the process structure file to read")
    mode = rec.get("constants", "codata2022")
    if mode not in MODES:
        raise RefusalError(f"constants {mode!r}; choose one of {MODES}")
    _num(rec.get("temperature_K", 300.0), "temperature_K", 1e-9, 1686.999)
    dev = rec.get("device") or {}
    if not isinstance(dev, dict) or set(dev) - DEVICE_KEYS:
        raise RefusalError(f"unknown device keys {sorted(set(dev) - DEVICE_KEYS)}; accepted: {sorted(DEVICE_KEYS)}")
    mesh = dev.get("mesh", "file")
    if mesh != "file":
        if not isinstance(mesh, dict) or mesh.get("kind") not in ("uniform", "graded"):
            raise RefusalError("device.mesh must be 'file' or {kind: uniform | graded, ...}")
        _num(mesh.get("depth_um", 0), "device.mesh.depth_um", 1e-6, 1e4)
        if mesh["kind"] == "uniform":
            _num(mesh.get("n", 0), "device.mesh.n", 2, 1e6)
        else:
            _num(mesh.get("fine_nm", 0), "device.mesh.fine_nm", 1e-3, 1e4)
            _num(mesh.get("fine_depth_um", 0), "device.mesh.fine_depth_um", 1e-6, 1e4)
            _num(mesh.get("n_deep", 0), "device.mesh.n_deep", 2, 1e6)
    if dev.get("gate", "auto") not in ("auto", True, False):
        raise RefusalError("device.gate must be auto, true or false")
    _num(dev.get("phi_ms_V", 0.0), "device.phi_ms_V", -10, 10)
    q = dev.get("Qf_cm2", "default")
    if q not in ("default", "high"):
        _num(q, "device.Qf_cm2", -1e14, 1e14)
    an = rec.get("analyses") or {}
    if not isinstance(an, dict) or not an:
        raise RefusalError(f"recipe needs `analyses` (one or more of {sorted(ANALYSES)})")
    if set(an) - ANALYSES:
        raise RefusalError(f"unknown analyses {sorted(set(an) - ANALYSES)}; accepted: {sorted(ANALYSES)}")
    for k in ("iv", "cv"):
        if k in an:
            _voltages(an[k], k)
    if "ac" in an:
        _voltages(an["ac"], "ac")
        fs = an["ac"].get("f_Hz")
        if not isinstance(fs, (list, tuple)) or not fs:
            raise RefusalError("ac.f_Hz must be a non-empty list of frequencies (Hz)")
        for f in fs:
            _num(f, "ac.f_Hz", 0.0, 1e13)
    if "cj" in an:
        _voltages(an["cj"], "cj")
        _num(an["cj"].get("dV", 0.01), "cj.dV", 1e-6, 1.0)
    models = rec.get("models")
    if models is not None and not isinstance(models, dict):
        raise RefusalError("models must be a mapping of physics.models.ModelSet arguments")


# ---------------------------------------------------------------- building
def _mesh_from_spec(spec, structure):
    from .mesh.grid1d import Mesh1D
    if spec == "file":
        return None
    depth = float(spec["depth_um"]) * 1e-4
    if spec["kind"] == "uniform":
        x = np.linspace(0.0, depth, int(spec["n"]))
    else:
        h = float(spec["fine_nm"]) * 1e-7
        xf = float(spec["fine_depth_um"]) * 1e-4
        if xf >= depth:
            raise RefusalError("device.mesh.fine_depth_um must be less than depth_um")
        nf = round(xf / h)
        x = np.concatenate([np.linspace(0.0, xf, nf + 1), np.linspace(xf, depth, int(spec["n_deep"]))[1:]])
    if structure.t_ox > 0 and structure.oxide_known:
        return x          # silicon nodes; to_device1d adds the oxide when a gate is requested
    return Mesh1D(x)


def _models(spec):
    if spec is None:
        return None
    from .physics.models import ModelSet
    kw = dict(spec)
    if "recombination" in kw:
        kw["recombination"] = tuple(kw["recombination"])
    return ModelSet(**kw)


def build_device(rec, structure):
    dev_spec = rec.get("device") or {}
    gate = dev_spec.get("gate", "auto")
    gate = None if gate == "auto" else bool(gate)
    q = dev_spec.get("Qf_cm2", "default")
    qf = None if q == "default" else q
    mesh = _mesh_from_spec(dev_spec.get("mesh", "file"), structure)
    from .mesh.grid1d import Mesh1D
    if isinstance(mesh, np.ndarray):
        want_gate = structure.t_ox > 0 if gate is None else gate
        if want_gate:
            # build the default oxide on the given silicon nodes
            from .io.structure_reader import _grading_ratio
            n_ox, first = 40, 1e-8
            r = _grading_ratio(structure.t_ox, first, n_ox)
            k = np.arange(n_ox + 1)
            pos = first * (r ** k - 1) / (r - 1) if r != 1.0 else first * k
            xox = -pos[::-1] * (structure.t_ox / pos[-1])
            mesh = Mesh1D(np.concatenate((xox[:-1], mesh)),
                          np.array(["SiO2"] * n_ox + ["Si"] * (mesh.size - 1), dtype=object))
        else:
            mesh = Mesh1D(mesh)
    names = dev_spec.get("contacts")
    dev = structure.to_device1d(mesh, gate=gate, phi_ms=float(dev_spec.get("phi_ms_V", 0.0)), Qf=qf)
    if names:
        if len(names) != 2:
            raise RefusalError("device.contacts must name two contacts (top first)")
        for c, nm in zip(dev.contacts, names, strict=True):
            c.name = str(nm)
    return dev


# ---------------------------------------------------------------- analyses
def _side_charge(state, device, consts, x_cut):
    """q * sum(p - n + N_D - N_A) * dual volume over silicon nodes with x < x_cut (C/cm^2)."""
    vol = device.mesh.vol_by_material("Si")
    rho = state.p - state.n + device.Nd - device.Na
    m = (device.mesh.x < x_cut) & (vol > 0)
    return consts.q * float(np.sum((rho * vol)[m]))


def run_device(dev, consts, analyses: dict, models=None, structure=None, phi_ms: float = 0.0, keep_states=True):
    """Run recipe-style analyses on a built Device1D. Returns (arrays {path: (values, units)}, summary, solver
    provenance). ``structure`` (a Structure) supplies the junction depth and oxide thickness when given; otherwise
    they come from the device (net-doping sign change; oxide = silicon-free depth above x = 0)."""
    from .dd.solve import solve_bias_1d, sweep

    an = analyses
    top, bottom = dev.contacts[0].name, dev.contacts[-1].name
    gate = dev.contacts[0].kind == "gate"
    arrays, summary, prov_solver = {}, {}, {}
    x = dev.mesh.x
    if (an.get("equilibrium") or an.get("iv") or an.get("cj")) and gate:
        raise RefusalError("equilibrium, iv and cj need two ohmic contacts; this device has a gate (use cv, or "
                           "device.gate: false)")
    if an.get("equilibrium"):
        r0 = solve_bias_1d(dev, {top: 0.0, bottom: 0.0}, consts, models)
        arrays.update({"/equilibrium/x": (x, "cm"), "/equilibrium/psi": (r0.state.psi, "V"),
                       "/equilibrium/n": (r0.state.n, "cm^-3"), "/equilibrium/p": (r0.state.p, "cm^-3"),
                       "/equilibrium/Nd": (dev.Nd, "cm^-3"), "/equilibrium/Na": (dev.Na, "cm^-3")})
        summary["potential_drop_V"] = float(r0.state.psi[-1] - r0.state.psi[0])
        prov_solver = r0.provenance
    if an.get("iv"):
        spec = an["iv"]
        contact = spec.get("contact", top)
        vs = _voltages(spec, "iv")
        res = sweep(dev, contact, vs, consts, models, step=min(0.05, float(spec.get("step", 0.05))))
        J = np.array([r.current[contact] for r in res])
        arrays.update({"/iv/V": (np.array(vs), "V"), "/iv/J": (J, "A/cm^2"),
                       "/iv/history/iterations": (np.array([r.iterations for r in res], float), "1"),
                       "/iv/history/stop_continuity_over_J0": (np.array(
                           [r.provenance.get("stop_continuity_over_J0", np.nan) for r in res], float), "1"),
                       "/iv/history/stop_poisson_rel": (np.array(
                           [r.provenance.get("stop_poisson_rel", np.nan) for r in res], float), "1")})
        if keep_states:
            arrays.update({"/iv/states/x": (x, "cm"),
                           "/iv/states/psi": (np.array([r.state.psi for r in res]), "V"),
                           "/iv/states/n": (np.array([r.state.n for r in res]), "cm^-3"),
                           "/iv/states/p": (np.array([r.state.p for r in res]), "cm^-3")})
        summary["iv"] = {"contact": contact, "V_last": vs[-1], "J_last_A_cm2": float(J[-1])}
        prov_solver = res[-1].provenance
    if an.get("cj"):
        spec = an["cj"]
        dv = float(spec.get("dV", 0.01))
        if structure is not None:
            xj = structure.junction_depths()
        else:
            from .mesh.remap import junction_depths
            xj = list(junction_depths(x, dev.net))
        if not xj:
            raise RefusalError("cj needs a p-n junction (net doping changes sign); none in this structure")
        cut = float(xj[0])
        vs = _voltages(spec, "cj")
        C = []
        for v in vs:
            qa = _side_charge(solve_bias_1d(dev, {top: v - dv, bottom: 0.0}, consts, models).state, dev, consts, cut)
            qb = _side_charge(solve_bias_1d(dev, {top: v + dv, bottom: 0.0}, consts, models).state, dev, consts, cut)
            C.append(abs(qb - qa) / (2 * dv))
        arrays.update({"/cj/V": (np.array(vs), "V"), "/cj/C": (np.array(C), "F/cm^2")})
        summary["cj"] = {"x_cut_cm": cut, "C_F_cm2": dict(zip([str(v) for v in vs], C, strict=True))}
    if an.get("ac"):
        if gate:
            raise RefusalError("ac here takes a two-contact device (diode); MOS AC is ac.mos_ac (not wired)")
        try:
            from .ac.small_signal import junction_capacitance
        except ImportError:
            raise RefusalError("ac needs the AC module (ac.small_signal, D8), not in this build") from None
        spec = an["ac"]
        contact = spec.get("contact", top)
        vs = np.array(_voltages(spec, "ac"))
        fs = np.array([float(f) for f in spec["f_Hz"]])
        C = np.zeros((vs.size, fs.size))
        G = np.zeros((vs.size, fs.size))
        for j, f in enumerate(fs):
            c_, g_ = junction_capacitance(dev, consts, vs, models, contact=contact, f=float(f))
            C[:, j], G[:, j] = c_, g_
        arrays.update({"/ac/V": (vs, "V"), "/ac/f": (fs, "Hz"), "/ac/C": (C, "F/cm^2"), "/ac/G": (G, "S/cm^2")})
        summary["ac"] = {"contact": contact, "points": int(vs.size * fs.size)}
    if an.get("cv"):
        if not gate:
            raise RefusalError("cv needs a gate (a structure file with an oxide)")
        try:
            from .mos.analytic import closed_forms
            from .mos.quasi_static import MOSStack, mos_cv
        except ImportError:
            raise RefusalError("cv needs the MOS module (mos.quasi_static, D5), not in this build") from None
        si = dev.mesh.x >= 0
        Nd, Na = dev.Nd[si], dev.Na[si]
        net = Nd - Na
        if np.ptp(net) > 1e-12 * np.max(np.abs(net)):
            raise RefusalError("cv here takes a uniform substrate (D5 MOSStack); this channel is not uniform")
        t_ox = structure.t_ox if structure is not None else float(-x[0])
        stack = MOSStack(t_ox=t_ox, N_sub=float(abs(net[0])), sub_type="p" if net[0] < 0 else "n",
                         phi_ms=float(phi_ms), Qf=dev.Qf)
        vs = _voltages(an["cv"], "cv")
        cv = mos_cv(stack, np.array(vs), consts)
        cf = closed_forms(stack, consts)
        arrays.update({"/cv/V": (np.asarray(cv.V), "V"), "/cv/C_lf": (np.asarray(cv.C_lf), "F/cm^2"),
                       "/cv/C_hf": (np.asarray(cv.C_hf), "F/cm^2"), "/cv/psi_s": (np.asarray(cv.psi_s), "V")})
        summary["cv"] = {"points": len(vs), "C_ox_F_cm2": float(cv.C_ox), "hf_mode": cv.hf_mode,
                         "V_FB_V": float(cf["V_FB"]), "V_T_V": float(cf["V_T"])}
        prov_solver = getattr(cv, "provenance", prov_solver)
    return arrays, summary, prov_solver


def run_recipe(path, output=None, keep_states=True) -> dict:
    """Run a device recipe. Returns {"result": stem path, "summary": dict, "arrays": dict, "sidecar": dict}."""
    from .io.results import write_results
    from .io.structure_reader import read_structure

    rec = load_recipe(path)
    base = Path(rec["_dir"])
    th = rec.get("thermal_history")
    st = read_structure(base / rec["structure"], thermal_history=None if th is None else base / th)
    consts = get_constants(rec.get("constants", "codata2022"), float(rec.get("temperature_K", 300.0)))
    dev = build_device(rec, st)
    models = _models(rec.get("models"))
    arrays, summary, prov_solver = run_device(dev, consts, rec["analyses"], models, st,
                                              phi_ms=float((rec.get("device") or {}).get("phi_ms_V", 0.0)),
                                              keep_states=keep_states)
    side = {
        "producer": {"package": "drift_diffusion_tcad", "version": __version__},
        "recipe": {k: v for k, v in rec.items() if not k.startswith("_")},
        "recipe_file": {"name": rec["_path"], "sha256": rec["_sha256"]},
        "constants": consts.provenance(), "structure": st.provenance, "device": {
            "contacts": [{"name": c.name, "node": c.node, "kind": c.kind} for c in dev.contacts],
            "n_nodes": dev.mesh.n_nodes, "Qf_cm2": dev.Qf, "dopant_n": dev.dopant_n, "dopant_p": dev.dopant_p,
            "t_ox_cm": st.t_ox, "junction_depths_cm": st.junction_depths(),
            "remap": dev.provenance.get("remap"), "Qf_rule": dev.provenance.get("Qf_rule")},
        "solver": prov_solver, "summary": summary, "warnings": list(st.warnings),
    }
    out = output or rec.get("output") or f"{rec.get('name', 'device')}_result"
    out = Path(out) if Path(out).is_absolute() else base / out
    write_results(out, arrays, side)
    return {"result": out, "summary": summary, "arrays": {k: v for k, (v, _) in arrays.items()}, "sidecar": side}
