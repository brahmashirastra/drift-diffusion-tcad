"""Read a process-repo structure file into device arrays (D6; tcad-plan vol1 ch01 sec:suite:contract, ch04
tab:dd-struct; research/1219/handoff/INTERFACE.md "Rules the device reader follows").

`read_structure(path, thermal_history=None) -> Structure` applies, in order:
  1. hash: the sidecar's SHA-256 must equal the HDF5 root attribute (ch01 invariant 5);
  2. version: MAJOR 1, MINOR <= 1.2, on both files, refusing otherwise and naming both versions (ch01; handoff M1);
  3. dimension from the HDF5 root attribute, never from the version (handoff M2: in 2D files /mesh/x is lateral and
     /mesh/y is depth); a 2D file needs schema >= 1.1 and the sidecar's axes block;
  4. units: x, y, thickness um; concentration cm^-3; every dataset's units attribute equals the sidecar's
     (invariant 1); converted um -> cm once, here;
  5. meshes finite and strictly increasing, depth >= 0; species finite and >= 0 (invariant 2); species type from the
     device table, cross-checked with A1 `dopant_type` when present;
  6. invariant 3 with the background added: net_doping = donors - acceptors (+ signed background), rtol 1e-12;
  7. invariant 4: trapezoid dose of every species equals sidecar checks.dose_cm2 (1e-10; in 2D the producer's
     quantity, max over x of the depth integral, guide D6 sec. 4 part (b));
  8. recipe dose: where checks.dose_check is present, stored dose = recipe dose - Gaussian shortfall - A3
     `dose_lost_to_oxide_cm2`, within the block's tolerance; a silicon dose short of the recipe by more than that with
     no A3 entry is refused (SPEC test_reader_oxide_loss_recorded);
  9. oxide: thickness >= 0, original surface <= 0; A4 block thickness must equal /layers/oxide_thickness within
     1e-6 um; a given thermal_history.json must match the A4 hash and its last x_oxide_um within 1e-6 um;
 10. provenance: producer, recipe, parameter sets, process constants, activation, file warnings, background,
     interface (A5), uncertainty (A6) and derived (A8) blocks copied through.

Regions are derived, not read (ch04 regions row; handoff M9): Si = [0, x_max], SiO2 = [-t_ox, 0) when t_ox > 0.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .. import __version__
from .oxide_charge import oxide_charge_defaults
from .schema import (
    ACTIVATION,
    DOPANT_TYPE,
    DOSE_RTOL,
    FIRST_2D_VERSION,
    NET_DOPING_RTOL,
    NON_DOPANT_FIELDS,
    OXIDE_MATCH_UM,
    READER_SCHEMA_VERSION,
    UM_TO_CM,
    SchemaError,
    check_units,
    check_version,
    dataset_units_key,
    sha256_file,
    sha256_text,
    stem_paths,
    validate_optional_blocks,
)

REMAP_WARN = 0.01      # ch04 tab:dd-struct dose check after remap: warn above 1 %
REMAP_RAISE = 0.10     # raise above 10 %


def _attr(v):
    if isinstance(v, bytes):
        return v.decode("utf-8")
    if isinstance(v, np.generic):
        return v.item()
    return v


def dual_widths(x) -> np.ndarray:
    """Control-volume widths of a 1D node mesh (half cells at the ends). sum(c w) == trapezoid integral exactly."""
    x = np.asarray(x, float)
    w = np.zeros_like(x)
    h = np.diff(x)
    w[:-1] += 0.5 * h
    w[1:] += 0.5 * h
    return w


def _remap_local(x_src, c_src, x_dst):
    """Dual-cell overlap remap (ch04 sec:dd-mesh). Fallback until d2-poisson's mesh.remap lands; same algorithm."""
    def edges(x):
        m = 0.5 * (x[1:] + x[:-1])
        return np.concatenate(([x[0]], m, [x[-1]]))
    eo, en = edges(np.asarray(x_src, float)), edges(np.asarray(x_dst, float))
    cum = np.concatenate(([0.0], np.cumsum(np.asarray(c_src, float) * np.diff(eo))))
    return np.diff(np.interp(en, eo, cum)) / np.diff(en)


def remap_conservative(x_src, c_src, x_dst):
    """Use mesh.remap.remap_conservative (d2-poisson) when present, else the identical local kernel."""
    try:
        from ..mesh.remap import remap_conservative as rc
    except ImportError:
        rc = _remap_local
    return rc(x_src, c_src, x_dst)


@dataclass
class Structure:
    """A process structure in device units (cm, cm^-3).

    1D: ``x`` is depth from the Si/SiO2 interface (cm, >= 0); arrays have shape (n,).
    2D: ``x`` is lateral position (cm, mask edge at 0), ``y`` is depth (cm, >= 0); arrays have shape (n_y, n_x).
    ``donors`` and ``acceptors`` include the sidecar background; ``species`` are the file's chemical fields.
    """
    dimension: int
    x: np.ndarray
    species: dict
    donors: np.ndarray
    acceptors: np.ndarray
    net_doping: np.ndarray
    t_ox: float                         # cm
    x_original_surface: float           # cm (<= 0)
    doses: dict                         # cm^-2 (1D trapezoid; 2D max over x of the depth integral)
    y: np.ndarray | None = None
    schema_version: str = "1.0"
    dopant_types: dict = field(default_factory=dict)
    background: dict | None = None
    oxide_known: bool = True
    dose_lost_to_oxide: dict = field(default_factory=dict)
    interface: dict | None = None
    supersaturation: np.ndarray | None = None
    provenance: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)

    # ------------------------------------------------------------ derived quantities
    @property
    def depth(self) -> np.ndarray:
        return self.y if self.dimension == 2 else self.x

    def dominant_dopant(self, kind: str) -> str | None:
        """Species of type ``kind`` ("n" or "p") with the largest dose, or None."""
        cand = [(self.doses[s], s) for s, t in self.dopant_types.items() if t == kind and s in self.doses]
        if cand:
            return max(cand)[1]
        if self.background and self.background["type"] == kind:
            return None
        return None

    def junction_depths(self, column: int | None = None) -> list[float]:
        """Depths (cm) where net doping changes sign, by linear interpolation between nodes (1D, or one 2D column;
        default the column at the largest lateral position, inside the opening)."""
        net = self.net_doping if self.dimension == 1 else self.net_doping[:, -1 if column is None else column]
        d = self.depth
        out = []
        s = np.sign(net)
        for i in np.nonzero(s[:-1] * s[1:] < 0)[0]:
            out.append(float(d[i] - net[i] * (d[i + 1] - d[i]) / (net[i + 1] - net[i])))
        return out

    def oxide_charge(self) -> dict:
        """Q_f default and high case from the A5 interface block (or the 1e10 / 3e11 fallback)."""
        return oxide_charge_defaults(self.interface)

    # ------------------------------------------------------------ adapters
    def doping_on(self, x_new_cm) -> tuple[np.ndarray, np.ndarray, dict]:
        """Remap donors and acceptors separately onto silicon nodes ``x_new_cm`` (1D, all >= 0) with the dual-cell
        overlap kernel; beyond the file's depth the deepest value (substrate) is used and recorded. Dose check after
        remap per ch04: warn above 1 %, raise above 10 %. Returns (Nd, Na, info)."""
        if self.dimension != 1:
            raise SchemaError("doping_on is the 1D adapter; use to_device2d for a 2D file")
        xn = np.asarray(x_new_cm, float)
        if xn.ndim != 1 or xn.size < 2 or not np.all(np.diff(xn) > 0) or xn[0] < 0:
            raise SchemaError("device silicon nodes must be strictly increasing with x >= 0")
        xs = self.x
        info = {"extended_beyond_file_cm": 0.0, "shorter_than_file_cm": 0.0, "remap": "dual-cell overlap"}
        if xn[-1] > xs[-1] * (1 + 1e-12):
            xs = np.append(xs, xn[-1])
            nd_s, na_s = np.append(self.donors, self.donors[-1]), np.append(self.acceptors, self.acceptors[-1])
            info["extended_beyond_file_cm"] = float(xn[-1] - self.x[-1])
            self.warnings.append(f"device mesh extends {info['extended_beyond_file_cm'] * 1e4:.4g} um beyond the "
                                 "file; deepest doping (substrate) used there")
        else:
            nd_s, na_s = self.donors, self.acceptors
        if xn[-1] < self.x[-1] * (1 - 1e-12):
            info["shorter_than_file_cm"] = float(self.x[-1] - xn[-1])
        if xn[0] > 0:
            raise SchemaError("device silicon mesh must start at the interface (x = 0)")
        nd = remap_conservative(xs, nd_s, xn)
        na = remap_conservative(xs, na_s, xn)
        wn = dual_widths(xn)
        for name, src, dst in (("donors", nd_s, nd), ("acceptors", na_s, na)):
            q0 = float(np.sum(src * dual_widths(xs)))       # source dose (file, plus any substrate extension)
            q1 = float(np.sum(dst * wn))                     # device dose on the new nodes
            rel = abs(q1 / q0 - 1.0) if q0 > 0 else 0.0
            info[f"{name}_dose_cm2"] = (q0, q1)
            info[f"{name}_dose_rel_change"] = rel
            if rel > REMAP_RAISE:
                raise SchemaError(f"{name}: dose changed {rel:.2%} in remap (ch04: raise above 10 %; device mesh "
                                  f"shorter than the file by {info['shorter_than_file_cm'] * 1e4:.4g} um?)")
            if rel > REMAP_WARN:
                self.warnings.append(f"{name}: dose changed {rel:.2%} in remap (ch04: warn above 1 %)")
        return nd, na, info

    def to_device1d(self, mesh=None, *, gate: bool | None = None, phi_ms: float = 0.0, Qf: float | str | None = None,
                    n_oxide: int = 40, first_cell_cm: float = 1e-8, contacts=None):
        """Build a Device1D. Without ``mesh`` the file's own depth nodes are used (no remap); with a gate
        (default: when the file has an oxide) SiO2 nodes from -t_ox to 0 are added, graded so the first cell at the
        interface is ``first_cell_cm`` (<= 0.1 nm, D5 guide). ``mesh`` may be a Mesh1D (cm) that already has the oxide
        or only silicon. Contacts default to "gate"/"substrate" (MOS) or "top"/"bottom" (two ohmic contacts).
        ``Qf``: None -> recipe default from the interface block (oxide_charge), "high" -> its high case, or a number
        in cm^-2. Returns the Device1D with provenance in ``device.provenance``."""
        from ..mesh.grid1d import Mesh1D
        from ..structure import Contact, Device1D

        if self.dimension != 1:
            raise SchemaError("to_device1d needs a 1D structure file (dimension 1); this file is 2D")
        if gate is None:
            gate = self.t_ox > 0
        if gate and not self.t_ox > 0:
            raise SchemaError("a gate needs an oxide, but the file's oxide thickness is 0"
                              + ("" if self.oxide_known else " (the writer was given no oxide)"))
        if mesh is None:
            xsi = self.x.copy()
            if gate:
                k = np.arange(n_oxide + 1)
                r = _grading_ratio(self.t_ox, first_cell_cm, n_oxide)
                pos = first_cell_cm * (r ** k - 1) / (r - 1) if r != 1.0 else first_cell_cm * k
                xox = -pos[::-1] * (self.t_ox / pos[-1])
                xall = np.concatenate((xox[:-1], xsi))
                mat = np.array(["SiO2"] * n_oxide + ["Si"] * (xsi.size - 1), dtype=object)
            else:
                xall, mat = xsi, np.array(["Si"] * (xsi.size - 1), dtype=object)
            mesh = Mesh1D(xall, mat)
        xm = np.asarray(mesh.x, float)
        si = xm >= -1e-15 * max(1.0, abs(xm).max())
        if gate and not np.any(xm < 0):
            raise SchemaError("gate requested but the mesh has no oxide nodes (x < 0)")
        if gate and abs(-xm[0] - self.t_ox) > OXIDE_MATCH_UM * UM_TO_CM:
            raise SchemaError(f"mesh oxide {(-xm[0]) * 1e7:.6g} nm differs from the file's {self.t_ox * 1e7:.6g} nm")
        Nd = np.zeros_like(xm)
        Na = np.zeros_like(xm)
        nd, na, info = self.doping_on(xm[si])
        Nd[si], Na[si] = nd, na
        if contacts is None:
            contacts = ([Contact("gate", 0, kind="gate", phi_ms=phi_ms), Contact("substrate", xm.size - 1)] if gate
                        else [Contact("top", 0), Contact("bottom", xm.size - 1)])
        qinfo = self.oxide_charge()
        if Qf is None:
            qf = qinfo["Qf"] if gate else 0.0
        elif Qf == "high":
            qf = qinfo["Qf_high"]
        else:
            qf = float(Qf)
            if not math.isfinite(qf):
                raise SchemaError("Qf must be finite (cm^-2)")
        dev = Device1D(mesh, Nd, Na, contacts, dopant_n=self.dominant_dopant("n") or "phosphorus",
                       dopant_p=self.dominant_dopant("p") or "boron", Qf=qf)
        dev.provenance = dict(self.provenance, remap=info, Qf_cm2=qf, Qf_rule=qinfo["rule"] if gate else "no gate",
                              Qf_source=qinfo["source"] if gate else "", Qf_high_cm2=qinfo["Qf_high"],
                              Dit_midgap=qinfo.get("Dit_midgap"), oxide_charge_warnings=qinfo["warnings"],
                              reader_warnings=list(self.warnings))
        return dev

    def to_device2d(self, mesh=None, *, gate: bool | None = None, phi_ms: float = 0.0, Qf: float | str | None = None,
                    n_oxide: int = 20, first_cell_cm: float = 1e-8, contacts=None):
        """Build a Device2D (x lateral, y depth, as the file: D6 guide sec. 6 default). Node arrays are [x, y]; the
        file's [y, x] fields are remapped with the tensor overlap kernel (mesh.remap.remap_tensor, donors and
        acceptors separately) onto the silicon nodes (y >= 0) and transposed once. Without ``mesh`` the file's own
        lines are used, plus SiO2 rows from -t_ox to 0 when there is a gate (default: when the file has an oxide).
        Dose check part (a) (guide D6 sec. 4): the double integral before and after remap, warn above 1 %, raise
        above 10 % (part (b), the sidecar's max-over-x depth dose, is checked by the reader). Default contacts:
        "gate" over the whole oxide top and "substrate" along the bottom (MOS), or "top" along y = 0 and "bottom"
        along the bottom; pass ``contacts`` (Contact2D list) for anything else."""
        from ..mesh.grid2d import Mesh2D
        from ..mesh.remap import remap_tensor
        from ..structure2d import Contact2D, Device2D

        if self.dimension != 2:
            raise SchemaError("to_device2d needs a 2D structure file (dimension 2)")
        if gate is None:
            gate = self.t_ox > 0
        if gate and not self.t_ox > 0:
            raise SchemaError("a gate needs an oxide, but the file's oxide thickness is 0")
        if mesh is None:
            ys = self.y.copy()
            if gate:
                k = np.arange(n_oxide + 1)
                r = _grading_ratio(self.t_ox, first_cell_cm, n_oxide)
                pos = first_cell_cm * (r ** k - 1) / (r - 1) if r != 1.0 else first_cell_cm * k
                yox = -pos[::-1] * (self.t_ox / pos[-1])
                yall = np.concatenate((yox[:-1], ys))
            else:
                yall = ys
            mesh = Mesh2D(self.x.copy(), yall)
            if gate:
                mesh.set_material("SiO2", yhi=0.0)
        ym = np.asarray(mesh.y, float)
        si = ym >= 0
        if gate and abs(-ym[0] - self.t_ox) > OXIDE_MATCH_UM * UM_TO_CM:
            raise SchemaError(f"mesh oxide {(-ym[0]) * 1e7:.6g} nm differs from the file's {self.t_ox * 1e7:.6g} nm")
        Nd = np.zeros(mesh.shape)
        Na = np.zeros(mesh.shape)
        info = {"remap": "tensor overlap (My C Mx^T)"}
        for name, src, dst in (("donors", self.donors, Nd), ("acceptors", self.acceptors, Na)):
            c = remap_tensor(src, self.y, self.x, ym[si], mesh.x)            # [y, x]
            dst[:, si] = c.T
            q0 = float(dual_widths(self.y) @ src @ dual_widths(self.x))
            q1 = float(dual_widths(ym[si]) @ c @ dual_widths(mesh.x))
            rel = abs(q1 / q0 - 1.0) if q0 > 0 else 0.0
            info[f"{name}_double_integral_cm1"] = (q0, q1)
            info[f"{name}_rel_change"] = rel
            if rel > REMAP_RAISE:
                raise SchemaError(f"{name}: 2D double integral changed {rel:.2%} in remap (raise above 10 %)")
            if rel > REMAP_WARN:
                self.warnings.append(f"{name}: 2D double integral changed {rel:.2%} in remap (warn above 1 %)")
        nx, ny = mesh.shape
        idx = lambda i, j: mesh.index(i, j)  # noqa: E731
        qinfo = self.oxide_charge()
        if contacts is None:
            bottom = idx(np.arange(nx), ny - 1)
            if gate:
                cb = float(np.mean((Nd - Na)[:, -1]))
                from ..constants import get_constants
                from ..structure2d import phi_mi_from_phi_ms
                c0 = get_constants("codata2022")
                contacts = [Contact2D("gate", idx(np.arange(nx), 0), kind="gate",
                                      phi_mi=phi_mi_from_phi_ms(phi_ms, cb, c0)),
                            Contact2D("substrate", bottom)]
                info["gate_phi_mi_note"] = ("phi_mi from phi_ms with codata2022 U_T and the bottom-row doping; pass "
                                            "contacts to use another constants mode")
            else:
                contacts = [Contact2D("top", idx(np.arange(nx), 0)), Contact2D("bottom", bottom)]
        if Qf is None:
            qf = qinfo["Qf"] if gate else 0.0
        elif Qf == "high":
            qf = qinfo["Qf_high"]
        else:
            qf = float(Qf)
            if not math.isfinite(qf):
                raise SchemaError("Qf must be finite (cm^-2)")
        dev = Device2D(mesh, Nd, Na, contacts, Qf=qf, dopant_n=self.dominant_dopant("n") or "phosphorus",
                       dopant_p=self.dominant_dopant("p") or "boron")
        dev.provenance = dict(self.provenance, remap=info, Qf_cm2=qf, Qf_rule=qinfo["rule"] if gate else "no gate",
                              Qf_source=qinfo["source"] if gate else "", reader_warnings=list(self.warnings))
        return dev


def _grading_ratio(total, first, n):
    """Ratio r with first * (r^n - 1)/(r - 1) = total (r = 1 when first * n >= total)."""
    if first * n >= total:
        return 1.0
    lo, hi = 1.0 + 1e-12, 2.0
    while first * (hi ** n - 1) / (hi - 1) < total:
        hi *= 2
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if first * (mid ** n - 1) / (mid - 1) < total:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# ---------------------------------------------------------------- reader
def _check_mesh(name, m, allow_negative):
    if m.ndim != 1 or m.size < 2:
        raise SchemaError(f"invariant 2: {name} must be a 1D grid of at least two nodes")
    if not np.all(np.isfinite(m)) or not np.all(np.diff(m) > 0):
        raise SchemaError(f"invariant 2: {name} must be finite and strictly increasing")
    if not allow_negative and m[0] < 0:
        raise SchemaError(f"invariant 2: {name} is depth and must be >= 0 (got {m[0]!r} um)")


def read_structure(path, thermal_history=None, reader_version: str = READER_SCHEMA_VERSION) -> Structure:
    """Read `<stem>.h5` + `<stem>.json` (``path`` may be the stem or either file) with every check in the module
    docstring. ``thermal_history``: optional path to the oxidation repo's thermal_history.json for the oxide
    cross-check. Raises SchemaError (a RefusalError) on any contract break."""
    import h5py

    h5p, jsp = stem_paths(path)
    if not h5p.is_file() or not jsp.is_file():
        raise SchemaError(f"structure pair not found: {h5p.name} and {jsp.name} must both exist")
    text = jsp.read_text(encoding="utf-8")
    try:
        side = json.loads(text)
    except json.JSONDecodeError as e:
        raise SchemaError(f"sidecar {jsp.name} is not valid JSON: {e}") from e
    warnings: list = []
    with h5py.File(h5p, "r") as f:
        attrs = {k: _attr(v) for k, v in f.attrs.items()}
        for key in ("schema_version", "sidecar_sha256", "dimension"):
            if key not in attrs:
                raise SchemaError(f"structure.h5 has no root attribute {key!r}")
        if attrs["sidecar_sha256"] != sha256_text(text):
            raise SchemaError("invariant 5: sidecar hash does not match the HDF5 root attribute (stale or edited "
                              "sidecar)")
        check_version(attrs["schema_version"], reader_version, "structure.h5")
        ver = check_version(side.get("schema_version"), reader_version, "structure.json")
        if str(attrs["schema_version"]) != str(side["schema_version"]):
            raise SchemaError(f"schema versions differ: structure.h5 {attrs['schema_version']}, sidecar "
                              f"{side['schema_version']}")
        if side.get("kind", "structure") != "structure":
            raise SchemaError(f"sidecar kind is {side.get('kind')!r}, expected 'structure'")
        dim = int(attrs["dimension"])
        if dim != int(side.get("dimension", dim)):
            raise SchemaError(f"dimension differs: structure.h5 {dim}, sidecar {side.get('dimension')}")
        if dim not in (1, 2):
            raise SchemaError(f"dimension {dim} not supported (1 or 2)")
        if dim == 2:
            if ver < FIRST_2D_VERSION:
                raise SchemaError(f"a 2D file needs schema >= 1.1 (got {side['schema_version']})")
            axes = side.get("axes") or {}
            if "depth" not in str(axes.get("y", "")) or "lateral" not in str(axes.get("x", "")):
                raise SchemaError("2D file: axes block must say y is depth and x is lateral (implant AXES_2D)")
            if "/mesh/y" not in f:
                raise SchemaError("2D file has no /mesh/y (depth)")
        elif "/mesh/y" in f:
            raise SchemaError("1D file carries /mesh/y; a 2D file must say dimension 2")
        units = side.get("units")
        check_units(units, dim)
        validate_optional_blocks(side)
        arrays, dattrs = {}, {}

        def visit(name, obj):
            if isinstance(obj, h5py.Dataset):
                p = "/" + name
                u = _attr(obj.attrs.get("units"))
                if u is None:
                    raise SchemaError(f"invariant 1: {p} has no units attribute")
                key = dataset_units_key(p)
                if key not in units:
                    raise SchemaError(f"invariant 1: sidecar has no units entry {key!r} for {p}")
                if u != units[key]:
                    raise SchemaError(f"invariant 1: {p} units {u!r} differ from the sidecar's {units[key]!r}")
                arrays[p] = np.asarray(obj[()], float)
                dattrs[p] = {k: _attr(v) for k, v in obj.attrs.items()}
        f.visititems(visit)

    for need in ("/mesh/x", "/fields/net_doping", "/layers/oxide_thickness", "/layers/x_original_surface"):
        if need not in arrays:
            raise SchemaError(f"structure.h5 has no {need}")
    x = arrays["/mesh/x"]
    _check_mesh("/mesh/x", x, allow_negative=(dim == 2))
    y = None
    if dim == 2:
        y = arrays["/mesh/y"]
        _check_mesh("/mesh/y", y, allow_negative=False)
    depth = y if dim == 2 else x
    shape = (y.size, x.size) if dim == 2 else (x.size,)

    entries = {e.get("name"): e for e in side.get("fields", [])}
    names = [p[len("/fields/"):] for p in arrays if p.startswith("/fields/")]
    for n in names:
        if n not in entries:
            raise SchemaError(f"sidecar fields[] has no entry for /fields/{n}")
    for n in entries:
        if n not in names:
            raise SchemaError(f"sidecar fields[] lists {n!r} but structure.h5 has no /fields/{n}")
    species, types = {}, {}
    for n in sorted(names):
        c = arrays[f"/fields/{n}"]
        if c.shape != shape:
            raise SchemaError(f"/fields/{n}: shape {c.shape} does not match the mesh {shape}")
        if n in NON_DOPANT_FIELDS:
            continue
        t_file = entries[n].get("dopant_type")
        t_dev = DOPANT_TYPE.get(n)
        if t_dev is None and t_file is None:
            raise SchemaError(f"unknown species {n!r}: no device type entry and no dopant_type in the file")
        if t_dev is not None and t_file is not None and t_dev != t_file:
            raise SchemaError(f"{n}: file says dopant_type {t_file!r}, device table says {t_dev!r}")
        if t_dev is None:
            warnings.append(f"{n}: species not in the device table; type {t_file!r} taken from the file (A1)")
        if entries[n].get("kind", "chemical") != "chemical":
            raise SchemaError(f"{n}: field kind {entries[n].get('kind')!r}, expected 'chemical'")
        if not np.all(np.isfinite(c)) or np.any(c < 0):
            raise SchemaError(f"invariant 2: {n} must be finite and >= 0")
        species[n] = c
        types[n] = t_dev or t_file
    if not species and not side.get("background"):
        raise SchemaError("no dopant field and no background: nothing to build a device from")

    net = arrays["/fields/net_doping"]
    activation = dattrs["/fields/net_doping"].get("activation")
    if activation != ACTIVATION:
        raise SchemaError(f"net_doping activation is {activation!r}; this reader knows only {ACTIVATION!r} "
                          "(C-11, C-31)")
    nd = np.zeros(shape)
    na = np.zeros(shape)
    for n, c in species.items():
        if types[n] == "n":
            nd = nd + c
        else:
            na = na + c
    bg = side.get("background")
    if bg:
        if bg["type"] == "n":
            nd = nd + float(bg["concentration_cm3"])
        else:
            na = na + float(bg["concentration_cm3"])
        battr = dattrs["/fields/net_doping"].get("background_cm3")
        signed = (1.0 if bg["type"] == "n" else -1.0) * float(bg["concentration_cm3"])
        if battr is not None and abs(float(battr) - signed) > 1e-12 * max(1.0, abs(signed)):
            raise SchemaError("net_doping background_cm3 attribute differs from the sidecar background block")
    resid = np.abs(net - (nd - na)) / np.maximum(nd + na, 1.0)
    if resid.max() > NET_DOPING_RTOL:
        raise SchemaError(f"invariant 3: net_doping differs from the species (+ background) by {resid.max():.3g} "
                          f"relative (> {NET_DOPING_RTOL:g})")

    # invariant 4 and the recipe dose check
    checks = side.get("checks") or {}
    stored = checks.get("dose_cm2") or {}
    doses, lost = {}, {}
    for n, c in species.items():
        integ = np.trapezoid(c, depth * UM_TO_CM, axis=0)
        doses[n] = float(np.max(integ)) if dim == 2 else float(integ)
        ref = stored.get(n)
        if ref is None:
            warnings.append(f"{n}: sidecar checks.dose_cm2 has no entry; dose not cross-checked")
        elif not (ref > 0 and abs(doses[n] / ref - 1.0) <= DOSE_RTOL) and not (ref == 0 and doses[n] == 0):
            raise SchemaError(f"invariant 4: {n} trapezoid dose {doses[n]:.10g} cm^-2 differs from the sidecar's "
                              f"{ref:.10g}")
    for n, chk in (checks.get("dose_check") or {}).items():
        if n not in species:
            raise SchemaError(f"checks.dose_check names {n!r}, which the file does not carry")
        q = float(chk.get("recipe_dose_cm2", float("nan")))
        tol = float(chk.get("tolerance", 1e-3))
        if not q > 0:
            raise SchemaError(f"{n}: dose_check.recipe_dose_cm2 must be positive")
        sf = chk.get("shortfall") or {}
        frac = float(sf.get("above_surface_fraction", 0.0)) + float(sf.get("beyond_grid_fraction", 0.0))
        lost_n = float(chk.get("dose_lost_to_oxide_cm2", 0.0))
        expected = q * (1.0 - frac) - lost_n
        if not expected > 0:
            raise SchemaError(f"{n}: expected silicon dose {expected:.4g} cm^-2 is not positive")
        rel = abs(doses[n] / expected - 1.0)
        if rel > tol:
            hint = ("" if "dose_lost_to_oxide_cm2" in chk else
                    "; if dopant moved into a growing oxide the file must record dose_lost_to_oxide_cm2 (schema 1.2 "
                    "A3)")
            raise SchemaError(f"{n}: silicon dose {doses[n]:.6g} cm^-2 against expected {expected:.6g} (recipe "
                              f"{q:.6g} - shortfall - lost to oxide {lost_n:.6g}), relative {rel:.3g} > {tol:g}{hint}")
        if "dose_lost_to_oxide_cm2" in chk:
            lost[n] = lost_n

    # oxide
    t_ox_um = float(arrays["/layers/oxide_thickness"])
    x_orig_um = float(arrays["/layers/x_original_surface"])
    if not (math.isfinite(t_ox_um) and t_ox_um >= 0 and math.isfinite(x_orig_um) and x_orig_um <= 0):
        raise SchemaError("oxide thickness must be >= 0 and x_original_surface <= 0 (finite)")
    oxide_known = True
    file_warnings = list(side.get("warnings", []))
    if any("no oxide given" in str(w) for w in file_warnings):
        oxide_known = False
    ox = side.get("oxide")
    if ox is not None:
        if abs(float(ox["thickness_um"]) - t_ox_um) > OXIDE_MATCH_UM:
            raise SchemaError(f"oxide block thickness {ox['thickness_um']} um differs from /layers/oxide_thickness "
                              f"{t_ox_um} um by more than {OXIDE_MATCH_UM:g} um (A4)")
        oxide_known = True
    th_info = None
    if thermal_history is not None:
        thp = Path(thermal_history)
        th = json.loads(thp.read_text(encoding="utf-8"))
        if th.get("kind") != "thermal_history":
            raise SchemaError(f"{thp.name} is not a thermal_history file (kind {th.get('kind')!r})")
        check_version(th.get("schema_version"), "1.0", "thermal_history.json")
        if (th.get("units") or {}).get("x_oxide") != "um":
            raise SchemaError("thermal_history units x_oxide must be 'um'")
        last = float(th["x_oxide_um"][-1])
        digest = sha256_file(thp)
        if ox is not None and ox.get("thermal_history_sha256") and ox["thermal_history_sha256"] != digest:
            raise SchemaError("oxide.thermal_history_sha256 does not match the given thermal_history.json")
        if abs(last - t_ox_um) > OXIDE_MATCH_UM:
            raise SchemaError(f"thermal history ends at {last} um oxide but the structure file has {t_ox_um} um "
                              f"(differ by more than {OXIDE_MATCH_UM:g} um)")
        th_side = side.get("thermal_history") or {}
        rec = (th_side.get("recipe") or {}).get("sha256")
        if rec and rec != (th.get("recipe") or {}).get("sha256"):
            raise SchemaError("structure sidecar's thermal_history recipe hash differs from the given file's")
        th_info = {"path": thp.name, "sha256": digest, "x_oxide_last_um": last}
    if dim == 1 and not oxide_known and t_ox_um == 0.0:
        warnings.append("the writer was given no oxide: oxide thickness 0; a MOS device cannot be built from this "
                        "file")

    prov = {
        "structure_schema": str(side["schema_version"]), "reader_schema": reader_version,
        "reader": f"drift_diffusion_tcad {__version__}", "structure_file": h5p.name,
        "structure_sha256": sha256_file(h5p), "sidecar_sha256": attrs["sidecar_sha256"],
        "producer": side.get("producer"), "recipe": side.get("recipe"),
        "parameter_sets": side.get("parameter_sets"), "process_constants": side.get("constants"),
        "activation": activation, "file_warnings": file_warnings, "background": bg,
        "dimension": dim, "dose_kind": checks.get("dose_kind"),
    }
    for key in ("interface", "oxide", "uncertainty", "derived", "variant", "run_id", "axes", "lateral", "ted",
                "thermal_history"):
        if key in side:
            prov[key] = side[key]
    if th_info:
        prov["thermal_history_file"] = th_info
    sup = arrays.get("/fields/interstitial_supersaturation")
    return Structure(dimension=dim, x=x * UM_TO_CM, y=None if y is None else y * UM_TO_CM, species=species,
                     donors=nd, acceptors=na, net_doping=net, t_ox=t_ox_um * UM_TO_CM,
                     x_original_surface=x_orig_um * UM_TO_CM, doses=doses, schema_version=str(side["schema_version"]),
                     dopant_types=types, background=bg, oxide_known=oxide_known, dose_lost_to_oxide=lost,
                     interface=side.get("interface"), supersaturation=sup, provenance=prov, warnings=warnings)
