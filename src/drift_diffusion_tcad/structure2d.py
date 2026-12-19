"""2D device and result containers (D6; owner d6-2d). Lead may re-export them from ``structure``.

Device2D: Mesh2D + node doping arrays (nx, ny) in cm^-3 (zero outside the semiconductor), contacts as node sets,
fixed interface sheet charge Q_f (cm^-2, in units of q) on Si/SiO2 interface nodes.
Axis convention (D6 guide sec. 6, default yes): x lateral, y depth, as in schema-1.1 2D structure files; node
arrays are indexed [i, j] = [x, y] (the reader transposes the file's [y, x] arrays once).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .constants import Constants
from .errors import RefusalError
from .mesh.grid2d import Mesh2D


@dataclass
class Contact2D:
    """A contact on a set of mesh nodes (flat indices, all on mesh lines).

    kind "ohmic": psi = V + U_T asinh(C/2 n_i) at each node (charge-neutral, majority carrier first);
    kind "gate": psi = V - phi_mi on every node, phi_mi = metal work function minus the intrinsic-level work function
    of silicon (V); a midgap metal (DEVSIM's oxide contact) has phi_mi = 0. For a gate with work-function
    difference phi_ms to a bulk of net doping C_bulk: phi_mi = phi_ms - psi_bulk, psi_bulk = U_T asinh(C_bulk/2n_i),
    which gives psi_gate = V_G - phi_ms + psi_bulk (referee fix 1); see ``phi_mi_from_phi_ms``.
    """
    name: str
    nodes: np.ndarray
    kind: str = "ohmic"
    phi_mi: float = 0.0

    def __post_init__(self):
        self.nodes = np.unique(np.asarray(self.nodes, dtype=np.int64).ravel())
        if self.nodes.size == 0:
            raise RefusalError(f"contact {self.name!r} has no nodes (is it on a mesh line?)")
        if self.kind not in ("ohmic", "gate"):
            raise RefusalError(f"contact kind {self.kind!r} not supported in 2D (ohmic, gate)")


def phi_mi_from_phi_ms(phi_ms: float, C_bulk: float, consts: Constants) -> float:
    """phi_mi = phi_ms - U_T asinh(C_bulk / 2 n_i) (V)."""
    return float(phi_ms - consts.Vt * np.arcsinh(C_bulk / (2.0 * consts.ni)))


@dataclass
class Device2D:
    mesh: Mesh2D
    Nd: np.ndarray
    Na: np.ndarray
    contacts: list = field(default_factory=list)
    Qf: float = 0.0                        # cm^-2 (q units) at Si/SiO2 interface nodes
    semiconductor: str = "Si"
    eps_r: dict = field(default_factory=dict)   # optional {material: eps_r} overrides; default from Constants
    dopant_n: str = "phosphorus"
    dopant_p: str = "boron"

    def __post_init__(self):
        shp = self.mesh.shape
        self.Nd = np.broadcast_to(np.asarray(self.Nd, float), shp).copy()
        self.Na = np.broadcast_to(np.asarray(self.Na, float), shp).copy()
        if np.any(self.Nd < 0) or np.any(self.Na < 0) or not np.all(np.isfinite(self.Nd + self.Na)):
            raise RefusalError("doping must be finite and non-negative")
        semi = self.mesh.node_in(self.semiconductor).reshape(shp)
        self.Nd[~semi] = 0.0
        self.Na[~semi] = 0.0
        names = [c.name for c in self.contacts]
        if len(set(names)) != len(names):
            raise RefusalError("contact names must be unique")
        allnodes = np.concatenate([c.nodes for c in self.contacts]) if self.contacts else np.zeros(0, int)
        if allnodes.size != np.unique(allnodes).size:
            raise RefusalError("a node belongs to two contacts")
        if allnodes.size and (allnodes.min() < 0 or allnodes.max() >= self.mesh.n_nodes):
            raise RefusalError("contact node index out of range")
        active = self.mesh.graph().active()
        for c in self.contacts:
            if not np.all(active[c.nodes]):
                raise RefusalError(f"contact {c.name!r} touches a void node")
            if c.kind == "ohmic" and not np.all(semi.ravel()[c.nodes]):
                raise RefusalError(f"ohmic contact {c.name!r} must lie on semiconductor nodes")

    @property
    def net(self) -> np.ndarray:
        return self.Nd - self.Na

    @property
    def total(self) -> np.ndarray:
        return self.Nd + self.Na

    def contact(self, name) -> Contact2D:
        for c in self.contacts:
            if c.name == name:
                return c
        raise KeyError(name)

    def eps_by_material(self, consts: Constants) -> dict:
        """{material: absolute permittivity F/cm}. Si and SiO2 from the constants set unless overridden."""
        base = {"Si": consts.eps_si, "SiO2": consts.eps_ox}
        base.update(self.eps_r)
        out = {}
        for m in self.mesh.materials():
            if m not in base:
                raise RefusalError(f"no relative permittivity for material {m!r}; pass Device2D.eps_r")
            out[m] = base[m] * consts.eps0
        return out


@dataclass
class Result2D:
    """psi (V), n, p (cm^-3), arrays (nx, ny); contact_charge {name: C/cm}; provenance; iterations; converged.
    n, p are zero on nodes without semiconductor area."""
    psi: np.ndarray
    n: np.ndarray
    p: np.ndarray
    provenance: dict
    iterations: int = 0
    converged: bool = True
    contact_charge: dict = field(default_factory=dict)
    gauss_residual: float = 0.0           # |sum of contact charges + space charge + sheet charge| (C/cm)
    gauss_scale: float = 0.0              # sum |rho A| + sum |Q_c| for relative checks
    current: dict = field(default_factory=dict)   # drift-diffusion: {contact: A/cm, from contact into device}
    bias: dict = field(default_factory=dict)
