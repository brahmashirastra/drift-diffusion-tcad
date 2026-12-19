"""Core device and state containers shared by all solvers (owned by lead; change only via INTERFACE.md).

Device1D: mesh + node doping (cm^-3, both >= 0) + contacts. State1D: psi (V, from the intrinsic level at the
reference temperature), n, p (cm^-3) at the nodes. All arrays have length mesh.n_nodes.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .constants import Constants
from .errors import RefusalError
from .mesh.grid1d import Mesh1D


@dataclass
class Contact:
    """A contact on a node. kind: "ohmic" | "gate" | "schottky". For "gate": work-function difference phi_ms (V)
    and oxide is part of the mesh; for "schottky": barrier height (eV) and Richardson constant (A/cm^2K^2)."""
    name: str
    node: int
    kind: str = "ohmic"
    phi_ms: float | None = None
    barrier: float | None = None
    richardson: float | None = None
    surface_recomb: float | None = None  # cm/s, None = infinite (ideal ohmic)


@dataclass
class Device1D:
    mesh: Mesh1D
    Nd: np.ndarray
    Na: np.ndarray
    contacts: list[Contact] = field(default_factory=list)
    dopant_n: str = "phosphorus"   # names the Masetti parameter row
    dopant_p: str = "boron"
    Qf: float = 0.0                # fixed oxide sheet charge at the Si/SiO2 interface, cm^-2 (q units)

    def __post_init__(self):
        n = self.mesh.n_nodes
        self.Nd = np.broadcast_to(np.asarray(self.Nd, float), (n,)).copy()
        self.Na = np.broadcast_to(np.asarray(self.Na, float), (n,)).copy()
        if np.any(self.Nd < 0) or np.any(self.Na < 0) or not np.all(np.isfinite(self.Nd + self.Na)):
            raise RefusalError("doping must be finite and non-negative")

    @property
    def net(self) -> np.ndarray:
        """Net doping C = N_D - N_A (charge)."""
        return self.Nd - self.Na

    @property
    def total(self) -> np.ndarray:
        """Total doping N_D + N_A (mobility uses this, never net)."""
        return self.Nd + self.Na

    def contact(self, name: str) -> Contact:
        for c in self.contacts:
            if c.name == name:
                return c
        raise KeyError(name)


@dataclass
class State1D:
    psi: np.ndarray
    n: np.ndarray
    p: np.ndarray

    def copy(self) -> "State1D":
        return State1D(self.psi.copy(), self.n.copy(), self.p.copy())

    def quasi_fermi(self, consts: Constants):
        """(phi_n, phi_p) in V: n = n_i exp((psi - phi_n)/U_T), p = n_i exp((phi_p - psi)/U_T)."""
        Vt, ni = consts.Vt, consts.ni
        return self.psi - Vt * np.log(self.n / ni), self.psi + Vt * np.log(self.p / ni)


@dataclass
class Result:
    """Base result: state + provenance (constants mode, n_i source, models, iterations, converged flag)."""
    state: State1D
    provenance: dict
    iterations: int = 0
    converged: bool = True


@dataclass
class BiasResult(Result):
    """Drift-diffusion result at one bias. Currents in A/cm^2 (1D), sign: conventional current from the
    first contact into the device is positive... see INTERFACE.md sec. Currents."""
    bias: dict = field(default_factory=dict)          # contact name -> V
    current: dict = field(default_factory=dict)       # contact name -> A/cm^2 (terminal, minority+recombination)
    Jn: np.ndarray | None = None                       # per edge, A/cm^2
    Jp: np.ndarray | None = None
