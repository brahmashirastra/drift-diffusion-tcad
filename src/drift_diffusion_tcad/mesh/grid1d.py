"""1D box-method mesh (core data structure; constructors and refinement owned by d2-poisson).

Nodes x[0..N-1] in cm, strictly increasing. Edge i joins nodes i and i+1, length h[i]. Each edge (cell) carries a
material name ("Si" or "SiO2"); a node's control volume is half of each adjacent edge (dual volume ``vol``).
Interface nodes between two materials belong to both; their dual volume is split per material by ``vol_by_material``.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..errors import RefusalError


@dataclass
class Mesh1D:
    x: np.ndarray
    material: np.ndarray = field(default=None)  # per edge, dtype object/str, length N-1; default all "Si"

    def __post_init__(self):
        self.x = np.asarray(self.x, dtype=float)
        if self.x.ndim != 1 or self.x.size < 2:
            raise RefusalError("mesh needs at least 2 nodes")
        if not np.all(np.diff(self.x) > 0):
            raise RefusalError("mesh nodes must be strictly increasing")
        if self.material is None:
            self.material = np.array(["Si"] * (self.x.size - 1), dtype=object)
        else:
            self.material = np.asarray(self.material, dtype=object)
            if self.material.shape != (self.x.size - 1,):
                raise RefusalError("material must give one name per edge (N-1)")

    @property
    def n_nodes(self) -> int:
        return int(self.x.size)

    @property
    def h(self) -> np.ndarray:
        """Edge lengths (cm), length N-1."""
        return np.diff(self.x)

    @property
    def vol(self) -> np.ndarray:
        """Dual (control) volume per node (cm), length N."""
        h = self.h
        v = np.zeros(self.n_nodes)
        v[:-1] += 0.5 * h
        v[1:] += 0.5 * h
        return v

    def vol_by_material(self, name: str) -> np.ndarray:
        """Part of each node's dual volume that lies in material ``name`` (cm)."""
        h = np.where(self.material == name, self.h, 0.0)
        v = np.zeros(self.n_nodes)
        v[:-1] += 0.5 * h
        v[1:] += 0.5 * h
        return v

    def node_in(self, name: str) -> np.ndarray:
        """Boolean mask: node touches an edge of material ``name``."""
        return self.vol_by_material(name) > 0.0

    @classmethod
    def uniform(cls, a: float, b: float, n: int, material: str = "Si") -> "Mesh1D":
        return cls(np.linspace(a, b, int(n)), np.array([material] * (int(n) - 1), dtype=object))
