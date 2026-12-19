"""Markowich scaling (D0; ch04 eq. dd-poisson-scaled; Markowich 1986 eq. 2.4.9-2.4.17).

x = L x^, psi = U_T psi^, (n, p, C) = C0 (n^, p^, C^), mu = mu0 mu^, J = q U_T C0 mu0 / L J^.
lambda^2 = eps U_T / (q C0 L^2), delta^2 = n_i / C0.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .constants import Constants


@dataclass(frozen=True)
class Scale:
    L: float      # cm
    Vt: float     # V
    C0: float     # cm^-3
    mu0: float = 1.0  # cm^2/(V s)

    @classmethod
    def for_device(cls, L: float, C0: float, consts: Constants, mu0: float = 1.0) -> "Scale":
        return cls(L=float(L), Vt=consts.Vt, C0=float(C0), mu0=float(mu0))

    def lambda2(self, eps_abs: float, q: float) -> float:
        """Scaled Debye length squared eps U_T / (q C0 L^2)."""
        return eps_abs * self.Vt / (q * self.C0 * self.L ** 2)

    def delta2(self, ni: float) -> float:
        return ni / self.C0

    @property
    def J0(self) -> float:
        """Current-density unit divided by q (multiply by q for A/cm^2)."""
        return self.Vt * self.C0 * self.mu0 / self.L

    def scale(self, x=None, psi=None, n=None, p=None):
        """Return the scaled tuple (x^, psi^, n^, p^); None entries pass through."""
        f = lambda a, s: None if a is None else np.asarray(a, dtype=float) / s  # noqa: E731
        return f(x, self.L), f(psi, self.Vt), f(n, self.C0), f(p, self.C0)

    def unscale(self, x=None, psi=None, n=None, p=None):
        f = lambda a, s: None if a is None else np.asarray(a, dtype=float) * s  # noqa: E731
        return f(x, self.L), f(psi, self.Vt), f(n, self.C0), f(p, self.C0)
