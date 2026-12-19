"""Recombination and mobility used by the D3 solver until the physics module (D7 owner) is merged.

Same formulas as the D3 guide sec. 2 (research/1219/guides/D3.md):
  R_SRH = (n p - n_i^2) / (tau_p (n + n_1) + tau_n (p + p_1)),  n_1 = p_1 = n_i (DEVSIM simple_physics.py l.257)
  R_Aug = (C_n n + C_p p)(n p - n_i^2)
Each returns (R, dR/dn, dR/dp) in cm^-3 s^-1 and cm^-3 s^-1 per cm^-3.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Recombination:
    """SRH (+ optional Auger) parameters. tau in s; tau = None or inf switches SRH off. C_n, C_p in cm^6/s."""
    tau_n: float | None = 1e-5
    tau_p: float | None = 1e-5
    n1: float | None = None   # None -> n_i
    p1: float | None = None
    C_n: float = 0.0
    C_p: float = 0.0

    @property
    def srh_on(self) -> bool:
        return (self.tau_n is not None and self.tau_p is not None and np.isfinite(self.tau_n)
                and np.isfinite(self.tau_p) and self.tau_n < 1e29 and self.tau_p < 1e29)

    def rate(self, n, p, ni):
        n = np.asarray(n, float)
        p = np.asarray(p, float)
        num = n * p - ni * ni
        R = np.zeros_like(n)
        Rn = np.zeros_like(n)
        Rp = np.zeros_like(n)
        if self.srh_on:
            n1 = ni if self.n1 is None else self.n1
            p1 = ni if self.p1 is None else self.p1
            D = self.tau_p * (n + n1) + self.tau_n * (p + p1)
            R += num / D
            Rn += p / D - num * self.tau_p / D**2
            Rp += n / D - num * self.tau_n / D**2
        if self.C_n or self.C_p:
            a = self.C_n * n + self.C_p * p
            R += a * num
            Rn += self.C_n * num + a * p
            Rp += self.C_p * num + a * n
        return R, Rn, Rp


@dataclass(frozen=True)
class ConstantMobility:
    """Constant mobilities (cm^2/(V s)); the D3 regression default is DEVSIM's 400/200."""
    mu_n: float = 400.0
    mu_p: float = 200.0

    def edge(self, Nd_edge, Na_edge):
        shape = np.shape(Nd_edge)
        return np.full(shape, float(self.mu_n)), np.full(shape, float(self.mu_p))
