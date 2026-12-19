"""Scharfetter-Gummel edge fluxes with derivatives (D3; ch04 eq. dd-sg; D1 guide sec. 2 sign map).

Fluxes are J/q in cm^-2 s^-1, positive in +x (from node i to node j = i+1), Delta = (psi_j - psi_i)/U_T:
  Fn = (mu U_T/h) [B(Delta) n_j - B(-Delta) n_i]
  Fp = (mu U_T/h) [B(Delta) p_i - B(-Delta) p_j]
Each function returns (F, dF/dpsi_i, dF/dpsi_j, dF/d(dens)_i, dF/d(dens)_j); psi derivatives are per volt.
"""
from __future__ import annotations

import numpy as np

try:
    from ..kernels.bernoulli import bernoulli_pair as _bern  # type: ignore
except Exception:  # pragma: no cover
    from .bernoulli_local import bernoulli_and_derivative as _bern


def sg_flux_n(psi_i, psi_j, n_i, n_j, h, mu, Vt):
    d = (np.asarray(psi_j, float) - np.asarray(psi_i, float)) / Vt
    Bp, dB = _bern(d)
    Bm = Bp + d
    c = mu * Vt / h
    F = c * (Bp * n_j - Bm * n_i)
    dFdpj = c * (dB * n_j - (dB + 1.0) * n_i) / Vt
    return F, -dFdpj, dFdpj, -c * Bm, c * Bp


def sg_flux_p(psi_i, psi_j, p_i, p_j, h, mu, Vt):
    d = (np.asarray(psi_j, float) - np.asarray(psi_i, float)) / Vt
    Bp, dB = _bern(d)
    Bm = Bp + d
    c = mu * Vt / h
    F = c * (Bp * p_i - Bm * p_j)
    dFdpj = c * (dB * p_i - (dB + 1.0) * p_j) / Vt
    return F, -dFdpj, dFdpj, c * Bp, -c * Bm
