"""Bulk recombination (D3; tcad-plan vol1 ch04 sec. Recombination). Each rate returns (R, dR/dn, dR/dp), R in
cm^-3 s^-1, positive for net recombination.

- SRH, single mid-gap level (n1 = p1 = n_i, DEVSIM simple_physics.py line 257, source-read):
  R = (n p - n_i^2) / (tau_p (n + n1) + tau_n (p + p1)).
- Doping-dependent lifetime tau = tau0 / (1 + N_total/N_ref), Selberherr 1984 table sets (dev.srh.tauN.set*;
  default set 3: tau_n0 3.95e-4 s, tau_p0 3.52e-5 s, N_ref 7.1e15 cm^-3). At 1e18: tau_n 2.785e-6 s,
  tau_p 2.482e-7 s (verify-report E5; the older "2.51e-7" was the effective minority-hole lifetime).
- Auger (Dziewior & Schmid 1977 Table I, page read; dev.auger.Cn/Cp VERIFIED): R = (C_n n + C_p p)(n p - n_i^2),
  C_n 2.8e-31, C_p 9.9e-32 cm^6/s at 300 K.
- Radiative (optional): R = B (n p - n_i^2), B = 4.73e-15 cm^3/s (Trupke 2003 Table I, text-only; never matters
  for the device gates, models-report finding 8).

``ni_eff`` (array or scalar) replaces consts.ni where band-gap narrowing is on (bgn.py gives the matched n_ie).
"""
from __future__ import annotations

import numpy as np

from ..errors import RefusalError

AUGER_DZIEWIOR = {"Cn": 2.8e-31, "Cp": 9.9e-32}       # cm^6/s, 300 K (dev.auger.Cn, dev.auger.Cp)
RADIATIVE_B_TRUPKE = 4.73e-15                         # cm^3/s, 300 K, text-only
DEVSIM_TAU = 1e-5                                     # s, dev.srh.tau.devsim (simple_physics.py lines 140-141)

# Selberherr 1984 doping-dependent SRH lifetime sets (tcad-plan constants rows dev.srh.tauN.set*):
# (tau_n0 s, N_ref_n cm^-3, tau_p0 s, N_ref_p cm^-3)
LIFETIME_SETS = {
    "selberherr1": (5.0e-5, 5.0e16, 5.0e-5, 5.0e16),
    "selberherr2": (3.94e-4, 7.1e15, 3.94e-5, 7.1e15),
    "selberherr3": (3.95e-4, 7.1e15, 3.52e-5, 7.1e15),
    "selberherr5": (1.0e-5, 3.0e17, 1.0e-5, 3.0e17),
}


def _ni(consts, ni_eff):
    return consts.ni if ni_eff is None else np.asarray(ni_eff, float)


def _dens(n, p):
    n = np.asarray(n, float)
    p = np.asarray(p, float)
    if np.any(~np.isfinite(n)) or np.any(~np.isfinite(p)):
        raise RefusalError("carrier densities must be finite")
    return n, p


def _tau(tau, fallback, name):
    t = fallback if tau is None else tau
    if t is None:
        raise RefusalError(f"{name} not given and the constants set carries none")
    t = np.asarray(t, float)
    if np.any(~(t > 0)):
        raise RefusalError(f"{name} must be positive")
    return t


def srh(n, p, consts, tau_n=None, tau_p=None, n1=None, p1=None, ni_eff=None):
    """SRH rate and derivatives. tau default: consts.tau_n/tau_p (parity 1e-5); n1 = p1 = n_i (mid-gap) default."""
    n, p = _dens(n, p)
    ni = _ni(consts, ni_eff)
    tn = _tau(tau_n, consts.tau_n, "tau_n")
    tp = _tau(tau_p, consts.tau_p, "tau_p")
    n1 = ni if n1 is None else np.asarray(n1, float)
    p1 = ni if p1 is None else np.asarray(p1, float)
    num = n * p - ni * ni
    den = tp * (n + n1) + tn * (p + p1)
    R = num / den
    dRdn = (p * den - num * tp) / (den * den)
    dRdp = (n * den - num * tn) / (den * den)
    return R, dRdn, dRdp


def auger(n, p, consts, Cn=AUGER_DZIEWIOR["Cn"], Cp=AUGER_DZIEWIOR["Cp"], ni_eff=None):
    """Auger rate (C_n n + C_p p)(n p - n_i^2) and derivatives (Dziewior-Schmid coefficients by default)."""
    n, p = _dens(n, p)
    ni = _ni(consts, ni_eff)
    if Cn < 0 or Cp < 0:
        raise RefusalError("Auger coefficients must be non-negative")
    num = n * p - ni * ni
    c = Cn * n + Cp * p
    return c * num, Cn * num + c * p, Cp * num + c * n


def radiative(n, p, consts, B=RADIATIVE_B_TRUPKE, ni_eff=None):
    """Radiative rate B (n p - n_i^2) and derivatives."""
    n, p = _dens(n, p)
    ni = _ni(consts, ni_eff)
    if B < 0:
        raise RefusalError("radiative coefficient must be non-negative")
    return B * (n * p - ni * ni), B * p, B * n


def lifetime_doping(N_total, carrier="n", lifetime_set="selberherr3", tau0=None, N_ref=None):
    """tau(N) = tau0 / (1 + N_total/N_ref) (total doping). Explicit tau0, N_ref override the named set."""
    N = np.asarray(N_total, float)
    if np.any(~np.isfinite(N)) or np.any(N < 0):
        raise RefusalError("total doping must be finite and non-negative")
    if lifetime_set not in LIFETIME_SETS and (tau0 is None or N_ref is None):
        raise RefusalError(f"unknown lifetime set {lifetime_set!r}; one of {tuple(LIFETIME_SETS)}")
    c = str(carrier).lower()[0]
    if c not in ("n", "p", "e", "h"):
        raise RefusalError(f"unknown carrier {carrier!r}")
    if lifetime_set in LIFETIME_SETS:
        tn0, Nn, tp0, Np = LIFETIME_SETS[lifetime_set]
        t0, Nr = (tn0, Nn) if c in ("n", "e") else (tp0, Np)
    t0 = t0 if tau0 is None else float(tau0)
    Nr = Nr if N_ref is None else float(N_ref)
    if not (t0 > 0 and Nr > 0):
        raise RefusalError("tau0 and N_ref must be positive")
    return t0 / (1.0 + N / Nr)


def net_recombination(n, p, consts, models, device=None, ni_eff=None):
    """Sum of the recombination paths a ModelSet switches on, with derivatives (per node).

    SRH lifetimes: models.lifetime == 'constant' uses models.tau_n/tau_p (else consts, else DEVSIM 1e-5);
    'doping' uses lifetime_doping(device.total, ...)."""
    n, p = _dens(n, p)
    R = np.zeros(np.broadcast(n, p).shape)
    dRn = np.zeros_like(R)
    dRp = np.zeros_like(R)
    paths = tuple(models.recombination or ())
    if "srh" in paths:
        if models.lifetime == "doping":
            if device is None:
                raise RefusalError("doping-dependent lifetimes need the device (total doping)")
            tn = lifetime_doping(device.total, "n", models.lifetime_set)
            tp = lifetime_doping(device.total, "p", models.lifetime_set)
        else:
            tn = models.tau_n if models.tau_n is not None else (consts.tau_n or DEVSIM_TAU)
            tp = models.tau_p if models.tau_p is not None else (consts.tau_p or DEVSIM_TAU)
        r, a, b = srh(n, p, consts, tn, tp, ni_eff=ni_eff)
        R, dRn, dRp = R + r, dRn + a, dRp + b
    if models.auger or "auger" in paths:
        r, a, b = auger(n, p, consts, models.auger_Cn, models.auger_Cp, ni_eff=ni_eff)
        R, dRn, dRp = R + r, dRn + a, dRp + b
    if models.radiative or "radiative" in paths:
        r, a, b = radiative(n, p, consts, ni_eff=ni_eff)
        R, dRn, dRp = R + r, dRn + a, dRp + b
    return R, dRn, dRp
