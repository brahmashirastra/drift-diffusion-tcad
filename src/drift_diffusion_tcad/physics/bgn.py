"""Band-gap narrowing in matched bundles (tcad-plan vol1 ch04 par. Band-gap narrowing, referee fix 8, verify A8).

An apparent narrowing is fitted against one n_i, so it only comes as a set:
- ``none``: n_i 1.0e10 (the lock), no narrowing. Every v1.0 test.
- ``klaassen`` (default when narrowing is on): n_i 1.0e10 with Klaassen's unified set
  dEg = V1 (F + sqrt(F^2 + C)), F = ln(N/N0), V1 6.92 mV, N0 1.3e17 cm^-3, C 0.5 (Taur-Ning eq. 9.18, registry read),
  applied to N_D in n-type and N_A in p-type silicon (the majority dopant).
- ``slotboom``: Slotboom & de Graaff 1976 eq. 18, V1 9 mV, N0 1e17, C 0.5 (dev.bgn.slotboom.*, VERIFIED), valid
  only with their own n_i0(T)^2 = C_s T^3 exp(-V_g0/U_T), C_s 9.6e32 cm^-6 K^-3, V_g0 1.206 V (eqs. 4-7, p.858;
  inputs secondary), n_i0(300 K) = 1.19e10. The run constants must carry that n_i (``slotboom_constants``).
- Mixed sets are refused (ProvenanceError): Slotboom with the 1.0e10 lock (n_ie^2 30 % low), Klaassen or no BGN with
  any n_i other than 1.0e10, any apparent BGN with Fermi-Dirac statistics, and 9.65e9 (only inside Altermatt's
  Schenk + Fermi-Dirac bundle, not implemented: Schenk 1998 is paywalled).

n_ie = n_i0 exp(dEg / (2 U_T)); dEg in eV.
"""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from ..errors import ProvenanceError, RefusalError

NI_LOCK = 1.0e10
MISIAKOS_TEXP = 6880.0  # K; Misiakos & Tsamakis 1993 eq. 5 shape 9.15e19 T^2 exp(-6880/T) (registry read)


def ni_lock_T(T: float) -> float:
    """The 1.0e10 lock carried to temperature T with Misiakos' shape (constants.ni_T; 1.0e10 at 300 K)."""
    from ..constants import ni_T
    return ni_T(T)


def _ni_matches_lock(consts) -> bool:
    """True when the run's n_i is the lock (1.0e10, as DEVSIM keeps it at every T) or the lock's T law at consts.T."""
    return abs(consts.ni / NI_LOCK - 1.0) <= 1e-12 or abs(consts.ni / ni_lock_T(consts.T) - 1.0) <= 1e-12


def constants_at_T(consts):
    """A copy of the run constants with n_i = ni_lock_T(consts.T). codata2022 constants already carry it
    (constants.get_constants / with_T); this is for a devsim_parity set used for physics away from 300 K."""
    src = dict(consts.sources)
    src["ni"] = f"1.0e10 lock at 300 K carried to {consts.T:g} K with Misiakos eq. 5 shape (T^2 exp(-6880/T))"
    return replace(consts, ni=ni_lock_T(consts.T), sources=src)
BUNDLES = ("none", "klaassen", "slotboom")
KLAASSEN_BGN = dict(V1=6.92e-3, N0=1.3e17, C=0.5)        # eV, cm^-3, 1 (Taur-Ning eq. 9.18)
SLOTBOOM_BGN = dict(V1=9.0e-3, N0=1.0e17, C=0.5)         # dev.bgn.slotboom.V1/N0/C
SLOTBOOM_NI = dict(C=9.6e32, Vg0=1.206)                  # cm^-6 K^-3, V (slotboom1976 eqs. 4-7)


def _form(N, V1, N0, C):
    """V1 (F + sqrt(F^2 + C)), written cancellation-free for F << 0; N floored at 1 cm^-3."""
    N = np.maximum(np.asarray(N, float), 1.0)
    F = np.log(N / N0)
    s = np.sqrt(F * F + C)
    return V1 * np.where(F >= 0, F + s, C / (s - F))


def _majority(N_D, N_A):
    ND = np.asarray(N_D, float)
    NA = np.asarray(N_A, float)
    if np.any(~np.isfinite(ND + NA)) or np.any(ND < 0) or np.any(NA < 0):
        raise RefusalError("doping must be finite and non-negative")
    return np.maximum(ND, NA)


def klaassen_dEg(N):
    """Klaassen unified apparent narrowing (eV) at majority-dopant density N."""
    return _form(N, **KLAASSEN_BGN)


def slotboom_dEg(N):
    """Slotboom-de Graaff 1976 apparent narrowing (eV) at majority-dopant density N."""
    return _form(N, **SLOTBOOM_BGN)


def slotboom_ni0(consts) -> float:
    """Slotboom's own n_i0 at consts.T: sqrt(C T^3 exp(-V_g0/U_T)); 1.19e10 at 300 K."""
    T = consts.T
    return math.sqrt(SLOTBOOM_NI["C"] * T ** 3 * math.exp(-SLOTBOOM_NI["Vg0"] / consts.Vt))


def slotboom_constants(consts):
    """A copy of the run constants carrying Slotboom's n_i0 (the only n_i the 9 mV set is valid with)."""
    src = dict(consts.sources)
    src["ni"] = "Slotboom & de Graaff 1976 eqs. 4-7 n_i0(T) (C 9.6e32, V_g0 1.206 V; inputs secondary)"
    return replace(consts, ni=slotboom_ni0(consts), sources=src)


def check_bundle(consts, bgn=None, fermi_dirac=False) -> str:
    """Refuse a mixed bundle; return the bundle name ('none', 'klaassen', 'slotboom')."""
    name = "none" if bgn in (None, "none", False) else str(bgn).lower()
    if name == "schenk":
        raise RefusalError("Schenk BGN (Altermatt bundle with 9.65e9 and Fermi-Dirac) is not implemented: Schenk 1998 "
                           "is paywalled (DEFERRED); use 'klaassen' with n_i 1.0e10")
    if name not in BUNDLES:
        raise RefusalError(f"unknown band-gap narrowing set {bgn!r}; one of {BUNDLES}")
    if fermi_dirac and name != "none":
        raise ProvenanceError(f"{name} narrowing is an apparent narrowing fitted under Boltzmann statistics; it is "
                              f"refused with Fermi-Dirac (models-report sec. 2)")
    if name in ("none", "klaassen"):
        if not _ni_matches_lock(consts):
            raise ProvenanceError(f"bundle '{name}' is matched to n_i = 1.0e10 at 300 K (Misiakos T law elsewhere); "
                                  f"run constants carry {consts.ni:.4g} at {consts.T:g} K (9.65e9 runs 8-12 % low "
                                  f"outside Altermatt's full bundle)")
    else:
        ni0 = slotboom_ni0(consts)
        if abs(consts.ni / ni0 - 1.0) > 1e-9:
            raise ProvenanceError(f"Slotboom's 9 mV set is valid only with its own n_i0 = {ni0:.4g}; run constants "
                                  f"carry {consts.ni:.4g} (n_ie^2 about 30 % low). Use slotboom_constants(consts).")
    return name


def effective_ni(N_D, N_A, consts, bgn=None, fermi_dirac=False):
    """(dEg in eV, n_ie in cm^-3) per node for the bundle; refuses mixed bundles."""
    name = check_bundle(consts, bgn, fermi_dirac)
    N = _majority(N_D, N_A)
    if name == "none":
        dEg = np.zeros_like(N)
    elif name == "klaassen":
        dEg = klaassen_dEg(N)
    else:
        dEg = slotboom_dEg(N)
    return dEg, consts.ni * np.exp(dEg / (2.0 * consts.Vt))


def klaassen(N_D, N_A, consts):
    """Klaassen bundle: (dEg eV, n_ie cm^-3); refuses constants whose n_i is not the 1.0e10 lock."""
    return effective_ni(N_D, N_A, consts, "klaassen")


def slotboom(N_D, N_A, consts):
    """Slotboom bundle: (dEg eV, n_ie cm^-3); refuses constants whose n_i is not Slotboom's n_i0(T)."""
    return effective_ni(N_D, N_A, consts, "slotboom")
