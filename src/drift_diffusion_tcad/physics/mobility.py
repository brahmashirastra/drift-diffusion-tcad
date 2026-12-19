"""Mobility models (D3 low field, D7 high field; tcad-plan vol1 ch04 sec. Mobility models, tab:dd-mob).

Every low-field model takes the TOTAL ionised doping N_D + N_A (Selberherr's CI, eq. 4.1-20, referee fix 6); net
doping is for charge only. Units: cm^-3, cm^2/(V s), V/cm, cm/s, K.

Models and parameter status (registry ids are tcad-plan constants/constants.csv rows; no other copy is kept):
- ``constant``: 400 / 200 (DEVSIM simple_physics.py lines 41-44, source-read) unless overridden.
- ``caughey_thomas`` 1967: dev.ct.* (Table I, printed p.2192, VERIFIED). 300 K fit.
- ``masetti`` 1983: dev.masetti.* (Table I, printed p.766, VERIFIED); boron alpha 0.719 and p_c 9.23e16 read in
  Thurber 1980b Table III (models run, page read; registry row still says unverified, C-07 proposed closed).
  300 K fit: refused at other temperatures (models-report finding 3; use Klaassen to sweep T).
- ``arora`` 1982, two reprints that disagree by up to 7 %: Selberherr 1984 eq. 4.1-24/25 (page read, default) and
  COMSOL (text-only). Arora 1982 itself is paywalled (DEFERRED).
- ``klaassen`` 1992 (v1.1): formula as DEVSIM 2.13.0 Klaassen.py lines 88-217 (source-read, run); donor parameter set
  chosen per species (P set or As set; DEVSIM hard-codes As for every donor, 17-23 % low on P at 1e20).
- ``canali`` 1975 field dependence (D7, v1.1): mu = mu_L / [1 + (mu_L F / v_s)^beta]^(1/beta),
  F = sqrt(E_par^2 + E0^2), E0 = 1 V/cm. Sets: ``eq2`` (temperature laws eq. 2a/2b, v_s = mu(T) E_c(T), printed
  p.1045, page read; default C-40d) and ``tableI`` (Table I printed p.1046, VERIFIED, 300/370/430 K only).
- ``lombardi`` surface term: form only, no shipped constants (the free reprints disagree 10x for holes;
  Lombardi 1988 paywalled, DEFERRED).
"""
from __future__ import annotations

import warnings

import numpy as np

from ..errors import RefusalError

N_FLOOR = 1.0  # cm^-3: Masetti p_c/N and (C_s/N)^beta need N > 0 (D7 guide P4)


class FieldMobilityWarning(UserWarning):
    """Plain-field Canali mobility in a junction lowers diode current 7-13 % (D7 guide P1)."""


# --------------------------------------------------------------------------------------------------------------
# species and carriers
_SPECIES = {"arsenic": "arsenic", "as": "arsenic", "phosphorus": "phosphorus", "p": "phosphorus",
            "boron": "boron", "b": "boron"}


def _species(name: str) -> str:
    key = str(name).strip().lower()
    if key not in _SPECIES:
        raise RefusalError(f"unknown dopant species {name!r}; Masetti/Klaassen rows exist for arsenic, phosphorus, "
                           f"boron only")
    return _SPECIES[key]


def _carrier(c: str) -> str:
    key = str(c).strip().lower()
    if key in ("n", "e", "electron", "electrons"):
        return "n"
    if key in ("p", "h", "hole", "holes"):
        return "p"
    raise RefusalError(f"unknown carrier {c!r}; use 'n' or 'p'")


def _doping(N_total) -> np.ndarray:
    N = np.asarray(N_total, dtype=float)
    if np.any(~np.isfinite(N)) or np.any(N < 0):
        raise RefusalError("total doping must be finite and non-negative (N_D + N_A, cm^-3)")
    return N


def _check_T(T: float) -> float:
    T = float(T)
    if not (0.0 < T < 1687.0):
        raise RefusalError(f"temperature {T} K outside (0, 1687) K")
    return T


def _require_300K(T: float, model: str) -> None:
    if abs(_check_T(T) - 300.0) > 1e-9:
        raise RefusalError(f"{model} is a 300 K fit; T = {T} K refused (use mobility='klaassen' for temperature "
                           f"sweeps; models-report finding 3)")


# --------------------------------------------------------------------------------------------------------------
# constant
DEVSIM_MU = {"n": 400.0, "p": 200.0}  # DEVSIM 2.13.0 simple_physics.py lines 41-44 (source-read)


def constant(N_total, consts=None, carrier="n", value=None):
    """Constant mobility broadcast to the shape of N_total. value overrides; else consts.mu_n/mu_p (parity mode)
    else DEVSIM's 400 / 200."""
    c = _carrier(carrier)
    N = _doping(N_total)
    if value is None:
        if consts is not None:
            value = consts.mu_n if c == "n" else consts.mu_p
        if value is None:
            value = DEVSIM_MU[c]
    if not (value > 0):
        raise RefusalError("mobility must be positive")
    return np.full(N.shape, float(value)) if N.shape else float(value)


# --------------------------------------------------------------------------------------------------------------
# Caughey-Thomas 1967, Table I (dev.ct.*): (mu_max, mu_min, alpha, N_ref)
CAUGHEY_THOMAS = {"n": (1330.0, 65.0, 0.72, 8.5e16), "p": (495.0, 47.7, 0.76, 6.3e16)}


def caughey_thomas(N_total, carrier="n", T=300.0):
    """mu = mu_min + (mu_max - mu_min) / (1 + (N/N_ref)^alpha), total doping, 300 K only."""
    _require_300K(T, "caughey_thomas")
    mx, mn, a, Nr = CAUGHEY_THOMAS[_carrier(carrier)]
    N = _doping(N_total)
    return mn + (mx - mn) / (1.0 + (N / Nr) ** a)


# --------------------------------------------------------------------------------------------------------------
# Masetti 1983, Table I (dev.masetti.*)
MASETTI = {
    "arsenic": dict(mu0=52.2, mu_max=1417.0, mu1=43.4, C_r=9.68e16, C_s=3.43e20, alpha=0.680, beta=2.00, p_c=0.0),
    "phosphorus": dict(mu0=68.5, mu_max=1414.0, mu1=56.1, C_r=9.20e16, C_s=3.41e20, alpha=0.711, beta=1.98,
                       p_c=0.0),
    "boron": dict(mu0=44.9, mu_max=470.5, mu1=29.0, C_r=2.23e17, C_s=6.10e20, alpha=0.719, beta=2.00, p_c=9.23e16),
}


def masetti_row(N, row: dict, hole_form: bool):
    """Masetti eq. (1) (electrons) or eq. (4) (holes) for an explicit parameter row; N floored at 1 cm^-3."""
    N = np.maximum(_doping(N), N_FLOOR)
    r = row
    tail = r["mu1"] / (1.0 + (r["C_s"] / N) ** r["beta"])
    if hole_form:
        with np.errstate(under="ignore"):  # exp(-p_c/N) -> 0 for N << p_c is the right value
            head = r["mu0"] * np.exp(-r["p_c"] / N)
        return head + r["mu_max"] / (1.0 + (N / r["C_r"]) ** r["alpha"]) - tail
    return r["mu0"] + (r["mu_max"] - r["mu0"]) / (1.0 + (N / r["C_r"]) ** r["alpha"]) - tail


def masetti(N_total, carrier="n", dopant=None, T=300.0):
    """Masetti low-field mobility from total doping. Electrons need the donor species (arsenic or phosphorus);
    holes use the boron row (the only acceptor in Table I). Refused away from 300 K."""
    _require_300K(T, "masetti")
    c = _carrier(carrier)
    if c == "n":
        if dopant is None:
            raise RefusalError("Masetti electrons need the donor species (arsenic or phosphorus); C-07")
        sp = _species(dopant)
        if sp == "boron":
            raise RefusalError("Masetti electron mobility takes the donor species (arsenic or phosphorus), not boron")
        return masetti_row(N_total, MASETTI[sp], hole_form=False)
    sp = _species(dopant if dopant is not None else "boron")
    if sp != "boron":
        raise RefusalError(f"Masetti hole mobility has a boron row only; got {dopant!r}")
    return masetti_row(N_total, MASETTI["boron"], hole_form=True)


# --------------------------------------------------------------------------------------------------------------
# Arora 1982 (two reprints)
def arora(N_total, carrier="n", T=300.0, variant="selberherr"):
    """Arora mobility. variant 'selberherr' (Selberherr 1984 eq. 4.1-24/25, page read; no exponent on N/N_ref) or
    'comsol' (COMSOL reprint, text-only: alpha = 0.88 t^-0.146, N_ref ~ t^2.4). They differ up to 7 %."""
    c = _carrier(carrier)
    t = _check_T(T) / 300.0
    N = _doping(N_total)
    if variant == "selberherr":
        if c == "n":
            return 88.0 * t ** -0.57 + 1252.0 * t ** -2.33 / (1.0 + N / (1.432e17 * t ** 2.546))
        return 54.3 * t ** -0.57 + 407.0 * t ** -2.23 / (1.0 + N / (2.67e17 * t ** 2.546))
    if variant == "comsol":
        a = 0.88 * t ** -0.146
        if c == "n":
            return 88.0 * t ** -0.57 + 1252.0 * t ** -2.33 / (1.0 + (N / (1.26e17 * t ** 2.4)) ** a)
        return 54.3 * t ** -0.57 + 407.0 * t ** -2.33 / (1.0 + (N / (2.35e17 * t ** 2.4)) ** a)
    raise RefusalError(f"unknown Arora variant {variant!r}; 'selberherr' or 'comsol'")


# --------------------------------------------------------------------------------------------------------------
# Klaassen 1992 unified mobility (v1.1)
# Lattice/impurity sets: electrons from the donor species (Masetti rows), holes from boron. theta, m from Klaassen
# as coded in DEVSIM 2.13.0 Klaassen.py lines 18-78 (source-read). DEVSIM's own file: As set for all donors,
# N_ref1,h 2.2e17 and s1 0.892333 (``klaassen_set='devsim'`` reproduces it for parity).
_KL_E = {"phosphorus": dict(mumin=68.5, mumax=1414.0, Nref1=9.20e16, a1=0.711),
         "arsenic": dict(mumin=52.2, mumax=1417.0, Nref1=9.68e16, a1=0.680)}
_KL_E_COMMON = dict(th=2.285, m=1.0)
_KL_H = dict(mumin=44.9, mumax=470.5, Nref1=2.23e17, a1=0.719, th=2.247, m=1.258)
_KL_C = dict(fBH=3.828, fCW=2.459, cD=0.21, cA=0.50, NrefD=4.0e20, NrefA=7.2e20,
             s=(0.89233, 0.41372, 0.19778, 0.28227, 0.005978, 1.80618, 0.72169),
             r=(0.7643, 2.2999, 6.5502, 2.3670, -0.01552, 0.6478))


def klaassen_parameters(donor="phosphorus", klaassen_set="species"):
    """Return (electron row, hole row, s tuple) for Klaassen. klaassen_set: 'species' (donor row from ``donor``)
    or 'devsim' (DEVSIM 2.13.0 Klaassen.py verbatim: As row, N_ref1,h 2.2e17, s1 0.892333)."""
    if klaassen_set == "species":
        e = dict(_KL_E[_species_donor(donor)], **_KL_E_COMMON)
        return e, dict(_KL_H), _KL_C["s"]
    if klaassen_set == "devsim":
        e = dict(_KL_E["arsenic"], **_KL_E_COMMON)
        h = dict(_KL_H, Nref1=2.2e17)
        return e, h, (0.892333,) + _KL_C["s"][1:]
    raise RefusalError(f"unknown klaassen_set {klaassen_set!r}; 'species' or 'devsim'")


def _species_donor(d):
    sp = _species(d)
    if sp == "boron":
        raise RefusalError("Klaassen electron parameters take the donor species (arsenic or phosphorus)")
    return sp


def klaassen(carrier, N_D, N_A, n, p, T=300.0, donor="phosphorus", klaassen_set="species", mu_L=None):
    """Klaassen 1992 majority + minority mobility (cm^2/Vs) from donors, acceptors and carrier densities.
    Lattice mobility mu_L = mu_max t^-theta unless ``mu_L`` (300 K value) is given. Needs n + p > 0."""
    c = _carrier(carrier)
    t = _check_T(T) / 300.0
    ND = np.maximum(_doping(N_D), 1.0)
    NA = np.maximum(_doping(N_A), 1.0)
    n = np.asarray(n, float)
    p = np.asarray(p, float)
    if np.any(~(n + p > 0)):
        raise RefusalError("Klaassen needs n + p > 0 (P_BH divides by it)")
    e, h, s = klaassen_parameters(donor, klaassen_set)
    k, o = (e, h) if c == "n" else (h, e)
    s1, s2, s3, s4, s5, s6, s7 = s
    r1, r2, r3, r4, r5, r6 = _KL_C["r"]
    muL = (mu_L if mu_L is not None else k["mumax"]) * t ** -k["th"]
    muN = k["mumax"] ** 2 / (k["mumax"] - k["mumin"]) * t ** (3 * k["a1"] - 1.5)
    muc = k["mumin"] * k["mumax"] / (k["mumax"] - k["mumin"]) * t ** -0.5
    ZD = 1 + 1 / (_KL_C["cD"] + (_KL_C["NrefD"] / ND) ** 2)
    ZA = 1 + 1 / (_KL_C["cA"] + (_KL_C["NrefA"] / NA) ** 2)
    NDs, NAs = ZD * ND, ZA * NA
    if c == "n":
        Nsc, Zmaj, maj, mino, other = NDs + NAs + p, ZD, NDs, NAs, p
    else:
        Nsc, Zmaj, maj, mino, other = NAs + NDs + n, ZA, NAs, NDs, n
    PBH = 1.36e20 / (n + p) * k["m"] * t ** 2
    PCW = 3.97e13 * (1 / (Zmaj ** 3 * Nsc) * t ** 3) ** (2.0 / 3.0)
    P = 1 / (_KL_C["fCW"] / PCW + _KL_C["fBH"] / PBH)
    G = 1 - s1 / (s2 + (1 / k["m"] * t) ** s4 * P) ** s3 + s5 / ((k["m"] / t) ** s7 * P) ** s6
    F = (r1 * P ** r6 + r2 + r3 * k["m"] / o["m"]) / (P ** r6 + r4 + r5 * k["m"] / o["m"])
    Nsc_eff = maj + G * mino + other / F
    muDAc = muN * Nsc / Nsc_eff * (k["Nref1"] / Nsc) ** k["a1"] + muc * (n + p) / Nsc_eff
    return muDAc * muL / (muDAc + muL)


# --------------------------------------------------------------------------------------------------------------
# Canali 1975 field dependence (D7)
_CANALI_TABLE_I = {  # (beta, v_s cm/s) by carrier and T; dev.canali.tableI.* (VERIFIED, printed p.1046)
    "n": {300.0: (1.30, 1.05e7), 370.0: (1.44, 8.55e6), 430.0: (1.66, 7.45e6)},
    "p": {300.0: (1.21, 8.10e6), 370.0: (1.25, 7.87e6), 430.0: (1.28, 6.86e6)},
}
CANALI_E0 = 1.0  # V/cm field regulariser (D7 guide P3): moves no current, keeps dmu/dF finite at F = 0


def canali_parameters(carrier="n", T=300.0, canali_set="eq2"):
    """(beta, v_s) for Canali. 'eq2': eq. (2a/2b) temperature laws, page read (p.1045):
    electrons mu 1.42e9 T^-2.42, E_c 1.01 T^1.55, beta 2.57e-2 T^0.66; holes mu 1.31e8 T^-2.2, E_c 1.24 T^1.68,
    beta 0.46 T^0.17; v_s = mu E_c (the paper prints no v_s law). 'tableI': printed rows at 300, 370, 430 K only."""
    c = _carrier(carrier)
    T = _check_T(T)
    if canali_set == "eq2":
        if c == "n":
            return 2.57e-2 * T ** 0.66, 1.42e9 * T ** -2.42 * 1.01 * T ** 1.55
        return 0.46 * T ** 0.17, 1.31e8 * T ** -2.2 * 1.24 * T ** 1.68
    if canali_set in ("tableI", "table1", "tableI_300"):
        rows = _CANALI_TABLE_I[c]
        for Tk, val in rows.items():
            if abs(T - Tk) < 1e-9:
                return val
        raise RefusalError(f"Canali Table I has rows at 300, 370, 430 K only; T = {T} K refused (use canali_set='eq2')")
    raise RefusalError(f"unknown Canali set {canali_set!r}; 'eq2' or 'tableI'")


def canali_with_derivative(mu_low, E_par, carrier="n", T=300.0, canali_set="eq2", E0=CANALI_E0):
    """Canali field mobility and its derivative with respect to the driving force E_par (V/cm, signed).

    mu = mu_L / (1 + x^beta)^(1/beta), x = mu_L F / v_s, F = sqrt(E_par^2 + E0^2);
    dmu/dE_par = dmu/dF * E_par / F, dmu/dF = -mu_L (mu_L/v_s)^beta F^(beta-1) (1 + x^beta)^(-1/beta - 1).
    Returns (mu, dmu_dE)."""
    if not (E0 > 0):
        raise RefusalError("Canali regulariser E0 must be positive (D7 guide P3)")
    beta, vs = canali_parameters(carrier, T, canali_set)
    muL = np.asarray(mu_low, float)
    E = np.asarray(E_par, float)
    if np.any(~np.isfinite(E)):
        raise RefusalError("field must be finite")
    F = np.sqrt(E * E + E0 * E0)
    x = muL * F / vs
    xb = x ** beta
    base = 1.0 + xb
    mu = muL / base ** (1.0 / beta)
    dmu_dF = -muL * xb / F * base ** (-1.0 / beta - 1.0)  # = -mu_L (mu_L/vs)^b F^(b-1) (1+x^b)^(-1/b-1)
    return mu, dmu_dF * E / F


def canali(mu_low, E_par, carrier="n", T=300.0, canali_set="eq2", E0=CANALI_E0):
    """Canali field-dependent mobility (cm^2/Vs) from the low-field value and the parallel driving force (V/cm)."""
    return canali_with_derivative(mu_low, E_par, carrier, T, canali_set, E0)[0]


def drift_velocity(mu_low, E, carrier="n", T=300.0, canali_set="eq2", E0=CANALI_E0):
    """|v| = mu(E) |E| in cm/s (test helper)."""
    return canali(mu_low, E, carrier, T, canali_set, E0) * np.abs(np.asarray(E, float))


# --------------------------------------------------------------------------------------------------------------
# Lombardi surface term (form only)
def lombardi_surface(mu_bulk, E_perp, N_total, T, B, C, tau, delta, lam=1.0 / 3.0):
    """Matthiessen combination of bulk mobility with Lombardi's acoustic-phonon and surface-roughness terms:
    mu_ac = B/E_perp + C N^tau / (E_perp^lam T), mu_sr = delta / E_perp^2, 1/mu = 1/mu_bulk + 1/mu_ac + 1/mu_sr.
    No constants are shipped: the free reprints disagree 10x for holes (models-report finding 11); pass them."""
    Ep = np.maximum(np.abs(np.asarray(E_perp, float)), 1e2)  # V/cm floor as DEVSIM Klaassen.py (surface part)
    N = np.maximum(_doping(N_total), N_FLOOR)
    T = _check_T(T)
    mu_ac = B / Ep + C * N ** tau / (Ep ** lam * T)
    mu_sr = delta / Ep ** 2
    return 1.0 / (1.0 / np.asarray(mu_bulk, float) + 1.0 / mu_ac + 1.0 / mu_sr)


# --------------------------------------------------------------------------------------------------------------
# dispatch from a ModelSet
LOW_FIELD_MODELS = ("constant", "caughey_thomas", "masetti", "arora", "klaassen")


def low_field(model: str, N_total, carrier, consts=None, dopant=None, T=300.0, *, value=None, N_D=None, N_A=None,
              n=None, p=None, arora_variant="selberherr", klaassen_set="species"):
    """Low-field mobility by model name (all from total doping; Klaassen needs N_D, N_A, n, p separately)."""
    if model == "constant":
        return constant(N_total, consts, carrier, value)
    if model == "caughey_thomas":
        return caughey_thomas(N_total, carrier, T)
    if model == "masetti":
        return masetti(N_total, carrier, dopant, T)
    if model == "arora":
        return arora(N_total, carrier, T, arora_variant)
    if model == "klaassen":
        if N_D is None or N_A is None or n is None or p is None:
            raise RefusalError("Klaassen needs N_D, N_A, n and p")
        donor = dopant if _carrier(carrier) == "n" and dopant is not None else "phosphorus"
        return klaassen(carrier, N_D, N_A, n, p, T, donor=donor, klaassen_set=klaassen_set)
    raise RefusalError(f"unknown mobility model {model!r}; one of {LOW_FIELD_MODELS}")


def _edge_avg(a):
    a = np.asarray(a, float)
    return 0.5 * (a[:-1] + a[1:])


_warned_field = {"done": False}


def mobility(models, device, consts, carrier, E_par=None, at="edge", state=None, with_derivative=False):
    """Mobility for a Device1D from a ModelSet.

    at='edge' (default): low-field mobility from the edge-averaged total doping N_e = (N_i + N_{i+1})/2 (D7 guide
    sec. 2); Klaassen is evaluated at the nodes from ``state`` and arithmetic-averaged to the edge. at='node': per
    node. If ``models.field_mobility`` is 'canali' and ``E_par`` (per edge, V/cm, signed) is given, Canali is
    applied on the edges. with_derivative=True returns (mu, dmu/dE_par) (zeros without field dependence)."""
    c = _carrier(carrier)
    T = consts.T
    dopant = device.dopant_n if c == "n" else device.dopant_p
    total = device.total
    if models.mobility == "klaassen":
        if state is None:
            raise RefusalError("Klaassen mobility needs the carrier densities (state=...)")
        mu_nodes = low_field("klaassen", total, c, consts, device.dopant_n if c == "n" else None, T,
                             N_D=device.Nd, N_A=device.Na, n=state.n, p=state.p, klaassen_set=models.klaassen_set)
        mu = _edge_avg(mu_nodes) if at == "edge" else mu_nodes
    else:
        N = _edge_avg(total) if at == "edge" else total
        value = models.mu_n if c == "n" else models.mu_p
        mu = low_field(models.mobility, N, c, consts, dopant, T, value=value, arora_variant=models.arora_variant)
    mu = np.asarray(mu, float)
    dmu = np.zeros_like(mu)
    if models.field_mobility is not None and E_par is not None:
        if at != "edge":
            raise RefusalError("field-dependent mobility is an edge quantity (at='edge')")
        if models.driving_force == "efield" and not _warned_field["done"]:
            warnings.warn("Canali with the plain electric field lowers mobility in built-in junction fields where "
                          "carriers are not hot (diode current 7-13 % low; D7 guide P1)", FieldMobilityWarning,
                          stacklevel=2)
            _warned_field["done"] = True
        mu, dmu = canali_with_derivative(mu, E_par, c, T, models.canali_set, models.field_E0)
    return (mu, dmu) if with_derivative else mu


def canali_full(mu_low, E_par, carrier="n", T=300.0, canali_set="eq2", E0=CANALI_E0):
    """(mu, dmu/dE_par, dmu/dmu_low) for Canali; d ln mu / d ln mu_L = 1 / (1 + x^beta)."""
    mu, dE = canali_with_derivative(mu_low, E_par, carrier, T, canali_set, E0)
    beta, vs = canali_parameters(carrier, T, canali_set)
    F = np.sqrt(np.asarray(E_par, float) ** 2 + E0 * E0)
    xb = (np.asarray(mu_low, float) * F / vs) ** beta
    return mu, dE, mu / np.asarray(mu_low, float) / (1.0 + xb)


class AssemblyMobility:
    """Mobility for the 1D drift-diffusion assembly (dd/assemble1d.DDSystem1D) from a ModelSet.

    edge(Nd_e, Na_e) -> (mu_n, mu_p): low-field edge values from edge-averaged total doping (constant, CT, Masetti,
    Arora). Klaassen (carrier_dependent): node(n, p) -> (mu_n, dmu_n/dn, dmu_n/dp, mu_p, dmu_p/dn, dmu_p/dp) at the
    nodes (derivatives by a central difference of relative step 1e-6, elementwise; Klaassen is node-local), edge
    value = geometric mean as DEVSIM. Canali (field_on): field_edge(mu_n, mu_p, E) -> (mu_n, dmu_n/dE, dmu_n/dmu_L,
    mu_p, dmu_p/dE, dmu_p/dmu_L)."""

    def __init__(self, models, consts, device):
        self.models, self.consts, self.device = models, consts, device
        self.carrier_dependent = models.mobility == "klaassen"
        canali_on = models.field_mobility == "canali"
        self.field_on = canali_on and models.driving_force == "efield"
        self.qf_lagged = canali_on and models.driving_force == "qf"
        if self.qf_lagged and self.carrier_dependent:
            raise RefusalError("the lagged quasi-Fermi driving force is coupled with a doping-only low-field model "
                               "(not Klaassen) in this version")
        if self.field_on:
            warnings.warn("Canali with the plain electric field lowers mobility in built-in junction fields where "
                          "carriers are not hot (diode current 7-13 % low; D7 guide P1)", FieldMobilityWarning,
                          stacklevel=3)

    def edge(self, Nd_e, Na_e):
        m, c, d = self.models, self.consts, self.device
        Nt = np.asarray(Nd_e, float) + np.asarray(Na_e, float)
        if self.carrier_dependent:   # placeholder until node() is called with the state
            return np.full(Nt.shape, 1.0), np.full(Nt.shape, 1.0)
        out = []
        for car, dop, val in (("n", d.dopant_n, m.mu_n), ("p", d.dopant_p, m.mu_p)):
            out.append(low_field(m.mobility, Nt, car, c, dop, c.T, value=val, arora_variant=m.arora_variant))
        return tuple(out)

    def _kl(self, car, n, p):
        d, m = self.device, self.models
        return klaassen(car, d.Nd, d.Na, n, p, self.consts.T, donor=d.dopant_n, klaassen_set=m.klaassen_set)

    def node(self, n, p):
        n = np.asarray(n, float)
        p = np.asarray(p, float)
        res = []
        for car in ("n", "p"):
            mu = self._kl(car, n, p)
            hn = 1e-6 * n
            hp = 1e-6 * p
            dmu_dn = (self._kl(car, n + hn, p) - self._kl(car, n - hn, p)) / (2 * hn)
            dmu_dp = (self._kl(car, n, p + hp) - self._kl(car, n, p - hp)) / (2 * hp)
            res += [mu, dmu_dn, dmu_dp]
        return tuple(res)

    def qf_edge(self, mu_n, mu_p, Gn, Gp):
        """Canali with the quasi-Fermi gradients (V/cm) of each carrier as driving force (lagged, D7 guide P2)."""
        m, T = self.models, self.consts.T
        return (canali(mu_n, Gn, "n", T, m.canali_set, m.field_E0), canali(mu_p, Gp, "p", T, m.canali_set, m.field_E0))

    def field_edge(self, mu_n, mu_p, E):
        m, T = self.models, self.consts.T
        a = canali_full(mu_n, E, "n", T, m.canali_set, m.field_E0)
        b = canali_full(mu_p, E, "p", T, m.canali_set, m.field_E0)
        return a + b
