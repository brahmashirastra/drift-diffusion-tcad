"""Constants modes (D0; tcad-plan vol1 ch04 sec. Constants modes, research/1219/guides/D0.md sec. 3).

Two frozen sets. Never mix values between them: every 1e-6 parity test breaks.
- ``codata2022``: exact SI-defining constants (CODATA 2022), eps_Si 11.7 (C-49 default), n_i locked 1.0e10.
- ``devsim_parity``: DEVSIM 2.13.0 simple_physics.py lines 34-44 (q 1.6e-19, k 1.3806503e-23, eps0 8.85e-14,
  eps_Si 11.1, eps_ox 3.9, n_i 1e10, mu_n 400, mu_p 200, tau 1e-5).
Registry ids cite tcad-plan constants/constants.csv; the repo keeps no other copy of a constant.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

from .errors import ModeMismatchError, RefusalError

MODES = ("codata2022", "devsim_parity")
T_MELT_SI_K = 1687.0  # Si melting point; inputs at or above it are refused (physical-limit rule)
NI_LOCK_300K = 1.0e10  # mat.ni.300K.lock (C-19)


def ni_T(T: float) -> float:
    """Intrinsic density (cm^-3) at T: the 1.0e10 lock at 300 K carried with Misiakos' temperature shape,
    n_i = 1e10 (T/300)^2 exp(6880/300 - 6880/T) (mat.ni.fit.misiakos.eq5.p = 2, .E = 6880 K, eq. 5 printed p.3296,
    VERIFIED; the fit's own prefactor 9.15e19 is replaced by the lock so n_i(300 K) is exactly 1.0e10). The fit was
    made on 78-340 K data (Sproul-Green as quoted by Misiakos); above that it is an extrapolation (about 4e15 at
    600 K). Sproul 1991's measured n_i(275-375 K) agrees within 4 % (tests/test_sproul_temperature.py)."""
    _check_T(T)
    return NI_LOCK_300K * (T / 300.0) ** 2 * math.exp(6880.0 / 300.0 - 6880.0 / T)


VARSHNI_SI = {"icf": (1.17, 4.73e-4, 636.0), "sze": (1.169, 4.9e-4, 655.0), "selberherr": (1.17, 7.02e-4, 1108.0)}


def Eg_T(T: float, varshni: str = "icf") -> float:
    """Si band gap (eV) at T from Varshni, Eg0 - alpha T^2 / (T + beta). Sets (registry mat.Eg.varshni.*, all
    VERIFIED): 'icf' 1.17 / 4.73e-4 / 636 (default; 1.1245 eV at 300 K, Green 1990's 1.1242 within 0.03 %), 'sze'
    1.169 / 4.9e-4 / 655, 'selberherr' 1.17 / 7.02e-4 / 1108. n_i(T) does NOT use this (it uses Misiakos' fit)."""
    _check_T(T)
    if varshni not in VARSHNI_SI:
        raise RefusalError(f"unknown Varshni set {varshni!r}; one of {tuple(VARSHNI_SI)}")
    Eg0, a, b = VARSHNI_SI[varshni]
    return Eg0 - a * T * T / (T + b)


@dataclass(frozen=True)
class Constants:
    """One constants set. Units: q C, k J/K, eps0 F/cm, n_i cm^-3, T K, mu cm^2/(V s), tau s."""

    mode: str
    q: float
    k: float
    eps0: float
    eps_si: float
    eps_ox: float
    ni: float
    T: float = 300.0
    mu_n: float | None = None  # only devsim_parity carries constant mobilities
    mu_p: float | None = None
    tau_n: float | None = None
    tau_p: float | None = None
    contact_eps_density: float = 0.0  # DEVSIM adds 1e-10 cm^-3 to contact densities (simple_physics.py l.31-32)
    sources: dict = field(default_factory=dict, compare=False)

    @property
    def Vt(self) -> float:
        """Thermal voltage k T / q in V."""
        return self.k * self.T / self.q

    @property
    def eps_si_abs(self) -> float:
        """Absolute Si permittivity in F/cm."""
        return self.eps_si * self.eps0

    @property
    def eps_ox_abs(self) -> float:
        """Absolute SiO2 permittivity in F/cm."""
        return self.eps_ox * self.eps0

    def with_T(self, T: float) -> "Constants":
        """Same set at another temperature (refuses T <= 0 or T >= Si melting point). codata2022 carries n_i with
        ni_T(T) (1.0e10 exactly at 300 K); devsim_parity keeps DEVSIM's 1e10 at every T, as DEVSIM does."""
        _check_T(T)
        if self.mode == "codata2022":
            src = dict(self.sources)
            src["ni"] = _ni_source(T)
            return replace(self, T=float(T), ni=ni_T(T), sources=src)
        return replace(self, T=float(T))

    def provenance(self) -> dict:
        """Dict carried into every result's provenance."""
        return {"constants_mode": self.mode, "T": self.T, "ni": self.ni, "ni_source": self.sources.get("ni", ""),
                "eps_si": self.eps_si}


def _check_T(T: float) -> None:
    if not (T > 0.0) or T >= T_MELT_SI_K or not math.isfinite(T):
        raise RefusalError(f"temperature {T} K outside (0, {T_MELT_SI_K}) K")


_CODATA_SOURCES = {
    "q": "fund.q.C (CODATA 2022, exact)",
    "k": "fund.k.J_K (CODATA 2022, exact)",
    "eps0": "fund.eps0.F_cm (CODATA 2022)",
    "eps_si": "mat.eps_r.si.textbook (11.7; C-49 open, default 11.7)",
    "eps_ox": "mat.eps_r.sio2.sze",
    "ni": "mat.ni.300K.lock = 1.0e10 cm^-3 (C-19 lock; backed by mat.ni.300K.sproul1991)",
}
_PARITY_SOURCES = {k: "DEVSIM 2.13.0 simple_physics.py lines 34-44 (source-read)" for k in
                   ("q", "k", "eps0", "eps_si", "eps_ox", "ni", "mu_n", "mu_p", "tau")}


def _ni_source(T: float) -> str:
    if T == 300.0:
        return _CODATA_SOURCES["ni"]
    return (f"{_CODATA_SOURCES['ni']}; carried to {T:g} K with Misiakos eq. 5 shape (T/300)^2 exp(6880/300 - 6880/T) "
            f"(mat.ni.fit.misiakos.eq5.*)")


def get_constants(mode: str = "codata2022", T: float = 300.0) -> Constants:
    """Return the frozen constants set for ``mode`` at temperature ``T`` (K). codata2022: n_i = ni_T(T) (1.0e10 at
    300 K); devsim_parity: n_i = 1e10 at every T (DEVSIM's simple_physics)."""
    _check_T(T)
    if mode == "codata2022":
        src = dict(_CODATA_SOURCES)
        src["ni"] = _ni_source(float(T))
        return Constants(mode=mode, q=1.602176634e-19, k=1.380649e-23, eps0=8.8541878188e-14, eps_si=11.7,
                         eps_ox=3.9, ni=ni_T(T), T=float(T), sources=src)
    if mode == "devsim_parity":
        return Constants(mode=mode, q=1.6e-19, k=1.3806503e-23, eps0=8.85e-14, eps_si=11.1, eps_ox=3.9, ni=1.0e10,
                         T=float(T), mu_n=400.0, mu_p=200.0, tau_n=1e-5, tau_p=1e-5, contact_eps_density=1e-10,
                         sources=dict(_PARITY_SOURCES))
    raise RefusalError(f"unknown constants mode {mode!r}; choose one of {MODES}")


def check_mode(fixture_mode: str, consts: Constants) -> None:
    """Refuse (T8) a fixture or input whose constants mode differs from the run's."""
    if fixture_mode != consts.mode:
        raise ModeMismatchError(f"fixture mode {fixture_mode!r} != run mode {consts.mode!r}")


def contact_potential(C, consts: Constants):
    """Charge-neutral contact potential psi_c = U_T asinh(C / (2 n_i)) in V (psi from the intrinsic level)."""
    import numpy as np
    return consts.Vt * np.arcsinh(np.asarray(C, dtype=float) / (2.0 * consts.ni))


def contact_densities(C, consts: Constants):
    """Charge-neutral contact densities (n, p) in cm^-3, stable form (majority first, D0 guide sec. 2).

    s = sqrt(C^2 + 4 n_i^2); C > 0: n = (C + s)/2, p = 2 n_i^2/(C + s); C < 0: p = (s - C)/2, n = 2 n_i^2/(s - C).
    In devsim_parity mode DEVSIM's 1e-10 cm^-3 offset is added to both.
    """
    import numpy as np
    C = np.asarray(C, dtype=float)
    ni = consts.ni
    s = np.hypot(C, 2.0 * ni)
    pos = C >= 0
    maj_n = np.where(pos, 0.5 * (C + s), 0.0)
    maj_p = np.where(~pos, 0.5 * (s - C), 0.0)
    n = np.where(pos, maj_n, 2.0 * ni * ni / np.where(pos, 1.0, s - C))
    p = np.where(~pos, maj_p, 2.0 * ni * ni / np.where(pos, C + s, 1.0))
    return n + consts.contact_eps_density, p + consts.contact_eps_density
