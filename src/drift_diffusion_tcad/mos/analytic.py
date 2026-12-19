"""MOS capacitor: closed forms and the exact charge-integral curve (D5; tcad-plan vol1 ch04 sec. dd-mos,
research/1219/guides/D5.md sec. 2 and 4, cv-report.md sec. 2.3).

Conventions. psi_s is the band bending at the surface measured from the bulk (psi_s > 0 bends towards inversion for
p-type). The gate boundary condition of the numerical solver is psi_gate = V_G - phi_ms + psi_bulk (referee fix 1;
the plan's "psi = V_G - phi_ms" shifts the curve by -0.417 V). Charges per area in C/cm^2, capacitances in F/cm^2.

Gate equation (traps-report sec. 2, Sze-Ng eq. 62):
    V_G = phi_ms + psi_s - [Q_s(psi_s) + Q_it(psi_s) + q Q_f + q N_m x_m / t_ox] / C_ox
with Q_s the exact uniform-doping charge integral
    Q_s = -sgn(u) sqrt(2 eps_si q U_T G(u)),   G(u) = p0 (e^-u + u - 1) + n0 (e^u - u - 1),   u = psi_s / U_T.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..constants import Constants
from ..errors import RefusalError


@dataclass(frozen=True)
class MOSStack:
    """Ideal-or-not 1D MOS stack.

    t_ox: oxide thickness (cm, > 0). N_sub: substrate doping magnitude (cm^-3, > 0). sub_type: "p" or "n".
    phi_ms: metal-semiconductor work-function difference (V). Qf: fixed oxide charge, number per cm^2 (sign of the
    charge: positive = positive charge). Dit: interface-trap spectrum (``mos.oxide_charge.TrapSpectrum``) or None.
    t_body: silicon thickness to the body contact (cm); must exceed W_max by several L_D (default 1 um).
    N_m, x_m: mobile-ion sheet (cm^-2) and its distance from the gate (cm, 0 <= x_m <= t_ox).
    """

    t_ox: float = 10e-7
    N_sub: float = 1e17
    sub_type: str = "p"
    phi_ms: float = 0.0
    Qf: float = 0.0
    Dit: object | None = None
    t_body: float = 1e-4
    N_m: float = 0.0
    x_m: float | None = None

    def __post_init__(self):
        if not (self.t_ox > 0 and math.isfinite(self.t_ox)):
            raise RefusalError("t_ox must be positive (cm)")
        if not (self.N_sub > 0 and math.isfinite(self.N_sub)):
            raise RefusalError("N_sub must be positive (cm^-3)")
        if self.sub_type not in ("p", "n"):
            raise RefusalError("sub_type must be 'p' or 'n'")
        if not (self.t_body > 0):
            raise RefusalError("t_body must be positive (cm)")
        if self.N_m < 0:
            raise RefusalError("mobile-ion density N_m must be >= 0 (cm^-2)")
        if self.N_m and self.x_m is None:
            raise RefusalError("mobile ions need a centroid x_m (cm from the gate)")
        if self.x_m is not None and not (0.0 <= self.x_m <= self.t_ox):
            raise RefusalError("x_m must lie in [0, t_ox]")
        for name in ("phi_ms", "Qf"):
            if not math.isfinite(getattr(self, name)):
                raise RefusalError(f"{name} must be finite")

    @property
    def net(self) -> float:
        """Net doping C = N_D - N_A of the substrate (cm^-3)."""
        return self.N_sub if self.sub_type == "n" else -self.N_sub


def bulk_values(stack: MOSStack, consts: Constants):
    """(psi_bulk, n0, p0): bulk intrinsic potential (V) and equilibrium densities (cm^-3), stable form."""
    from ..constants import contact_densities, contact_potential

    C = stack.net
    psib = float(contact_potential(C, consts))
    n0, p0 = contact_densities(C, consts)
    return psib, float(n0) - consts.contact_eps_density, float(p0) - consts.contact_eps_density


def closed_forms(stack: MOSStack, consts: Constants) -> dict:
    """ch04 Table dd-mos (delta-depletion) for the ideal stack (phi_ms, Q_f added to V_FB and V_T).

    Returns phi_F (V), W_max (cm), C_ox, C_min, C_FB (F/cm^2), L_D (cm), V_FB, V_T (V) and the ratios.
    phi_F = U_T ln(N/n_i); W_max = sqrt(4 eps_si phi_F/(q N)); C_min = C_ox C_d/(C_ox + C_d) with C_d = eps_si/W_max;
    L_D = sqrt(eps_si U_T/(q N)); C_FB = C_ox (eps_si/L_D)/(C_ox + eps_si/L_D);
    V_T = V_FB + 2 phi_F + sqrt(2 eps_si q N 2 phi_F)/C_ox (p-type; signs mirrored for n-type).
    """
    q, Vt, es, eo = consts.q, consts.Vt, consts.eps_si_abs, consts.eps_ox_abs
    N = stack.N_sub
    phiF = Vt * math.log(N / consts.ni)
    Wmax = math.sqrt(4.0 * es * phiF / (q * N))
    Cox = eo / stack.t_ox
    Cd = es / Wmax
    Cmin = Cox * Cd / (Cox + Cd)
    LD = math.sqrt(es * Vt / (q * N))
    CFB = Cox * (es / LD) / (Cox + es / LD)
    VFB = stack.phi_ms - q * stack.Qf / Cox
    if stack.N_m:
        VFB -= q * stack.N_m * (stack.x_m / stack.t_ox) / Cox
    s = 1.0 if stack.sub_type == "p" else -1.0
    VT = VFB + s * (2.0 * phiF + math.sqrt(2.0 * es * q * N * 2.0 * phiF) / Cox)
    return {"phi_F": phiF, "W_max": Wmax, "C_ox": Cox, "C_min": Cmin, "C_min_over_Cox": Cmin / Cox, "L_D": LD, "C_FB": CFB,
                "C_FB_over_Cox": CFB / Cox, "V_FB": VFB, "V_T": VT}


def _G(u, n0, p0):
    """G(u) = p0 (e^-u + u - 1) + n0 (e^u - u - 1), series near 0 to keep relative accuracy."""
    u = np.asarray(u, dtype=float)
    small = np.abs(u) < 1e-3
    us = np.where(small, u, 0.0)
    # e^-u + u - 1 and e^u - u - 1 to O(u^6)
    ser_m = us**2 / 2 - us**3 / 6 + us**4 / 24 - us**5 / 120
    ser_p = us**2 / 2 + us**3 / 6 + us**4 / 24 + us**5 / 120
    ul = np.where(small, 1.0, u)
    big_m = np.expm1(-ul) + ul
    big_p = np.expm1(ul) - ul
    return np.where(small, p0 * ser_m + n0 * ser_p, p0 * big_m + n0 * big_p)


def surface_charge(psi_s, stack: MOSStack, consts: Constants):
    """Exact semiconductor charge per area Q_s(psi_s) (C/cm^2) for uniform doping, Boltzmann statistics."""
    _, n0, p0 = bulk_values(stack, consts)
    u = np.asarray(psi_s, dtype=float) / consts.Vt
    G = _G(u, n0, p0)
    return -np.sign(u) * np.sqrt(2.0 * consts.eps_si_abs * consts.q * consts.Vt * G)


def surface_capacitance(psi_s, stack: MOSStack, consts: Constants):
    """C_s = -dQ_s/dpsi_s (F/cm^2), with its flat-band limit eps_si/L_D (L_D from p0 + n0)."""
    _, n0, p0 = bulk_values(stack, consts)
    Vt, es, q = consts.Vt, consts.eps_si_abs, consts.q
    u = np.asarray(psi_s, dtype=float) / Vt
    small = np.abs(u) < 1e-6
    ul = np.where(small, 1.0, u)
    Gp = p0 * (-np.expm1(-ul)) + n0 * np.expm1(ul)
    Q = np.sqrt(2.0 * es * q * Vt * _G(ul, n0, p0))
    Cs = es * q * np.abs(Gp) / Q
    CFB = math.sqrt(es * q * (p0 + n0) / Vt)
    return np.where(small, CFB, Cs)


def gate_voltage(psi_s, stack: MOSStack, consts: Constants):
    """V_G(psi_s) from the gate equation with Q_f, mobile ions and (equilibrium) interface traps."""
    from .oxide_charge import trap_charge

    psi_s = np.asarray(psi_s, dtype=float)
    Cox = consts.eps_ox_abs / stack.t_ox
    psib, _, _ = bulk_values(stack, consts)
    Q = surface_charge(psi_s, stack, consts) + consts.q * stack.Qf
    if stack.N_m:
        Q = Q + consts.q * stack.N_m * stack.x_m / stack.t_ox
    if stack.Dit is not None:
        Q = Q + trap_charge(psi_s + psib, stack.Dit, consts)[0]
    return stack.phi_ms + psi_s - Q / Cox


def lf_capacitance(psi_s, stack: MOSStack, consts: Constants, traps_follow: bool = True):
    """Quasi-static C_LF = C_ox C_t/(C_ox + C_t), C_t = C_s + C_it (C_it only when traps follow), F/cm^2."""
    from .oxide_charge import trap_charge

    Cox = consts.eps_ox_abs / stack.t_ox
    Ct = surface_capacitance(psi_s, stack, consts)
    if stack.Dit is not None and traps_follow:
        psib, _, _ = bulk_values(stack, consts)
        Ct = Ct - trap_charge(np.asarray(psi_s, float) + psib, stack.Dit, consts)[1]
    return Cox * Ct / (Cox + Ct)


def lf_curve(stack: MOSStack, consts: Constants, psi_s=None):
    """Parametric exact LF curve: returns (V_G, C_LF, psi_s) arrays over psi_s (default -0.3 V .. 2 phi_F + 8 U_T)."""
    if psi_s is None:
        phiF = consts.Vt * math.log(stack.N_sub / consts.ni)
        s = 1.0 if stack.sub_type == "p" else -1.0
        psi_s = s * np.linspace(-0.3, 2.0 * phiF + 8.0 * consts.Vt, 4001)
    psi_s = np.asarray(psi_s, float)
    return gate_voltage(psi_s, stack, consts), lf_capacitance(psi_s, stack, consts), psi_s


def psi_s_of_vg(VG, stack: MOSStack, consts: Constants, tol=1e-14):
    """Invert the gate equation for psi_s (V) by bisection plus Newton (V_G(psi_s) is strictly increasing)."""
    VG = float(VG)
    s = 1.0 if stack.sub_type == "p" else -1.0
    lo, hi = -3.0, 3.0
    f = lambda ps: s * (float(gate_voltage(s * ps, stack, consts)) - VG)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if f(mid) > 0:
            hi = mid
        else:
            lo = mid
        if hi - lo < tol:
            break
    return s * 0.5 * (lo + hi)


def lf_minimum(stack: MOSStack, consts: Constants):
    """Minimum of the exact LF curve: (C_min/C_ox, V_G at the minimum, psi_s there). Golden-section on psi_s."""
    Cox = consts.eps_ox_abs / stack.t_ox
    phiF = consts.Vt * math.log(stack.N_sub / consts.ni)
    s = 1.0 if stack.sub_type == "p" else -1.0
    f = lambda ps: float(lf_capacitance(s * ps, stack, consts)) / Cox
    a, b = 0.5 * phiF, 2.0 * phiF
    g = (math.sqrt(5) - 1) / 2
    c, d = b - g * (b - a), a + g * (b - a)
    for _ in range(200):
        if f(c) < f(d):
            b = d
        else:
            a = c
        c, d = b - g * (b - a), a + g * (b - a)
        if b - a < 1e-12:
            break
    ps = s * 0.5 * (a + b)
    return f(abs(ps)), float(gate_voltage(ps, stack, consts)), ps


def delta_depletion_hf(psi_s, stack: MOSStack, consts: Constants):
    """ch04's analytic HF curve (delta depletion): below 2 phi_F the minority charge is left out of C_s (majority and
    depletion follow); from 2 phi_F on C stays at C_min. Kept as the analytic check (2.5 % high in strong inversion
    against Brews' rule, cv-report finding 5)."""
    _, n0, p0 = bulk_values(stack, consts)
    cf = closed_forms(stack, consts)
    Cox = cf["C_ox"]
    Vt, es, q = consts.Vt, consts.eps_si_abs, consts.q
    s = 1.0 if stack.sub_type == "p" else -1.0
    u = s * np.asarray(psi_s, float) / Vt
    maj = p0 if s > 0 else n0
    small = np.abs(u) < 1e-6
    ul = np.where(small, 1.0, u)
    G = maj * (np.expm1(-ul) + ul)
    Gp = maj * (-np.expm1(-ul))
    Cs = np.where(small, math.sqrt(es * q * maj / Vt), es * q * np.abs(Gp) / np.sqrt(2 * es * q * Vt * G))
    C = Cox * Cs / (Cox + Cs)
    return np.where(u >= 2.0 * cf["phi_F"] / Vt, cf["C_min"], C)
