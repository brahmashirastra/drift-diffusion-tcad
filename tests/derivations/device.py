"""Independent derivations for the device package (owner: reviewer). SPEC.md sec. 0: SymPy / mpmath only, no import
of drift_diffusion_tcad. `tests/test_derivations_vs_code.py` checks the package against these at relative 1e-12.

Each function returns plain floats (or mpmath values converted to float) computed from closed forms or from a
high-precision evaluation, never from the package. Physics references are in the docstrings.
"""
from __future__ import annotations

import functools

import mpmath as mp
import sympy as sp

mp.mp.dps = 50

# Constants sets, transcribed from SPEC test_codata_constants / test_parity_constants (T1 rows) and D0 guide sec. 3.
CODATA = dict(q=mp.mpf("1.602176634e-19"), k=mp.mpf("1.380649e-23"), eps0=mp.mpf("8.8541878188e-14"),
              eps_si=mp.mpf("11.7"), eps_ox=mp.mpf("3.9"), ni=mp.mpf("1e10"))
PARITY = dict(q=mp.mpf("1.6e-19"), k=mp.mpf("1.3806503e-23"), eps0=mp.mpf("8.85e-14"),
              eps_si=mp.mpf("11.1"), eps_ox=mp.mpf("3.9"), ni=mp.mpf("1e10"))


def cset(mode):
    return {"codata2022": CODATA, "devsim_parity": PARITY}[mode]


def thermal_voltage(mode="codata2022", T=300):
    c = cset(mode)
    return float(c["k"] * mp.mpf(T) / c["q"])


# ---------------------------------------------------------------- Bernoulli (D1)
_x = sp.symbols("x")
_B = _x / (sp.exp(_x) - 1)


@functools.lru_cache(maxsize=None)
def bernoulli_series(order=12):
    """Maclaurin coefficients of B(x) = x/(e^x - 1) (generating function of the Bernoulli numbers B_n/n!)."""
    s = sp.series(_B, _x, 0, order).removeO()
    return [sp.Rational(s.coeff(_x, k)) for k in range(order)]


def bernoulli_mp(x):
    """B(x) in 50-digit arithmetic (exact closed form; series near 0 to avoid cancellation)."""
    x = mp.mpf(x)
    if x == 0:
        return mp.mpf(1)
    return x / mp.expm1(x)


def bernoulli_deriv_mp(x):
    """B'(x) = (e^x - 1 - x e^x) / (e^x - 1)^2; -1/2 at 0."""
    x = mp.mpf(x)
    if x == 0:
        return mp.mpf(-0.5)
    return mp.diff(lambda t: t / mp.expm1(t), x)


def bernoulli_identity_symbolic():
    """Return the simplified B(x) - B(-x) + x; it is identically 0."""
    return sp.simplify(_B - _B.subs(_x, -_x) + _x)


# ---------------------------------------------------------------- contacts (D0)
def contact_potential(C, mode="codata2022", T=300):
    """psi_c = U_T asinh(C / 2 n_i) (charge neutrality, Boltzmann), V."""
    c = cset(mode)
    Vt = c["k"] * mp.mpf(T) / c["q"]
    return float(Vt * mp.asinh(mp.mpf(C) / (2 * c["ni"])))


def contact_densities(C, mode="codata2022"):
    """Exact (n, p) with n - p = C and n p = n_i^2 (no DEVSIM 1e-10 offset)."""
    c = cset(mode)
    C = mp.mpf(C)
    s = mp.sqrt(C * C + 4 * c["ni"] ** 2)
    if C >= 0:
        n = (C + s) / 2
        p = c["ni"] ** 2 / n
    else:
        p = (s - C) / 2
        n = c["ni"] ** 2 / p
    return float(n), float(p)


# ---------------------------------------------------------------- abrupt pn junction (D2)
def vbi(Na, Nd, mode="codata2022", T=300):
    """Built-in potential U_T ln(N_A N_D / n_i^2) (Sze-Ng; D2-01). Exact psi drop between neutral contacts is
    U_T [asinh(N_D/2n_i) + asinh(N_A/2n_i)], equal to this to < 1e-12 V for N >= 1e14."""
    c = cset(mode)
    Vt = c["k"] * mp.mpf(T) / c["q"]
    return float(Vt * mp.log(mp.mpf(Na) * mp.mpf(Nd) / c["ni"] ** 2))


def psi_drop_exact(Na, Nd, mode="codata2022", T=300):
    return contact_potential(Nd, mode, T) - contact_potential(-Na, mode, T)


def junction_peak_field(Na, Nd, mode="codata2022", T=300):
    """Exact peak field (V/cm) of an abrupt 1D junction, full Boltzmann Poisson, no mesh.

    First integral on each side from its neutral bulk: (eps/2) E^2 = q INT_{psi_j}^{psi_bulk} rho(psi)/q dpsi with
    rho = q (p - n + C). Continuity of E at the junction fixes psi_j; then E_max = E(psi_j). verify-report sec. 4
    gives 45319.534 V/cm for 1e16/1e17 (codata, eps 11.7, n_i 1e10).
    Here Na is on the p side (C = -Na), Nd on the n side (C = +Nd).
    """
    c = cset(mode)
    Vt = c["k"] * mp.mpf(T) / c["q"]
    ni, q, eps = c["ni"], c["q"], c["eps_si"] * c["eps0"]
    psi_n = Vt * mp.asinh(mp.mpf(Nd) / (2 * ni))
    psi_p = -Vt * mp.asinh(mp.mpf(Na) / (2 * ni))

    def G(psi, psib, C):
        # INT_{psib}^{psi} (n - p - C) dpsi' with n = ni e^{psi/Vt}, p = ni e^{-psi/Vt}
        return (ni * Vt * (mp.exp(psi / Vt) - mp.exp(psib / Vt))
                + ni * Vt * (mp.exp(-psi / Vt) - mp.exp(-psib / Vt)) - C * (psi - psib))

    def e2_n(psi):
        return 2 * q / eps * G(psi, psi_n, mp.mpf(Nd))

    def e2_p(psi):
        return 2 * q / eps * G(psi, psi_p, -mp.mpf(Na))

    psij = mp.findroot(lambda s: e2_n(s) - e2_p(s), (psi_p + 1e-3, psi_n - 1e-3), solver="anderson")
    return float(mp.sqrt(e2_n(psij))), float(psij)


def depletion_emax(Na, Nd, mode="codata2022", T=300, tail=True):
    """Depletion-approximation peak field sqrt(2 q (V_bi - 2U_T) / eps * Na Nd/(Na + Nd)) (tail=True) or with V_bi."""
    c = cset(mode)
    Vt = c["k"] * mp.mpf(T) / c["q"]
    V = mp.mpf(vbi(Na, Nd, mode, T)) - (2 * Vt if tail else 0)
    Neff = mp.mpf(Na) * mp.mpf(Nd) / (mp.mpf(Na) + mp.mpf(Nd))
    return float(mp.sqrt(2 * c["q"] * V * Neff / (c["eps_si"] * c["eps0"])))


# ---------------------------------------------------------------- MOS closed forms (D5)
def mos_closed_forms(Na=1e17, t_ox=10e-7, mode="codata2022", T=300):
    """Delta-depletion closed forms for a p-substrate MOS stack (Sze-Ng sec. 4.3, Taur-Ning 4.24, 4.44), phi_ms = 0,
    Q_f = 0. Returns dict: phi_F (V), W_max (cm), C_ox (F/cm^2), Cmin_over_Cox, L_D (cm), CFB_over_Cox, V_T (V)."""
    c = cset(mode)
    Vt = c["k"] * mp.mpf(T) / c["q"]
    q, ni = c["q"], c["ni"]
    es, eo = c["eps_si"] * c["eps0"], c["eps_ox"] * c["eps0"]
    Na = mp.mpf(Na)
    phiF = Vt * mp.log(Na / ni)
    Wmax = mp.sqrt(2 * es * 2 * phiF / (q * Na))
    Cox = eo / mp.mpf(t_ox)
    Cdmin = es / Wmax
    Cmin = 1 / (1 / Cox + 1 / Cdmin)
    LD = mp.sqrt(es * Vt / (q * Na))
    CFB = 1 / (1 / Cox + LD / es)
    VT = 2 * phiF + q * Na * Wmax / Cox
    return {"phi_F": float(phiF), "W_max": float(Wmax), "C_ox": float(Cox), "Cmin_over_Cox": float(Cmin / Cox),
            "L_D": float(LD), "CFB_over_Cox": float(CFB / Cox), "V_T": float(VT)}


def qf_shift(Qf_cm2=1e11, t_ox=10e-7, mode="codata2022"):
    """Flat-band shift of a fixed sheet charge at the interface: -q Q_f / C_ox (V)."""
    c = cset(mode)
    return float(-c["q"] * mp.mpf(Qf_cm2) * mp.mpf(t_ox) / (c["eps_ox"] * c["eps0"]))


def mobile_ion_shift(Nm_cm2, centroid_from_gate, t_ox=10e-7, mode="codata2022"):
    """Sheet charge at distance x from the gate: dV_FB = -q N x / (eps_ox) (Sze eq. 62)."""
    c = cset(mode)
    return float(-c["q"] * mp.mpf(Nm_cm2) * mp.mpf(centroid_from_gate) / (c["eps_ox"] * c["eps0"]))


# ---------------------------------------------------------------- parallel dielectric (D6)
def parallel_dielectric_C(t_ox, t_si, width, mode="codata2022"):
    """Two layers side by side between two plates at distance `width`: C = (eps_ox t_ox + eps_si t_si) eps0 / width
    (F per cm depth)."""
    c = cset(mode)
    return float((c["eps_ox"] * mp.mpf(t_ox) + c["eps_si"] * mp.mpf(t_si)) * c["eps0"] / mp.mpf(width))


# ---------------------------------------------------------------- mobility and lifetimes (D3, D7)
# Parameter tables transcribed from research/1219/guides/D3.md sec. 3 and D7.md sec. 3 (registry ids dev.masetti.*,
# dev.ct.*; B alpha 0.719 and p_c 9.23e16 read in thurber1980b Table III per verify-report sec. 5).
MASETTI = {
    "arsenic": dict(mu0=52.2, mumax=1417.0, mu1=43.4, Cr=9.68e16, Cs=3.43e20, alpha=0.680, beta=2.00, pc=0.0),
    "phosphorus": dict(mu0=68.5, mumax=1414.0, mu1=56.1, Cr=9.20e16, Cs=3.41e20, alpha=0.711, beta=1.98, pc=0.0),
    "boron": dict(mu0=44.9, mumax=470.5, mu1=29.0, Cr=2.23e17, Cs=6.10e20, alpha=0.719, beta=2.00, pc=9.23e16),
}
CT = {"n": dict(mumax=1330.0, mumin=65.0, alpha=0.72, Nref=8.5e16),
      "p": dict(mumax=495.0, mumin=47.7, alpha=0.76, Nref=6.3e16)}


def masetti(N_total, dopant, **override):
    """Masetti 1983 eq. 1 (donors) / eq. 4 (boron), total doping N (cm^-3), 300 K."""
    P = dict(MASETTI[dopant], **override)
    N = mp.mpf(N_total)
    first = P["mu0"] * mp.exp(-P["pc"] / N) if dopant == "boron" else P["mu0"]
    if dopant == "boron":
        return float(first + P["mumax"] / (1 + (N / P["Cr"]) ** P["alpha"]) - P["mu1"] / (1 + (P["Cs"] / N) ** P["beta"]))
    return float(first + (P["mumax"] - P["mu0"]) / (1 + (N / P["Cr"]) ** P["alpha"])
                 - P["mu1"] / (1 + (P["Cs"] / N) ** P["beta"]))


def caughey_thomas(N_total, carrier):
    P = CT[carrier]
    N = mp.mpf(N_total)
    return float(P["mumin"] + (P["mumax"] - P["mumin"]) / (1 + (N / P["Nref"]) ** P["alpha"]))


def canali_eq2(carrier, T=300):
    """Canali 1975 eq. (2) at T: returns (beta, v_s = mu E_c) (D7 guide sec. 3)."""
    T = mp.mpf(T)
    if carrier == "n":
        mu, Ec, beta = 1.42e9 * T ** -2.42, 1.01 * T ** 1.55, 2.57e-2 * T ** 0.66
    else:
        mu, Ec, beta = 1.31e8 * T ** -2.2, 1.24 * T ** 1.68, 0.46 * T ** 0.17
    return float(beta), float(mu * Ec)


def canali_velocity(mu_low, E, beta, vs):
    """v = mu E with mu = mu_L / (1 + (mu_L E / v_s)^beta)^(1/beta) (Canali eq. 1)."""
    mu_low, E = mp.mpf(mu_low), mp.mpf(E)
    return float(mu_low * E / (1 + (mu_low * E / vs) ** beta) ** (1 / mp.mpf(beta)))


def srh_lifetime_doping(N_total, carrier):
    """Scharfetter / Selberherr set 3: tau = tau0 / (1 + N / 7.1e15), tau_n0 3.95e-4 s, tau_p0 3.52e-5 s."""
    tau0 = 3.95e-4 if carrier == "n" else 3.52e-5
    return float(tau0 / (1 + mp.mpf(N_total) / mp.mpf("7.1e15")))


def auger_lifetime(N, C):
    return float(1 / (mp.mpf(C) * mp.mpf(N) ** 2))


# ---------------------------------------------------------------- exact quasi-static LF C-V (D5)
def mos_lf_exact(VG_list, N_sub=1e17, sub_type="p", t_ox=10e-7, phi_ms=0.0, Qf=0.0, mode="codata2022", T=300):
    """Exact low-frequency C/C_ox of an ideal 1D MOS capacitor on a uniform, semi-infinite substrate, Boltzmann
    statistics (Sze-Ng sec. 4.3.1, eq. for F(psi_s, n0/p0)); fixed sheet charge Qf (cm^-2) at the interface.
    Returns list of (C_LF/C_ox, psi_s). psi_s = band bending, positive toward inversion of a p substrate.
    For an n substrate the problem is mirrored (V_G -> -V_G, phi_ms -> -phi_ms, Qf -> -Qf)."""
    c = cset(mode)
    Vt = c["k"] * mp.mpf(T) / c["q"]
    q, ni = c["q"], c["ni"]
    es, eo = c["eps_si"] * c["eps0"], c["eps_ox"] * c["eps0"]
    N = mp.mpf(N_sub)
    maj = (N + mp.sqrt(N * N + 4 * ni * ni)) / 2
    mino = ni * ni / maj
    Cox = eo / mp.mpf(t_ox)
    sgn = 1 if sub_type == "p" else -1

    def Qs(ps):  # semiconductor charge per area (C/cm^2), majority = holes in the mirrored frame
        b = ps / Vt
        F2 = (mp.exp(-b) + b - 1) + (mino / maj) * (mp.exp(b) - b - 1)
        F = mp.sqrt(F2) if F2 > 0 else mp.mpf(0)
        return -mp.sign(ps) * mp.sqrt(2 * q * maj * es * Vt) * F

    VFB = mp.mpf(phi_ms) - q * mp.mpf(Qf) / Cox  # physical frame (any substrate type)
    out = []
    for VG in VG_list:
        Vm = sgn * (mp.mpf(VG) - VFB)  # mirrored gate voltage above flat band

        def f(ps):
            return ps - Qs(ps) / Cox - Vm
        lo, hi = mp.mpf(-2), mp.mpf(2)  # f is increasing in psi_s; plain bisection to 1e-40 V
        for _ in range(200):
            mid = (lo + hi) / 2
            if f(mid) > 0:
                hi = mid
            else:
                lo = mid
        ps = (lo + hi) / 2
        if abs(ps) < mp.mpf(10) ** -30:
            Cs = es / mp.sqrt(es * Vt / (q * maj))  # flat band: eps / L_D (majority)
            Cs = Cs * mp.sqrt((1 + mino / maj) / 1)
        else:
            Cs = -mp.diff(Qs, ps)
        C = 1 / (1 / Cox + 1 / Cs)
        out.append((float(C / Cox), float(ps)))
    return out


if __name__ == "__main__":  # quick print for REVIEW.md evidence
    print("Vt codata", thermal_voltage(), "parity", thermal_voltage("devsim_parity"))
    print("B identity", bernoulli_identity_symbolic())
    print("Vbi 1e16/1e17", vbi(1e17, 1e16), "drop exact", psi_drop_exact(1e17, 1e16))
    print("Emax", junction_peak_field(1e17, 1e16))
    print("depletion Emax (Vbi-2kT)", depletion_emax(1e17, 1e16), "(Vbi)", depletion_emax(1e17, 1e16, tail=False))
    print("MOS", mos_closed_forms())
    print("MOS parity", mos_closed_forms(mode="devsim_parity"))
    print("Qf shift", qf_shift())
