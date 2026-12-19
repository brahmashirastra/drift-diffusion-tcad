"""MOS capacitor C-V and conductance at any frequency, from the D5 equilibrium state (D8, owner d8-cv).

The dc state of a MOS capacitor is exact equilibrium (J = 0, both quasi-Fermi levels at the body Fermi level), so the
D5 solver (``mos.quasi_static.MOSCapacitor1D``) gives it; this module linearises the full drift-diffusion system at
that state with the quasi-Fermi formulation (:mod:`.small_signal`, phi_n = phi_p = 0 exactly) and solves the
sinusoidal steady state. f -> 0 gives D5's quasi-static C_lf, high f gives Brews' HF (cv-report s2.3-2.4); in
between is the LF-to-HF transition set by generation and minority diffusion from the body.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..errors import RefusalError
from ..structure import Contact, Device1D, State1D
from .small_signal import gate_charge_response, linearize

__all__ = ["MOSACResult", "mos_ac_cv", "device_from_capacitor"]


@dataclass
class MOSACResult:
    """V (gate V), f (Hz); C[i, j] and G[i, j] at V[i], f[j] (F/cm^2, S/cm^2); C_ox; provenance."""
    V: np.ndarray
    f: np.ndarray
    C: np.ndarray
    G: np.ndarray
    C_ox: float
    provenance: dict = field(default_factory=dict)


def device_from_capacitor(cap):
    """Device1D (gate at node 0, ohmic body at the last node) on the mesh and doping of a D5 MOSCapacitor1D."""
    st = cap.stack
    si = cap.Vsi > 0
    N = cap.N
    Nd = np.where(si, st.N_sub if st.sub_type == "n" else 0.0, 0.0)
    Na = np.where(si, st.N_sub if st.sub_type == "p" else 0.0, 0.0)
    if st.N_m:
        raise RefusalError("AC with mobile ions is not supported (they do not move at small-signal frequencies, but "
                           "their dc charge needs the D5 sheet; next version)")
    return Device1D(cap.mesh, Nd, Na, [Contact("gate", 0, "gate", phi_ms=st.phi_ms), Contact("body", N - 1, "ohmic")],
                    Qf=st.Qf)


def mos_ac_cv(stack, sweep, consts, freqs, *, mobility=None, lifetime=None, max_step=0.1, trap_kw=None,
              **mesh_opts):
    """Gate C and G per area over gate voltages ``sweep`` and frequencies ``freqs`` (Hz, f = 0 allowed: quasi-static).

    mobility (mu_n, mu_p) and lifetime (tau_n, tau_p) set the transition frequency only; the LF and HF limits do not
    depend on them. Defaults: the constants set's values (devsim_parity) else the models default (d7).
    Interface traps: ``stack.Dit`` (a D5 TrapSpectrum) responds through its SRH rate equation; ``trap_kw`` sets
    sigma_n, sigma_p, v_th (defaults in :class:`.small_signal.InterfaceTraps`)."""
    from ..mos.analytic import closed_forms
    from ..mos.quasi_static import MOSCapacitor1D
    cap = MOSCapacitor1D(stack, consts, **mesh_opts)
    dev = device_from_capacitor(cap)
    traps = None
    if stack.Dit is not None:
        from .small_signal import InterfaceTraps
        traps = InterfaceTraps.from_spectrum(cap.iif, stack.Dit, **(trap_kw or {}))
    VGs = np.atleast_1d(np.asarray(sweep, float))
    f = np.atleast_1d(np.asarray(freqs, float))
    C = np.zeros((VGs.size, f.size))
    G = np.zeros_like(C)
    VFB = closed_forms(stack, consts)["V_FB"]
    order = np.argsort(np.abs(VGs - VFB))
    for i in order:   # continuation outward from flat band (both directions start there)
        v = VGs[i]
        cap.psi = None
        cap.solve(VFB)
        nsub = max(1, math.ceil(abs(v - VFB) / max_step))
        for vv in np.linspace(VFB, v, nsub + 1)[1:]:
            cap.solve(vv)
        psi = cap.psi
        n, p = cap._carriers(psi)
        m = linearize(dev, State1D(psi, n, p), consts, phi_n=0.0, phi_p=0.0, mobility=mobility, lifetime=lifetime,
                      traps=traps)
        dQ = gate_charge_response(m, f)
        C[i] = dQ.real
        G[i] = -2 * np.pi * f * dQ.imag
    prov = dict(consts.provenance(), model="small-signal DD at the D5 equilibrium state (quasi-Fermi unknowns, "
                "running balances)", nodes=cap.N, h_si0=float(cap.h[cap.iif]))
    return MOSACResult(VGs, f, C, G, cap.Cox, prov)
