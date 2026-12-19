"""Contact options on top of the coupled 1D drift-diffusion solver: Schottky image-force lowering and circuit drives
(research/1219/contacts-report.md sec. 2 block C, 3.2, 3.6; building blocks in physics/contacts.py).

The Schottky and surface-recombination (Robin) contacts themselves live in the main assembly (dd/assemble1d.py,
dd/contacts.py; d3-diode). This module adds, without changing those files:

- ``BoundarySolver``: a stateful bias-continuation driver around the same system, Newton and terminal-current code, with
  optional image-force lowering at Schottky contacts (Genius form, both barriers moved, holes mirrored; contacts
  finding 2). The lowering uses the bias-only depletion-approximation surface field of the contacts run
  (image_force.py "genius" set-up): E = sqrt(2 q N_D |psi_s|/eps_s), |psi_s| = phi_B - U_T ln(N_c/N_D) - V (clamped at
  0 past flat band), dphi = sqrt(q E/(4 pi eps_s)). n-type Schottky contacts only. Off by default (DEVICE-START-HERE).
- ``solve_circuit`` / ``solve_current_drive``: block C (voltage, current, series resistor, floating) as an outer Newton
  on the contact voltage, log-damped, absolute stop in volts, started from a voltage-driven solution (contacts P4).
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np

from ..errors import ConvergenceError, RefusalError
from ..physics.contacts import NC_300, RICHARDSON_N, image_force_lowering, schottky_equilibrium
from ..structure import BiasResult
from .contacts import contact_values
from .newton import NewtonInfo, newton_solve
from .solve import DDOptions, _result, build_system, equilibrium_state
from .stopping import stop_report


class BoundarySolver:
    """Bias continuation with state kept between calls; ``image_force=True`` lowers Schottky barriers with bias."""

    def __init__(self, device, consts, models=None, options: DDOptions | None = None, image_force: bool = False):
        if getattr(models, "bgn", None) not in (None, "none") or getattr(models, "fermi_dirac", False):
            raise RefusalError("BoundarySolver: band-gap narrowing / Fermi-Dirac not wired here (contact n_ie); "
                               "use dd.solve_bias_1d")
        self.sys, self.prov = build_system(device, consts, models)
        self.device, self.consts = device, consts
        self.opts = options or DDOptions()
        self.image_force = bool(image_force)
        self._contact_at = {c.node: c for c in device.contacts}
        if self.image_force:
            for node, prm in self.sys.robin.items():
                if prm.kind == "schottky" and device.net[node] <= 0:
                    raise RefusalError("image-force lowering is coded for n-type Schottky contacts only")
        u, n, p = equilibrium_state(self.sys)
        self.z = self.sys.pack(u, n, p)
        self.bias = {}
        self.info = NewtonInfo()
        self._solve({})

    def image_force_dphi(self, node: int, V: float) -> float:
        """Barrier lowering (V) at the Schottky contact on ``node`` at bias V (see module docstring)."""
        c = self._contact_at[node]
        ND = float(self.device.net[node])
        es, q = self.consts.eps_si_abs, self.consts.q
        psi_s = max(c.barrier - self.consts.Vt * math.log(NC_300 / ND) - V, 0.0)
        return float(image_force_lowering(math.sqrt(2.0 * q * ND * psi_s / es), es, q))

    def fixed_values(self, bias: dict):
        """Boundary arrays (u, n, p) for ``bias``; with image force the Schottky parameters are lowered in place."""
        u, n, p = contact_values(self.device, self.consts, bias)
        if self.image_force:
            Vt = self.consts.Vt
            for node, prm in list(self.sys.robin.items()):
                if prm.kind != "schottky":
                    continue
                c = self._contact_at[node]
                V = float(bias.get(c.name, 0.0))
                A_n = RICHARDSON_N if c.richardson is None else float(c.richardson)
                bc = schottky_equilibrium(c.barrier, self.consts, A_n=A_n, dphi=self.image_force_dphi(node, V))
                self.sys.robin[node] = dataclasses.replace(prm, psi_offset=bc.psi_offset, n0=bc.n0, p0=bc.p0)
                u[node], n[node], p[node] = (bc.psi_offset + V) / Vt, bc.n0, bc.p0
        return u, n, p

    def _solve(self, bias):
        fx = self.fixed_values(bias)
        info = NewtonInfo()
        z, info = newton_solve(self.sys, self.z, *fx, tol=self.opts.tol_update, maxit=self.opts.max_newton, info=info)
        self.z, self.fix, self.bias, self.info = z, fx, dict(bias), info
        return info

    def solve(self, bias: dict, step: float | None = None) -> BiasResult:
        """Continue from the current solution to ``bias`` (first step 0.05 V, x1.5 after success, /2 on failure)."""
        step = step or min(self.opts.first_step, 0.05)
        names = sorted(set(self.bias) | set(bias))
        a = np.array([self.bias.get(k, 0.0) for k in names])
        b = np.array([float(bias.get(k, 0.0)) for k in names])
        span = float(np.max(np.abs(b - a))) if names else 0.0
        s, ds = 0.0, (min(step / span, 1.0) if span else 1.0)
        z0, b0, f0 = self.z, self.bias, getattr(self, "fix", None)
        while s < 1.0:
            st = min(1.0, s + ds)
            try:
                self._solve(dict(zip(names, (a + st * (b - a)).tolist())))
            except ConvergenceError:
                self.z, self.bias, self.fix = z0, b0, f0
                ds /= 2
                if ds * max(span, 1e-30) < self.opts.min_step:
                    raise
                continue
            z0, b0, f0 = self.z, self.bias, self.fix
            s = st
            ds *= self.opts.grow
        return self.result()

    def result(self) -> BiasResult:
        u, n, p = self.sys.unpack(self.z, *self.fix)
        prov = dict(self.prov)
        prov["image_force"] = self.image_force
        return _result(self.sys, u, n, p, self.bias, self.info, prov, stop_report(self.sys, u, n, p))


def solve_circuit(solver: BoundarySolver, contact: str, drive, V0: float = 0.0, tol_V: float = 1e-12,
                  max_iter: int = 60, h: float = 1e-6) -> tuple[float, BiasResult]:
    """Driven contact (block C) as an outer Newton on the contact voltage V_c: r(V_c, I_c(V_c)) = 0 with ``drive`` a
    physics.contacts.CircuitDrive. Starts from the voltage-driven solution at V0; log-damped updates (same rule as
    psi); absolute stop in volts. dI/dV by a centred difference of ``h`` volts on converged solutions.
    Returns (V_c, BiasResult at V_c). Current convention: from the contact into the device (INTERFACE.md sec. 2)."""
    from ..physics.contacts import damp_contact_voltage

    Vt = solver.consts.Vt
    V = float(V0)
    res = solver.solve({contact: V})
    dV = float("inf")
    for _ in range(max_iter):
        r, dr_dV, dr_dI = drive.residual(V, res.current[contact])
        if dr_dI:
            Ip = solver.solve({contact: V + h}).current[contact]
            Im = solver.solve({contact: V - h}).current[contact]
            dr_dV = dr_dV + dr_dI * (Ip - Im) / (2 * h)
        if dr_dV == 0 or not np.isfinite(dr_dV):
            raise ConvergenceError("circuit drive: zero or non-finite dr/dV")
        dV = float(damp_contact_voltage(-r / dr_dV, Vt))
        V += dV
        res = solver.solve({contact: V})
        if abs(dV) < tol_V:
            return V, res
    raise ConvergenceError(f"circuit drive did not converge (last dV {dV:.2e} V)")


def solve_current_drive(solver: BoundarySolver, contact: str, I_set: float, V0: float = 0.0, **kw):
    """Current-driven contact: V_c with I_c(V_c) = I_set (A/cm^2, into the device). See solve_circuit."""
    from ..physics.contacts import CircuitDrive

    return solve_circuit(solver, contact, CircuitDrive("current", I_set), V0=V0, **kw)


__all__ = ["BoundarySolver", "solve_circuit", "solve_current_drive"]
