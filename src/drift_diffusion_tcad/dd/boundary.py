"""Contacts with state: a bias-continuation solver object and driven contacts (block C) for the 1D drift-diffusion
solver (research/1219/contacts-report.md sec. 2 block C, 3.2, 3.4, 3.6; building blocks in physics/contacts.py).

Schottky (thermionic emission) and surface-recombination contacts are part of the native assembly (DDSystem1D,
dd/contacts.py: Contact(kind="schottky", barrier=...), Contact(kind="ohmic", surface_recomb=S)); this module keeps
d5-mos's interface on top of it:
- ``BoundarySolver(device, consts, models, options, Nc, Nv, image_force)``: holds the current solution and continues
  from it (``solve(bias)``); ``image_force=True`` lowers an n-type Schottky barrier by the Genius-form image force at
  each bias (off by default, DEVICE-START-HERE sec. 4).
- ``solve_circuit(solver, contact, drive)`` with a physics.contacts.CircuitDrive (voltage, current, series resistor,
  floating): outer Newton on the contact voltage, log-damped (contacts proposal P4), absolute stop in volts.
- ``solve_current_drive(solver, contact, I_set)``.
Written by d5-mos as a subclass of the assembly; reduced by d3-diode to this layer when the flux contacts moved into
the assembly (one implementation of the boundary rows, so the two cannot disagree).
"""
from __future__ import annotations

import numpy as np

from ..errors import ConvergenceError, RefusalError
from ..structure import BiasResult
from .newton import NewtonInfo
from .solve import DDOptions, _continue, _result, _solve_at, build_system, equilibrium_state
from .stopping import stop_report


class BoundarySolver:
    """Bias continuation for a two-contact 1D device with any supported contacts (ohmic, SRV, Schottky)."""

    def __init__(self, device, consts, models=None, options: DDOptions | None = None, Nc=None, Nv=None,
                 image_force: bool = False):
        if {c.node for c in device.contacts} != {0, device.mesh.n_nodes - 1} or len(device.contacts) != 2:
            raise RefusalError("1D boundary solver needs exactly two contacts, on the first and last node")
        self.sys, self.prov = build_system(device, consts, models, image_force=image_force, Nc=Nc, Nv=Nv)
        self.opts = options or DDOptions()
        u, n, p = equilibrium_state(self.sys)
        z = self.sys.pack(u, n, p)
        z, self.fix = _solve_at(self.sys, z, {}, self.opts, NewtonInfo())
        self.z = z
        self.bias = {}
        self._info = NewtonInfo()

    def solve(self, bias: dict, step: float | None = None) -> BiasResult:
        """Continue from the current solution to ``bias`` (first step 0.05 V or ``step``, x1.5, /2 on failure)."""
        opts = DDOptions(**{**self.opts.__dict__, "first_step": step or min(self.opts.first_step, 0.05)})
        info = NewtonInfo()
        self.z, self.fix = _continue(self.sys, self.z, self.bias, bias, opts, info)
        self.bias = {k: float(v) for k, v in bias.items()}
        self._info = info
        return self.result(info)

    def state(self):
        return self.sys.unpack(self.z, *self.fix)

    def result(self, info=None) -> BiasResult:
        u, n, p = self.state()
        rep = stop_report(self.sys, u, n, p)
        prov = dict(self.prov)
        prov.update({"contacts": {c.name: c.kind for c in self.sys.device.contacts},
                     "image_force": self.sys.image_force})
        return _result(self.sys, u, n, p, self.bias, info or self._info, prov, rep)


def solve_circuit(solver: BoundarySolver, contact: str, drive, V0: float = 0.0, tol_V: float = 1e-12,
                  max_iter: int = 60, h: float = 1e-6) -> tuple[float, BiasResult]:
    """Driven contact (block C) solved as an outer Newton on the contact voltage V_c: r(V_c, I_c(V_c)) = 0 with
    ``drive`` a physics.contacts.CircuitDrive (voltage, current, resistor, floating). Starts from the voltage-driven
    solution at V0 (contacts proposal P4: current ramps start from a voltage solution), log-damped updates (same rule
    as psi), absolute stop in volts. dI/dV by a centred difference of ``h`` volts on converged solutions.
    Returns (V_c, BiasResult at V_c)."""
    from ..physics.contacts import damp_contact_voltage

    Vt = solver.sys.Vt
    V = float(V0)
    res = solver.solve({contact: V})
    dV = float("inf")
    for _ in range(max_iter):
        I = res.current[contact]
        r, dr_dV, dr_dI = drive.residual(V, I)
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


def jacobian_of(system, u, n, p):
    """Exposed for the Jacobian Taylor test."""
    return system.residual(u, n, p, jac=True)


__all__ = ["BoundarySolver", "solve_circuit", "solve_current_drive"]
