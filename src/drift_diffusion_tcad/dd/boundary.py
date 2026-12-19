"""Flux (Robin) contacts for the 1D drift-diffusion solver: Schottky thermionic emission and surface recombination
velocity (research/1219/contacts-report.md sec. 2 block B, 3.2, 3.4; building blocks in physics/contacts.py).

A Robin contact node keeps all three unknowns in the Newton vector. Its Poisson row is replaced by the fixed value
u - u_bc = 0 (block A); each carrier row is either a fixed value (c - c_bc = 0) or the bulk row plus the surface
term (block B). With the assembly's row convention (rows = Fn_{i+1/2} - Fn_{i-1/2} - R V for electrons,
Fp_{i+1/2} - Fp_{i-1/2} + R V for holes, F = J/q positive in +x), a surface that lets carriers leave at the rate
S (c - c0) adds  -S_n (n - n0)  to the electron row and  +S_p (p - p0)  to the hole row, at either end of the device
(derivation in NOTES-d5-mos.md; checked by the limits S = 0 (Neumann) and S -> infinity (ohmic), see tests).

Contact kinds (structure.Contact):
- "schottky": psi = V + U_T ln(n0/n_i); electrons and holes both thermionic, S = v_R, v_Rp (Sze-Ng eq. 58-60, 81-83);
  ``barrier`` (eV) required, ``richardson`` optional (A** for electrons; holes keep 30 A/cm^2K^2).
- "ohmic" with ``surface_recomb`` = S (cm/s): psi and the majority carrier fixed (ohmic values), minority carrier
  Robin with c0 its equilibrium density (the srv_devsim set-up: back contact, holes ohmic, electrons S).
Image-force lowering is off unless ``image_force=True`` is passed (DEVICE-START-HERE sec. 4 default).
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_banded

from ..errors import ConvergenceError, RefusalError
from ..physics.contacts import RICHARDSON_N, RICHARDSON_P, ohmic_values, schottky_equilibrium
from ..structure import BiasResult, State1D
from .assemble1d import DDSystem1D
from .newton import NewtonInfo, newton_solve
from .solve import DDOptions, resolve_models


@dataclass
class RobinSpec:
    node: int
    name: str
    kind: str                 # "schottky" | "srv"
    S_n: float | None         # cm/s, None = fixed value (Dirichlet) for electrons
    S_p: float | None
    n0: float                 # equilibrium densities at the surface (cm^-3)
    p0: float
    u_offset: float           # u_bc = V/U_T + u_offset


def _is_robin(c) -> bool:
    return c.kind == "schottky" or (c.kind == "ohmic" and c.surface_recomb is not None)


class BoundaryDDSystem1D(DDSystem1D):
    """DDSystem1D with Schottky and surface-recombination contacts (all-silicon, contacts on the end nodes)."""

    def __init__(self, device, consts, recombination, mobility, Nc=None, Nv=None, image_force=False):
        dev0 = copy.copy(device)
        dev0.contacts = [copy.copy(c) for c in device.contacts]
        for c in dev0.contacts:
            if c.kind not in ("ohmic", "schottky"):
                raise RefusalError(f"contact {c.name!r}: kind {c.kind!r} not supported in 1D drift-diffusion")
            c.kind = "ohmic"
        super().__init__(dev0, consts, recombination, mobility)
        self.device = device
        self.robin = []
        self.image_force = bool(image_force)
        kw = {}
        if Nc is not None:
            kw["Nc"] = Nc
        if Nv is not None:
            kw["Nv"] = Nv
        for c in device.contacts:
            if not _is_robin(c):
                continue
            if c.kind == "schottky":
                bc = schottky_equilibrium(c.barrier, consts, A_n=c.richardson or RICHARDSON_N, A_p=RICHARDSON_P, **kw)
                self.robin.append(RobinSpec(c.node, c.name, "schottky", bc.vR_n, bc.vR_p, bc.n0, bc.p0,
                                            bc.psi_offset / consts.Vt))
            else:
                S = float(c.surface_recomb)
                if S < 0 or not math.isfinite(S):
                    raise RefusalError("surface_recomb must be a finite velocity >= 0 (cm/s)")
                C = device.net[c.node]
                psi0, n0, p0 = ohmic_values(C, 0.0, consts)
                minority_n = C < 0
                self.robin.append(RobinSpec(c.node, c.name, "srv", S if minority_n else None,
                                            None if minority_n else S, float(n0), float(p0), float(psi0) / consts.Vt))
        rnodes = {r.node for r in self.robin}
        fixed = np.zeros(self.N, bool)
        for c in device.contacts:
            if c.node not in rnodes:
                fixed[c.node] = True
        self.fixed = fixed
        self.free = np.flatnonzero(~fixed)
        self.index = -np.ones(self.N, int)
        self.index[self.free] = np.arange(self.free.size)
        self.M = 3 * self.free.size
        self.ubc = {}
        self._kw = kw
        if self.image_force:
            for r in self.robin:
                if r.kind == "schottky" and self.C[r.node] <= 0:
                    raise RefusalError("image-force lowering is coded for n-type Schottky contacts only")

    def image_force_dphi(self, r: RobinSpec, V: float) -> float:
        """Barrier lowering at bias V from the depletion-approximation surface field (contacts run, image_force.py
        'genius' mode): E = sqrt(2 q N_D |psi_s|/eps_s), |psi_s| = phi_B - U_T ln(N_c/N_D) - V (clamped at 0 past
        flat band), dphi = sqrt(q E/(4 pi eps_s)). Both barriers move (holes mirrored), Genius form."""
        from ..physics.contacts import NC_300, image_force_lowering

        c = next(cc for cc in self.device.contacts if cc.node == r.node)
        ND = self.C[r.node]
        Nc = self._kw.get("Nc", NC_300)
        es = self.consts.eps_si_abs
        psi_s = max(c.barrier - self.Vt * math.log(Nc / ND) - V, 0.0)
        E = math.sqrt(2.0 * self.consts.q * ND * psi_s / es)
        return float(image_force_lowering(E, es, self.consts.q))

    # ------------------------------------------------------------------ boundary values at a bias
    def fixed_values(self, bias: dict):
        """Full-length (u, n, p) with ohmic contact values; also stores u_bc of the Robin nodes for this bias."""
        names = {c.name for c in self.device.contacts}
        for k in bias:
            if k not in names:
                raise RefusalError(f"bias names unknown contact {k!r}")
        u = np.zeros(self.N)
        n = np.full(self.N, self.ni)
        p = np.full(self.N, self.ni)
        for c in self.device.contacts:
            V = float(bias.get(c.name, 0.0))
            psi, nc, pc = ohmic_values(self.C[c.node], V, self.consts)
            u[c.node], n[c.node], p[c.node] = float(psi) / self.Vt, float(nc), float(pc)
        if self.image_force:
            for r in self.robin:
                if r.kind == "schottky":
                    c = next(cc for cc in self.device.contacts if cc.node == r.node)
                    dphi = self.image_force_dphi(r, float(bias.get(r.name, 0.0)))
                    bc = schottky_equilibrium(c.barrier, self.consts, A_n=c.richardson or RICHARDSON_N,
                                              A_p=RICHARDSON_P, dphi=dphi, **self._kw)
                    r.n0, r.p0, r.u_offset = bc.n0, bc.p0, bc.psi_offset / self.Vt
        self.ubc = {r.node: float(bias.get(r.name, 0.0)) / self.Vt + r.u_offset for r in self.robin}
        return u, n, p

    def residual(self, u, n, p, jac=True):
        out = super().residual(u, n, p, jac)
        F, Jm = (out, None) if not jac else out
        F = F.copy()
        if jac:
            Jm = Jm.tolil()
        for r in self.robin:
            k = self.index[r.node]
            iu, inn, ip = 3 * k, 3 * k + 1, 3 * k + 2
            F[iu] = u[r.node] - self.ubc[r.node]
            if jac:
                Jm.rows[iu], Jm.data[iu] = [iu], [1.0]
            for row, var, S, c, c0, sgn in ((inn, inn, r.S_n, n[r.node], r.n0, -1.0),
                                            (ip, ip, r.S_p, p[r.node], r.p0, +1.0)):
                if S is None:   # fixed value: majority carrier at an SRV contact
                    F[row] = c - (r.n0 if row == inn else r.p0)
                    if jac:
                        Jm.rows[row], Jm.data[row] = [var], [1.0]
                else:
                    F[row] += sgn * S * (c - c0)
                    if jac:
                        Jm[row, var] = Jm[row, var] + sgn * S
        return (F, Jm.tocsc()) if jac else F

    # ------------------------------------------------------------------ terminal current
    def contact_currents(self, u, n, p) -> dict:
        """{name: current from the contact into the device} (A/cm^2).

        Schottky end: the surface fluxes themselves, J_x/q = v_R (n - n0) - v_Rp (p - p0) at the left end (signs
        flip at the right end). Otherwise the minority-current form of dd/current.py with the recombination sum over
        the interior nodes only: summing the electron rows from node 1 to a Robin end node L gives
        Jn(L)/q = Fn_{1/2} + sum_{1..L} R V and Jn(L)/q = Fn_last + R_L V_L, so the end node's own term cancels
        (derivation in NOTES-d5-mos.md)."""
        first, last = 0, self.N - 1
        q = self.consts.q
        J = None
        for r in self.robin:
            if r.kind == "schottky":
                i = r.node
                js = r.S_n * (n[i] - r.n0) - r.S_p * (p[i] - r.p0)
                J = q * js if i == first else -q * js
                break
        if J is None:
            ef = self.fluxes(u, n, p)
            R, _, _ = self.rec.rate(n, p, self.ni)
            rsum = float(np.sum((R * self.vol)[1:-1]))
            if self.C[first] > 0 and self.C[last] < 0:
                Jq = ef.Fp[0] + ef.Fn[-1] - rsum
            else:
                Jq = ef.Fn[0] + ef.Fp[-1] + rsum
            J = q * Jq
        return {c.name: (J if c.node == first else -J) for c in self.device.contacts}


def _equilibrium(system: BoundaryDDSystem1D, u_fix, tol=1e-14, max_iter=200):
    """Zero-bias Poisson-Boltzmann with every contact potential fixed (ohmic and Robin)."""
    N, g, ni = system.N, system.g, system.ni
    u = np.arcsinh(system.C / (2 * ni))
    ends = [0, N - 1]
    for i in ends:
        u[i] = system.ubc.get(i, u_fix[i])
    for _ in range(max_iter):
        d = np.diff(u)
        F = np.zeros(N)
        F[:-1] += g * d
        F[1:] -= g * d
        F = (F + ni * system.vol * (np.exp(-u) - np.exp(u)) + system.Cvol)[1:-1]
        dg = -ni * system.vol * (np.exp(u) + np.exp(-u))
        dd = dg.copy()
        dd[:-1] -= g
        dd[1:] -= g
        ab = np.zeros((3, N - 2))
        ab[0, 1:] = g[1:-1]
        ab[1] = dd[1:-1]
        ab[2, :-1] = g[1:-1]
        du = solve_banded((1, 1), ab, -F)
        du = np.sign(du) * np.log1p(np.abs(du))   # log damping in units of U_T
        u[1:-1] += du
        if np.max(np.abs(du)) < tol:
            break
    else:
        raise ConvergenceError("equilibrium Poisson (boundary contacts) did not converge")
    return u, ni * np.exp(u), ni * np.exp(-u)


class BoundarySolver:
    """Bias continuation for a device with Schottky / SRV contacts (contacts on the first and last node)."""

    def __init__(self, device, consts, models=None, options: DDOptions | None = None, Nc=None, Nv=None,
                 image_force: bool = False):
        if {c.node for c in device.contacts} != {0, device.mesh.n_nodes - 1} or len(device.contacts) != 2:
            raise RefusalError("1D boundary solver needs exactly two contacts, on the first and last node")
        rec, mob, prov = resolve_models(models, consts, device)
        self.sys = BoundaryDDSystem1D(device, consts, rec, mob, Nc=Nc, Nv=Nv, image_force=image_force)
        self.prov = prov
        self.opts = options or DDOptions()
        fx = self.sys.fixed_values({})
        u, n, p = _equilibrium(self.sys, fx[0])
        self.fix = fx
        self.z = self.sys.pack(u, n, p)
        self.bias = {}
        self._solve(self.bias)

    def _solve(self, bias):
        fx = self.sys.fixed_values(bias)
        z, info = newton_solve(self.sys, self.z, *fx, tol=self.opts.tol_update, maxit=self.opts.max_newton,
                               info=NewtonInfo())
        self.z, self.fix, self.bias = z, fx, dict(bias)
        return info

    def solve(self, bias: dict, step: float | None = None) -> BiasResult:
        """Continue from the current solution to ``bias`` with adaptive steps (first 0.05 V, x1.5, /2 on failure)."""
        step = step or min(self.opts.first_step, 0.05)
        names = sorted(set(self.bias) | set(bias))
        a = np.array([self.bias.get(k, 0.0) for k in names])
        b = np.array([float(bias.get(k, 0.0)) for k in names])
        span = float(np.max(np.abs(b - a))) if names else 0.0
        s, ds = 0.0, (min(step / span, 1.0) if span else 1.0)
        z0, b0 = self.z, self.bias
        while s < 1.0:
            st = min(1.0, s + ds)
            target = dict(zip(names, (a + st * (b - a)).tolist()))
            try:
                info = self._solve(target)
            except ConvergenceError:
                self.z, self.bias = z0, b0
                ds /= 2
                if ds * max(span, 1e-30) < self.opts.min_step:
                    raise
                continue
            z0, b0 = self.z, self.bias
            s = st
            ds *= self.opts.grow
        return self.result(info)

    def state(self):
        return self.sys.unpack(self.z, *self.fix)

    def result(self, info=None) -> BiasResult:
        u, n, p = self.state()
        sysm = self.sys
        prov = dict(sysm.consts.provenance())
        prov.update(self.prov)
        prov.update({"contacts": {c.name: c.kind for c in sysm.device.contacts}, "image_force": sysm.image_force})
        st = State1D(psi=u * sysm.Vt, n=n.copy(), p=p.copy())
        q = sysm.consts.q
        ef = sysm.fluxes(u, n, p)
        return BiasResult(state=st, provenance=prov, iterations=getattr(info, "iterations", 0), converged=True,
                          bias=dict(self.bias), current=sysm.contact_currents(u, n, p), Jn=q * ef.Fn, Jp=q * ef.Fp)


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


def jacobian_of(system: BoundaryDDSystem1D, u, n, p):
    """Exposed for the Jacobian Taylor test."""
    return system.residual(u, n, p, jac=True)


__all__ = ["BoundaryDDSystem1D", "BoundarySolver", "solve_circuit", "solve_current_drive"]
