"""Public 2D drift-diffusion entry point (D6; owner d6-2d): ``solve_bias_2d``.

Flow as in 1D (dd/solve.py): equilibrium 2D Poisson -> Boltzmann n, p -> bias continuation (0.1 V first step, x1.5
after success, /2 after failure, minimum 1e-4 V) -> damped, density-scaled Newton (dd/newton.py, reused unchanged) to a
1e-10 scaled update -> residual gate (continuity rows / largest SG term <= 1e-12). Models resolved by the 1D
``resolve_models`` (constant / Masetti / Caughey-Thomas mobility, SRH, Auger).
Currents in A/cm (per cm of depth), positive from the contact into the device; see DDSystem2D.contact_currents.
"""
from __future__ import annotations

import numpy as np

from ..errors import ConvergenceError, RefusalError
from ..poisson.equilibrium2d import solve_equilibrium_2d
from ..structure2d import Device2D, Result2D
from .assemble2d import DDSystem2D
from .newton import NewtonInfo, newton_solve
from .solve import DDOptions


class _Flat:
    """Device view with flattened node arrays (physics functions expect 1D node arrays)."""

    def __init__(self, device: Device2D):
        self.Nd, self.Na = device.Nd.ravel(), device.Na.ravel()
        self.total, self.net = self.Nd + self.Na, self.Nd - self.Na
        self.dopant_n, self.dopant_p = device.dopant_n, device.dopant_p


class _Mobility2D:
    """Low-field mobility on 2D edges from the edge-averaged total doping (referee fix 6), any ModelSet low-field
    model except Klaassen (needs carrier densities per Newton step; not in 2D v1)."""

    def __init__(self, models, consts, device):
        from ..physics import mobility as M
        self.M, self.models, self.consts, self.device = M, models, consts, device

    def edge(self, Nd_e, Na_e):
        m, c = self.models, self.consts
        Nt = np.asarray(Nd_e, float) + np.asarray(Na_e, float)
        kw = {"arora_variant": m.arora_variant} if hasattr(m, "arora_variant") else {}
        mu_n = self.M.low_field(m.mobility, Nt, "n", c, self.device.dopant_n, c.T, value=m.mu_n, **kw)
        mu_p = self.M.low_field(m.mobility, Nt, "p", c, self.device.dopant_p, c.T, value=m.mu_p, **kw)
        return mu_n, mu_p


class _Recombination2D:
    def __init__(self, models, consts, device):
        from ..physics.recombination import net_recombination
        self._f, self.models, self.consts, self.flat = net_recombination, models, consts, _Flat(device)

    def rate(self, n, p, ni):
        return self._f(n, p, self.consts, self.models, device=self.flat)

    def __repr__(self):
        m = self.models
        return f"ModelSet recombination {tuple(m.recombination)} tau {m.tau_n}/{m.tau_p}"


def resolve_models_2d(models, consts, device: Device2D):
    """(recombination, mobility, provenance) for the 2D assembly. models None -> the lead's defaults (devsim_parity:
    constant 400/200 + SRH 1e-5; codata: ModelSet() = Masetti with named dopants, SRH); a tuple of duck-typed
    objects passes through. Refused in 2D v1: Klaassen, Canali field mobility, BGN, Fermi-Dirac."""
    if isinstance(models, tuple):
        rec, mob = models
        return rec, mob, {"mobility_model": type(mob).__name__, "recombination": repr(rec)}
    from ..physics.models import ModelSet
    if models is None:
        models = ModelSet(mobility="constant") if consts.mode == "devsim_parity" else ModelSet()
    if getattr(models, "mobility", None) == "klaassen":
        raise RefusalError("Klaassen mobility is not in 2D drift-diffusion v1")
    if getattr(models, "field_mobility", None) is not None:
        raise RefusalError("field-dependent mobility is not in 2D drift-diffusion v1")
    if getattr(models, "bgn", None) not in (None, "none") or getattr(models, "fermi_dirac", False):
        raise RefusalError("band-gap narrowing / Fermi-Dirac are off in v1.0 drift-diffusion")
    if hasattr(models, "check"):
        models.check(consts)
    rec = _Recombination2D(models, consts, device)
    prov = dict(models.provenance()) if hasattr(models, "provenance") else {}
    prov.setdefault("mobility_model", models.mobility)
    prov["recombination"] = repr(rec)
    return rec, _Mobility2D(models, consts, device), prov


def build_system_2d(device: Device2D, consts, models=None):
    rec, mob, prov = resolve_models_2d(models, consts, device)
    return DDSystem2D(device, consts, rec, mob), prov


def _equilibrium_z(system: DDSystem2D):
    r = solve_equilibrium_2d(system.device, system.consts, tol=1e-13)
    u = r.psi.ravel() / system.Vt
    n = np.where(system.semi, r.n.ravel(), system.ni)
    p = np.where(system.semi, r.p.ravel(), system.ni)
    ufix, nfix, pfix = system.contact_values({})
    u[system.fixed], n[system.fixed], p[system.fixed] = ufix[system.fixed], nfix[system.fixed], pfix[system.fixed]
    return system.pack(u, n, p)


def residual_gate(system: DDSystem2D, u, n, p) -> float:
    """max |continuity row| on free semiconductor nodes / largest one-sided SG term (the numbers that cancel)."""
    FP, FN, FH, _ = system.node_residuals(u, n, p)
    m = system.free[system.semi[system.free]]
    J0 = system.largest_term(u, n, p)
    if m.size == 0 or J0 == 0:
        return 0.0
    return float(max(np.abs(FN[m]).max(), np.abs(FH[m]).max()) / J0)


def _solve_at(system, z, bias, opts, info):
    ufix, nfix, pfix = system.contact_values(bias)
    z, info = newton_solve(system, z, ufix, nfix, pfix, tol=opts.tol_update, maxit=opts.max_newton, info=info)
    return z, (ufix, nfix, pfix)


def _continue(system, z, bias_from, bias_to, opts, info):
    names = sorted(set(bias_from) | set(bias_to))
    a = np.array([bias_from.get(k, 0.0) for k in names], float)
    b = np.array([bias_to.get(k, 0.0) for k in names], float)
    span = float(np.max(np.abs(b - a))) if names else 0.0
    if span == 0.0:
        return _solve_at(system, z, dict(zip(names, b)), opts, info)
    s, step, fx = 0.0, min(opts.first_step / span, 1.0), None
    while s < 1.0:
        s_try = min(1.0, s + step)
        bias = dict(zip(names, (a + s_try * (b - a)).tolist()))
        try:
            z_new, fx = _solve_at(system, z, bias, opts, info)
        except ConvergenceError:
            step /= 2.0
            if step * span < opts.min_step:
                raise
            continue
        z, s = z_new, s_try
        step *= opts.grow
    return z, fx


def solve_bias_2d(device: Device2D, bias: dict, consts, models=None, guess: Result2D | None = None,
                  options: DDOptions | None = None, current_method: str = "auto") -> Result2D:
    """Solve the coupled 2D drift-diffusion system at ``bias`` ({contact: V}); continue from ``guess`` if given."""
    opts = options or DDOptions()
    for k, v in bias.items():
        if not np.isfinite(v):
            raise RefusalError(f"bias on {k!r} not finite")
    system, prov = build_system_2d(device, consts, models)
    info = NewtonInfo()
    if guess is None:
        z = _equilibrium_z(system)
        z, _ = _solve_at(system, z, {}, opts, info)
        start = {}
    else:
        z = system.pack(guess.psi.ravel() / system.Vt, np.where(system.semi, guess.n.ravel(), system.ni),
                        np.where(system.semi, guess.p.ravel(), system.ni))
        start = dict(guess.bias)
    z, (ufix, nfix, pfix) = _continue(system, z, start, bias, opts, info)
    u, n, p = system.unpack(z, ufix, nfix, pfix)
    gate = residual_gate(system, u, n, p)
    if opts.check_residual and gate > opts.tol_residual:
        raise ConvergenceError(f"2D residual gate failed: continuity / J0 = {gate:.2e}")
    shp = device.mesh.shape
    FP = system.node_residuals(u, n, p)[0]
    charge = {c.name: float(-consts.q * FP[c.nodes].sum()) for c in device.contacts}
    provenance = dict(consts.provenance())
    provenance.update(prov)
    provenance.update({"solver": "dd.solve2d", "dopant_n": device.dopant_n, "dopant_p": device.dopant_p,
                       "residual_gate": gate, "current_method": current_method, "nodes": system.N})
    nn = np.where(system.semi, n, 0.0)
    pp = np.where(system.semi, p, 0.0)
    return Result2D(psi=(u * system.Vt).reshape(shp), n=nn.reshape(shp), p=pp.reshape(shp), provenance=provenance,
                    iterations=info.iterations, converged=True, contact_charge=charge,
                    current=system.contact_currents(u, n, p, current_method), bias=dict(bias))


def sweep_2d(device: Device2D, contact: str, voltages, consts, models=None, step=0.05, options=None,
             current_method="auto") -> list:
    """Bias sweep on one contact (others at 0 V), each point continued from the previous one."""
    opts = options or DDOptions()
    opts = DDOptions(**{**opts.__dict__, "first_step": min(opts.first_step, step)})
    out, guess = [], None
    for V in voltages:
        guess = solve_bias_2d(device, {contact: float(V)}, consts, models, guess, opts, current_method)
        out.append(guess)
    return out
