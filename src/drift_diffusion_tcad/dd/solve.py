"""Public 1D drift-diffusion entry points (D3): solve_bias_1d and sweep (INTERFACE.md sec. 3, d3-diode).

Flow (ch04 sec. Gummel to Newton; D3 guide sec. 4): equilibrium Poisson with Boltzmann carriers -> n = n_i e^u,
p = n_i e^-u -> bias continuation from the previous solution (0.1 V first step, x1.5 after success, /2 after a
failure, minimum 1e-4 V) -> optional Gummel sweeps to a 1e-3 scaled update -> damped Newton to a 1e-10 scaled
update, then the residual gate (continuity rows / J0 <= 1e-12).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_banded

from .. import __version__
from ..errors import ConvergenceError, RefusalError
from ..structure import BiasResult, State1D
from .assemble1d import DDSystem1D
from .contacts import contact_values
from .current import contact_currents, edge_currents
from .gummel import gummel_sweeps
from .newton import NewtonInfo, newton_solve
from .stopping import stop_report


@dataclass
class DDOptions:
    """Solver options (defaults from research/1219/solver-report.md recipe)."""
    tol_update: float = 1e-10       # max(|du|, |dn|/n, |dp|/p)
    tol_residual: float = 1e-12     # continuity residual / (J0/q); checked after convergence
    max_newton: int = 60
    gummel: bool = False            # Gummel start before Newton at each bias
    gummel_switch: float = 1e-3
    first_step: float = 0.1         # V, bias continuation
    grow: float = 1.5
    min_step: float = 1e-4
    check_residual: bool = True     # raise if the residual gate fails after the update converged


# ------------------------------------------------------------------------------------------ models adapter
class _ModelSetRecombination:
    """physics.recombination.net_recombination behind the assembly's rate(n, p, ni) call (n_i from consts)."""

    def __init__(self, models, consts, device):
        from ..physics.recombination import net_recombination
        self._f, self.models, self.consts, self.device = net_recombination, models, consts, device

    def rate(self, n, p, ni):
        return self._f(n, p, self.consts, self.models, device=self.device)

    def __repr__(self):
        m = self.models
        return f"ModelSet recombination {tuple(m.recombination)} tau {m.tau_n}/{m.tau_p} auger {m.has_auger}"


class _ModelSetMobility:
    """physics.mobility.mobility(models, device, consts, carrier, at='edge') (total doping, edge-averaged).
    With models.field_mobility == 'canali' the assembly calls field_edge at every residual (D7, d7-models)."""

    def __init__(self, models, consts, device):
        from ..physics import mobility as M
        self.M = M
        self._f, self.models, self.consts, self.device = M.mobility, models, consts, device
        self.field_on = getattr(models, "field_mobility", None) == "canali"
        if self.field_on and getattr(models, "driving_force", "efield") != "efield":
            raise RefusalError("only the plain-field driving force is coupled in Newton (qf is lagged, D7 guide P2)")
        if self.field_on:
            import warnings
            warnings.warn("Canali with the plain electric field lowers mobility in built-in junction fields where "
                          "carriers are not hot (diode current 7-13 % low; D7 guide P1)", M.FieldMobilityWarning,
                          stacklevel=3)

    def field_edge(self, mu_n0, mu_p0, E):
        """Canali on the edges (D7): (mu_n, dmu_n/dE, mu_p, dmu_p/dE); E in V/cm."""
        m, T = self.models, self.consts.T
        mn, dn = self.M.canali_with_derivative(mu_n0, E, "n", T, m.canali_set, m.field_E0)
        mp, dp = self.M.canali_with_derivative(mu_p0, E, "p", T, m.canali_set, m.field_E0)
        return mn, dn, mp, dp

    def edge(self, Nd_e, Na_e):
        return (self._f(self.models, self.device, self.consts, "n", at="edge"),
                self._f(self.models, self.device, self.consts, "p", at="edge"))


def resolve_models(models, consts, device):
    """Return (recombination, mobility, provenance) objects for the assembly.

    models: a physics.models.ModelSet (None -> ModelSet(): Masetti with named dopants, SRH with consts.tau or
    DEVSIM's 1e-5 s, the INTERFACE.md defaults; in devsim_parity mode None -> constant mobility as DEVSIM), or a tuple (recombination, mobility) of duck-typed objects with
    ``rate(n, p, ni)`` and ``edge(Nd_e, Na_e)``. Models the 1D drift-diffusion assembly does not carry yet are
    refused (Klaassen, BGN, Fermi-Dirac); Canali field mobility is coupled in Newton (D7).
    """
    if models is None:
        from ..physics.models import ModelSet
        # devsim_parity mode means DEVSIM's simple_physics set: constant mobility (consts.mu_n/mu_p) and SRH with
        # consts.tau; codata2022 takes the INTERFACE.md v1.0 default (Masetti, dopants named).
        models = ModelSet(mobility="constant") if consts.mode == "devsim_parity" else ModelSet()
    if isinstance(models, tuple):
        rec, mob = models
        return rec, mob, {"mobility_model": type(mob).__name__, "recombination": repr(rec)}
    if getattr(models, "field_mobility", None) not in (None, "canali"):
        raise RefusalError(f"field mobility {models.field_mobility!r} not supported (None or 'canali')")
    if getattr(models, "mobility", None) == "klaassen":
        raise RefusalError("Klaassen mobility needs carrier densities per Newton step; not in D3 yet")
    if getattr(models, "bgn", None) not in (None, "none") or getattr(models, "fermi_dirac", False):
        raise RefusalError("band-gap narrowing / Fermi-Dirac are off in v1.0 drift-diffusion")
    if hasattr(models, "check"):
        models.check(consts)
    rec = _ModelSetRecombination(models, consts, device)
    mob = _ModelSetMobility(models, consts, device)
    prov = dict(models.provenance()) if hasattr(models, "provenance") else {}
    prov.setdefault("mobility_model", models.mobility)
    prov["recombination"] = repr(rec)
    return rec, mob, prov


# ------------------------------------------------------------------------------------------ equilibrium
def equilibrium_state(system, tol=1e-14, max_iter=200):
    """Zero-bias Poisson with Boltzmann carriers (Newton on u, banded), returns full (u, n, p)."""
    ufix, _nfix, _pfix = contact_values(system.device, system.consts, {})
    ni = system.ni
    g = system.g
    N = system.N
    u = np.arcsinh(system.C / (2.0 * ni))
    cn = sorted(c.node for c in system.device.contacts)
    if any(k not in (0, N - 1) for k in cn):
        raise RefusalError("1D drift-diffusion contacts sit on the first or last node")
    u[cn] = ufix[cn]
    a = 1 if 0 in cn else 0            # free range [a, b]; an end without a contact is a zero-field edge
    b = N - 2 if (N - 1) in cn else N - 1

    def res(uu):
        F = np.zeros(N)
        d = np.diff(uu)
        F[:-1] += g * d
        F[1:] -= g * d
        return (F + ni * system.vol * (np.exp(-uu) - np.exp(uu)) + system.Cvol)[a:b + 1]

    for _ in range(max_iter):
        F = res(u)
        dg = -ni * system.vol * (np.exp(u) + np.exp(-u))
        dd = dg.copy()
        dd[:-1] -= g
        dd[1:] -= g
        m = b - a + 1
        ab = np.zeros((3, m))
        ab[0, 1:] = g[a:b]
        ab[1] = dd[a:b + 1]
        ab[2, :-1] = g[a:b]
        du = solve_banded((1, 1), ab, -F)
        t = 1.0
        f0 = np.linalg.norm(F)
        while t > 2.0**-30:
            ut = u.copy()
            ut[a:b + 1] += t * du
            if np.linalg.norm(res(ut)) <= (1 - 1e-4 * t) * f0:
                break
            t /= 2
        u[a:b + 1] += t * du
        if np.abs(t * du).max() < tol:
            break
    else:
        raise ConvergenceError("equilibrium Poisson did not converge")
    return u, ni * np.exp(u), ni * np.exp(-u)


# ------------------------------------------------------------------------------------------ public API
def _result(system, u, n, p, bias, info, prov, report, converged=True):
    Jn, Jp = edge_currents(system, u, n, p)
    c = system.consts
    provenance = dict(c.provenance())
    provenance.update(prov)
    provenance.update({"dopant_n": system.device.dopant_n, "dopant_p": system.device.dopant_p,
                       "package_version": __version__, "git_hash": "", "structure_schema": "",
                       "stop_continuity_over_J0": report.continuity_over_J0,
                       "stop_poisson_rel": report.poisson_rel, "J0": report.J0})
    st = State1D(psi=u * system.Vt, n=n.copy(), p=p.copy())
    return BiasResult(state=st, provenance=provenance, iterations=info.iterations, converged=converged,
                      bias=dict(bias), current=contact_currents(system, u, n, p), Jn=Jn, Jp=Jp)


def build_system(device, consts, models=None, image_force=False, Nc=None, Nv=None):
    rec, mob, prov = resolve_models(models, consts, device)
    if image_force:
        prov = dict(prov)
        prov["image_force"] = True
    return DDSystem1D(device, consts, rec, mob, image_force=image_force, Nc=Nc, Nv=Nv), prov


def _solve_at(system, z, bias, opts: DDOptions, info: NewtonInfo):
    ufix, nfix, pfix = contact_values(system.device, system.consts, bias, system=system)
    if opts.gummel:
        z, ns = gummel_sweeps(system, z, ufix, nfix, pfix, switch_tol=opts.gummel_switch)
        info.history.append(("gummel", ns))
        info.gummel_sweeps = getattr(info, "gummel_sweeps", 0) + ns
    z, info = newton_solve(system, z, ufix, nfix, pfix, tol=opts.tol_update, maxit=opts.max_newton, info=info)
    return z, (ufix, nfix, pfix)


def _continue(system, z, bias_from: dict, bias_to: dict, opts: DDOptions, info: NewtonInfo):
    """Bias continuation along the straight line bias_from -> bias_to with adaptive steps."""
    names = sorted(set(bias_from) | set(bias_to))
    a = np.array([bias_from.get(k, 0.0) for k in names], float)
    b = np.array([bias_to.get(k, 0.0) for k in names], float)
    span = float(np.max(np.abs(b - a))) if names else 0.0
    if span == 0.0:
        z, fx = _solve_at(system, z, dict(zip(names, b)), opts, info)
        return z, fx
    s = 0.0
    step = min(opts.first_step / span, 1.0)
    fx = None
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


def solve_bias_1d(device, bias: dict, consts, models=None, guess=None, options=None) -> BiasResult:
    """Solve the coupled 1D drift-diffusion system at ``bias`` ({contact: V}).

    guess: a BiasResult to continue from (its bias is the starting point); None starts from equilibrium.
    """
    opts = options or DDOptions()
    for k, v in bias.items():
        if not np.isfinite(v):
            raise RefusalError(f"bias on {k!r} not finite")
    system, prov = build_system(device, consts, models)
    info = NewtonInfo()
    if guess is None:
        u, n, p = equilibrium_state(system)
        z = system.pack(u, n, p)
        z, _ = _solve_at(system, z, {}, opts, info)
        start = {}
    else:
        z = system.pack(guess.state.psi / system.Vt, guess.state.n, guess.state.p)
        start = dict(guess.bias)
    z, (ufix, nfix, pfix) = _continue(system, z, start, bias, opts, info)
    u, n, p = system.unpack(z, ufix, nfix, pfix)
    rep = stop_report(system, u, n, p)
    if opts.check_residual and rep.continuity_over_J0 > opts.tol_residual:
        raise ConvergenceError(f"residual gate failed: continuity/J0 {rep.continuity_over_J0:.2e}")
    return _result(system, u, n, p, bias, info, prov, rep)


def sweep(device, contact: str, voltages, consts, models=None, step=0.05, options=None) -> list:
    """Bias sweep on one contact (others at 0 V), each point continued from the previous one.

    ``step`` caps the continuation step (V). Returns a list of BiasResult in the order of ``voltages``.
    """
    opts = options or DDOptions()
    opts = DDOptions(**{**opts.__dict__, "first_step": min(opts.first_step, step)})
    system, prov = build_system(device, consts, models)
    info = NewtonInfo()
    u, n, p = equilibrium_state(system)
    z = system.pack(u, n, p)
    z, _ = _solve_at(system, z, {}, opts, info)
    prev = {contact: 0.0}
    out = []
    for V in voltages:
        target = {contact: float(V)}
        info = NewtonInfo()
        z, (ufix, nfix, pfix) = _continue(system, z, prev, target, opts, info)
        u, n, p = system.unpack(z, ufix, nfix, pfix)
        rep = stop_report(system, u, n, p)
        if opts.check_residual and rep.continuity_over_J0 > opts.tol_residual:
            raise ConvergenceError(f"residual gate failed at {V} V: continuity/J0 {rep.continuity_over_J0:.2e}")
        out.append(_result(system, u, n, p, target, info, prov, rep))
        prev = target
    return out
