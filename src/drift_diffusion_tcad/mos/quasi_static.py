"""Numerical 1D MOS capacitor: equilibrium Poisson across gate | SiO2 | Si | body, quasi-static LF and HF C-V
(D5; research/1219/guides/D5.md sec. 2, cv-report.md sec. 2.1-2.3).

At dc a MOS capacitor carries no current, so the state is equilibrium Poisson-Boltzmann with phi_n = phi_p = 0 (the
body Fermi level). Box method on a node-centred mesh; the Si/SiO2 interface is a node that gets h/2 of silicon and no
oxide carriers. Sheet charges (Q_f, interface traps) sit on the interface node; a mobile-ion sheet sits on the oxide
node at x_m from the gate.

Boundary conditions: body psi = psi_bulk = U_T asinh(C/2n_i); gate psi = V_G - phi_ms + psi_bulk (referee fix 1).

Capacitances come from exact linear responses at the converged state (no finite differences):
- ``lf``      quasi-static: majority, minority and traps all follow (full Jacobian);
- ``brews``   HF default (DEVICE-START-HERE sec. 4): majority follows; the minority carriers keep their total number
              and move with one common quasi-Fermi shift (Brews 1974; cv-report sec. 2.3), traps frozen;
- ``frozen``  HF with the minority density held at its dc value, traps frozen (regression model, D5 guide);
C = dQ_G/dV_G with Q_G = eps_ox (psi_0 - psi_1)/h_0 (field leaving the gate).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sps
import scipy.sparse.linalg as spla

from ..constants import Constants
from ..errors import ConvergenceError, RefusalError
from ..mesh.grid1d import Mesh1D
from .analytic import MOSStack, bulk_values, closed_forms
from .oxide_charge import trap_charge

HF_MODES = ("brews", "frozen")


def mos_mesh(stack: MOSStack, n_ox: int = 40, h_si0: float = 1e-9, n_si: int = 400) -> tuple[Mesh1D, int, int | None]:
    """Mesh for the stack: oxide uniform (n_ox cells, plus a node at the mobile-ion centroid if any), silicon geometric
    from h_si0 (cm; D5-16 asks <= 0.1 nm = 1e-8 cm, default 0.01 nm) to t_body with n_si nodes.
    Returns (mesh, interface node index, mobile-ion node index or None). x = 0 at the interface, gate at -t_ox."""
    if h_si0 > 1e-8:
        raise RefusalError("first silicon cell must be <= 0.1 nm (D5-16)")
    if n_ox < 1 or n_si < 10:
        raise RefusalError("mesh too coarse")
    xo = np.linspace(-stack.t_ox, 0.0, int(n_ox) + 1)
    k_m = None
    if stack.N_m:
        xm = -stack.t_ox + stack.x_m
        if np.min(np.abs(xo - xm)) > 1e-6 * stack.t_ox:
            xo = np.sort(np.append(xo, xm))
        k_m = int(np.argmin(np.abs(xo - xm)))
        xo[k_m] = xm
    xs = np.concatenate([[0.0], np.geomspace(h_si0, stack.t_body, int(n_si))])
    x = np.concatenate([xo[:-1], xs])
    mat = np.array(["SiO2"] * (len(xo) - 1) + ["Si"] * (len(xs) - 1), dtype=object)
    return Mesh1D(x, mat), len(xo) - 1, k_m


@dataclass
class CVResult:
    """C-V sweep. V gate voltages (V); C_lf, C_hf (F/cm^2; C_hf by ``hf_mode``); Q gate charge (C/cm^2);
    psi_s surface band bending from bulk (V); C_ox (F/cm^2); extra holds other HF definitions."""
    V: np.ndarray
    C_lf: np.ndarray
    C_hf: np.ndarray
    Q: np.ndarray
    psi_s: np.ndarray
    C_ox: float
    hf_mode: str
    provenance: dict
    extra: dict = field(default_factory=dict)


class MOSCapacitor1D:
    """Equilibrium MOS capacitor on a box-method mesh. Use ``solve(VG)`` then ``capacitance(mode)``."""

    def __init__(self, stack: MOSStack, consts: Constants, mesh: Mesh1D | None = None, iif: int | None = None,
                 k_m: int | None = None, **mesh_opts):
        if mesh is None:
            mesh, iif, k_m = mos_mesh(stack, **mesh_opts)
        elif iif is None:
            raise RefusalError("give the interface node index with a custom mesh")
        self.stack, self.c, self.mesh, self.iif, self.k_m = stack, consts, mesh, int(iif), k_m
        x = mesh.x
        if abs(x[self.iif]) > 1e-15 or mesh.material[self.iif - 1] != "SiO2" or mesh.material[self.iif] != "Si":
            raise RefusalError("interface node must sit at x = 0 between SiO2 and Si edges")
        self.h = mesh.h
        self.eps = np.where(mesh.material == "SiO2", consts.eps_ox_abs, consts.eps_si_abs)
        self.Vsi = mesh.vol_by_material("Si")
        self.N = mesh.n_nodes
        self.psib, self.n0, self.p0 = bulk_values(stack, consts)
        self.C = np.where(self.Vsi > 0, stack.net, 0.0)
        self.sheet = np.zeros(self.N)            # number per cm^2, fixed sheets
        self.sheet[self.iif] += stack.Qf
        if stack.N_m:
            self.sheet[k_m] += stack.N_m
        self.Cox = consts.eps_ox_abs / stack.t_ox
        self.minority_is_n = stack.sub_type == "p"
        self.phi_ms, self.Dit, self.t_ox = stack.phi_ms, stack.Dit, stack.t_ox
        self.psi = None
        self.VG = None
        self.iterations = 0

    # ---- residual and Jacobian on the interior unknowns (gate and body Dirichlet nodes eliminated) ----
    def gate_value(self, VG: float) -> float:
        """psi at the gate node: V_G - phi_ms + psi_bulk."""
        return VG - self.phi_ms + self.psib

    def _carriers(self, psi):
        Vt, ni = self.c.Vt, self.c.ni
        n = np.where(self.Vsi > 0, ni * np.exp(psi / Vt), 0.0)
        p = np.where(self.Vsi > 0, ni * np.exp(-psi / Vt), 0.0)
        return n, p

    def residual(self, psi):
        """Full-length residual (C/cm^2 per node), Dirichlet rows hold psi - value."""
        q = self.c.q
        n, p = self._carriers(psi)
        flux = self.eps * np.diff(psi) / self.h
        F = q * (p - n + self.C) * self.Vsi + q * self.sheet
        F[:-1] += flux
        F[1:] -= flux
        if self.Dit is not None:
            F[self.iif] += trap_charge(psi[self.iif], self.Dit, self.c)[0]
        F[0] = psi[0] - self.gate_value(self.VG)
        F[-1] = psi[-1] - self.psib
        return F

    def _bands(self, psi, minority=True, traps=True):
        """Tridiagonal Jacobian of the interior rows w.r.t. interior unknowns, as (upper, main, lower) bands of
        length N-2, plus the coupling of row 1 to the gate node (for the gate-voltage response)."""
        q, Vt = self.c.q, self.c.Vt
        n, p = self._carriers(psi)
        g = self.eps / self.h
        main = -(g[:-1] + g[1:])                     # rows 1..N-2
        maj, mino = (p, n) if self.minority_is_n else (n, p)
        d = maj + (mino if minority else 0.0)
        main = main - (q * d * self.Vsi / Vt)[1:-1]
        if traps and self.Dit is not None:
            main[self.iif - 1] += trap_charge(psi[self.iif], self.Dit, self.c)[1]
        off = g[1:-1]
        return off, main, off, g[0]

    def solve(self, VG: float, psi0=None, tol: float = 1e-13, max_iter: int = 100):
        """Newton with logarithmic damping on psi (DEVSIM log_damp); continues from the last solution."""
        VG = float(VG)
        if not math.isfinite(VG):
            raise RefusalError("V_G must be finite")
        self.VG = VG
        if psi0 is not None:
            psi = np.array(psi0, float)
        elif self.psi is not None:
            psi = self.psi.copy()
        else:
            psi = np.full(self.N, self.psib)
            psi[: self.iif + 1] = np.linspace(self.gate_value(VG), self.psib, self.iif + 1)
        psi[0] = self.gate_value(VG)
        psi[-1] = self.psib
        Vt = self.c.Vt
        for it in range(1, max_iter + 1):
            F = self.residual(psi)
            up, main, lo, _ = self._bands(psi)
            ab = np.zeros((3, self.N - 2))
            ab[0, 1:] = up
            ab[1] = main
            ab[2, :-1] = lo
            d = sla.solve_banded((1, 1), ab, -F[1:-1])
            d = np.sign(d) * Vt * np.log1p(np.abs(d) / Vt)
            psi[1:-1] += d
            if np.max(np.abs(d)) < tol:
                break
        else:
            raise ConvergenceError(f"MOS Poisson did not converge at V_G = {VG} V (last update {np.max(np.abs(d)):.2e} V)")
        self.psi, self.iterations = psi, it
        return psi

    # ---- outputs at the converged state ----
    @property
    def psi_s(self) -> float:
        """Surface band bending from the bulk (V)."""
        return float(self.psi[self.iif] - self.psib)

    @property
    def Q_gate(self) -> float:
        """Gate charge per area (C/cm^2) = eps_ox (psi_0 - psi_1)/h_0."""
        return float(self.eps[0] * (self.psi[0] - self.psi[1]) / self.h[0])

    def _bordered_solve(self, up, main, lo, g0, extra_col=None, extra_row=None, extra_diag=None):
        M = self.N - 2
        b = np.zeros(M)
        b[0] = -g0  # gate dpsi = 1 moves row 1 by g0
        if extra_col is None:
            ab = np.zeros((3, M))
            ab[0, 1:] = up
            ab[1] = main
            ab[2, :-1] = lo
            return sla.solve_banded((1, 1), ab, b)
        A = sps.diags([lo, main, up], [-1, 0, 1], format="csr")
        A = sps.bmat([[A, extra_col[:, None]], [extra_row[None, :], np.array([[extra_diag]])]], format="csr")
        b = np.append(b, 0.0)
        s = np.abs(A).max(axis=1).toarray().ravel()
        sol = spla.spsolve((sps.diags(1.0 / s) @ A).tocsc(), b / s)
        return sol[:M]

    def response(self, mode: str = "lf") -> np.ndarray:
        """d psi / d V_G at every node for ``mode`` in ("lf", "brews", "frozen")."""
        if self.psi is None:
            raise RefusalError("solve() first")
        q, Vt = self.c.q, self.c.Vt
        if mode == "lf":
            up, main, lo, g0 = self._bands(self.psi)
            d = self._bordered_solve(up, main, lo, g0)
        elif mode == "frozen":
            up, main, lo, g0 = self._bands(self.psi, minority=False, traps=False)
            d = self._bordered_solve(up, main, lo, g0)
        elif mode == "brews":
            up, main, lo, g0 = self._bands(self.psi, minority=True, traps=False)
            n, p = self._carriers(self.psi)
            mino = (n if self.minority_is_n else p)[1:-1]
            V = self.Vsi[1:-1]
            col = q * V * mino / Vt                        # Poisson rows: + q V mino s / U_T
            row = V * mino / Vt                            # sum V d(mino) = 0 (body node excluded)
            diag = -np.sum(row)
            d = self._bordered_solve(up, main, lo, g0, col, row, diag)
        else:
            raise RefusalError(f"unknown C-V mode {mode!r}; use 'lf', 'brews' or 'frozen'")
        out = np.zeros(self.N)
        out[0] = 1.0
        out[1:-1] = d
        return out

    def capacitance(self, mode: str = "lf") -> float:
        """dQ_G/dV_G (F/cm^2) for the mode."""
        d = self.response(mode)
        return float(self.eps[0] * (d[0] - d[1]) / self.h[0])

    def gauss_residual(self) -> float:
        """Q_G + total semiconductor, sheet and trap charge + body-contact flux (C/cm^2); 0 up to rounding."""
        q = self.c.q
        n, p = self._carriers(self.psi)
        Q = q * np.sum((p - n + self.C) * self.Vsi) + q * np.sum(self.sheet)
        if self.Dit is not None:
            Q += trap_charge(self.psi[self.iif], self.Dit, self.c)[0]
        body_flux = self.eps[-1] * (self.psi[-1] - self.psi[-2]) / self.h[-1]
        return float(self.Q_gate + Q - body_flux)


def capacitor_from_device(device, consts: Constants, gate: str | None = None, Dit=None) -> MOSCapacitor1D:
    """MOS capacitor on a structure.Device1D with any doping profile (e.g. from read_structure(...).to_device1d()):
    mesh with SiO2 edges from the gate node to the interface node at x = 0, a gate contact on node 0 (phi_ms), an
    ohmic body contact on the last node, Q_f = device.Qf (cm^-2) on the interface node, optional traps ``Dit``.
    psi_bulk is the body contact's neutral potential U_T asinh(C/2n_i); the minority carrier is set by the body's
    doping sign. Surface band bending psi_s is measured from that psi_bulk."""
    from ..constants import contact_densities, contact_potential

    mesh = device.mesh
    gates = [c for c in device.contacts if c.kind == "gate"]
    if gate is not None:
        gates = [c for c in gates if c.name == gate]
    if len(gates) != 1 or gates[0].node != 0:
        raise RefusalError("MOS C-V needs exactly one gate contact, on node 0")
    body = [c for c in device.contacts if c.kind == "ohmic"]
    if len(body) != 1 or body[0].node != mesh.n_nodes - 1:
        raise RefusalError("MOS C-V needs one ohmic body contact on the last node")
    if gates[0].phi_ms is None:
        raise RefusalError("gate contact needs phi_ms (V)")
    ox = np.flatnonzero(mesh.material == "SiO2")
    if ox.size == 0 or ox[0] != 0 or np.any(np.diff(ox) != 1):
        raise RefusalError("the oxide must be one block of SiO2 edges starting at the gate node")
    iif = int(ox[-1] + 1)
    Cb = float(device.net[-1])
    if Cb == 0.0:
        raise RefusalError("body doping is zero: no majority carrier to define the bulk")
    t_ox = float(mesh.x[iif] - mesh.x[0])
    stack = MOSStack(t_ox=t_ox, N_sub=abs(Cb), sub_type="p" if Cb < 0 else "n", phi_ms=float(gates[0].phi_ms),
                     Qf=float(device.Qf), Dit=Dit, t_body=float(mesh.x[-1] - mesh.x[iif]))
    dev = MOSCapacitor1D(stack, consts, mesh=mesh, iif=iif)
    dev.C = np.where(dev.Vsi > 0, device.net, 0.0)
    dev.psib = float(contact_potential(Cb, consts))
    n0, p0 = contact_densities(Cb, consts)
    dev.n0, dev.p0 = float(n0), float(p0)
    dev.device = device
    return dev


def mos_cv_device(device, sweep, consts: Constants, gate: str | None = None, Dit=None, hf_mode: str = "brews",
                  max_step: float = 0.1) -> CVResult:
    """Quasi-static C-V of a Device1D MOS structure (any doping profile); same outputs as ``mos_cv``."""
    if hf_mode not in HF_MODES:
        raise RefusalError(f"hf_mode must be one of {HF_MODES}")
    dev = capacitor_from_device(device, consts, gate, Dit)
    return _run_sweep(dev, sweep, consts, hf_mode, max_step, provenance_extra=getattr(device, "provenance", {}))


def threshold_voltage_device(device, consts: Constants, gate: str | None = None, Dit=None, tol: float = 1e-12) -> float:
    """V_G where psi_s = 2 phi_F of the body doping (sign mirrored for n-type body), Device1D version."""
    dev = capacitor_from_device(device, consts, gate, Dit)
    return _threshold(dev, consts, tol)


def _sweep_order(VGs, start):
    """Indices ordered outward from ``start`` in both directions (D5 guide: sweep from flat band)."""
    VGs = np.asarray(VGs, float)
    up = [i for i in np.argsort(VGs) if VGs[i] >= start]
    down = [i for i in np.argsort(VGs)[::-1] if VGs[i] < start]
    return up, down


def mos_cv(stack: MOSStack, sweep, consts: Constants, options: dict | None = None, **kw) -> CVResult:
    """Quasi-static C-V on the gate voltages ``sweep`` (V). options (dict or keywords): hf_mode ("brews" default |
    "frozen"), max_step (V, default 0.1; continuation step from flat band), mesh keywords (n_ox, h_si0, n_si),
    mesh/iif (custom mesh)."""
    opts = dict(options or {})
    opts.update(kw)
    hf_mode = opts.pop("hf_mode", "brews")
    if hf_mode not in HF_MODES:
        raise RefusalError(f"hf_mode must be one of {HF_MODES}")
    max_step = float(opts.pop("max_step", 0.1))
    dev = MOSCapacitor1D(stack, consts, **opts)
    return _run_sweep(dev, sweep, consts, hf_mode, max_step)


def _vfb_guess(dev) -> float:
    """Flat-band estimate phi_ms - q (Q_f + mobile ions at their centroid)/C_ox (exact for uniform doping)."""
    q = dev.c.q
    x = dev.mesh.x
    lever = (x - x[0]) / dev.t_ox
    return dev.phi_ms - q * float(np.sum(dev.sheet * np.clip(lever, 0.0, 1.0))) / dev.Cox


def _run_sweep(dev, sweep, consts, hf_mode, max_step, provenance_extra=None) -> CVResult:
    VGs = np.atleast_1d(np.asarray(sweep, float))
    VFB = _vfb_guess(dev)
    up, down = _sweep_order(VGs, VFB)
    res = {k: np.zeros(len(VGs)) for k in ("C_lf", "brews", "frozen", "Q", "psi_s")}
    for order in (up, down):
        dev.psi = None
        v_prev = VFB
        dev.solve(VFB)
        for i in order:
            v = VGs[i]
            nsub = max(1, math.ceil(abs(v - v_prev) / max_step))
            for vv in np.linspace(v_prev, v, nsub + 1)[1:]:
                dev.solve(vv)
            v_prev = v
            res["C_lf"][i] = dev.capacitance("lf")
            res["brews"][i] = dev.capacitance("brews")
            res["frozen"][i] = dev.capacitance("frozen")
            res["Q"][i] = dev.Q_gate
            res["psi_s"][i] = dev.psi_s
    prov = dict(consts.provenance())
    prov.update({"model": "equilibrium Poisson-Boltzmann MOS (D5)", "gate_bc": "psi = V_G - phi_ms + psi_bulk",
                 "hf_mode": hf_mode, "nodes": dev.N, "h_si0": float(dev.h[dev.iif]), "Qf": float(dev.sheet[dev.iif]),
                 "Dit": None if dev.Dit is None else dev.Dit.label})
    if provenance_extra:
        prov["structure"] = dict(provenance_extra)
    return CVResult(VGs, res["C_lf"], res[hf_mode], res["Q"], res["psi_s"], dev.Cox, hf_mode, prov,
                    extra={"C_hf_brews": res["brews"], "C_hf_frozen": res["frozen"]})


def threshold_voltage(stack: MOSStack, consts: Constants, tol: float = 1e-12, **mesh_opts) -> float:
    """Numerical V_T: the V_G where psi_s = 2 phi_F (sign mirrored for n-type), by Newton on V_G using the exact
    LF sensitivity d psi_s/d V_G."""
    return _threshold(MOSCapacitor1D(stack, consts, **mesh_opts), consts, tol)


def _threshold(dev, consts, tol) -> float:
    s = 1.0 if dev.minority_is_n else -1.0
    phiF = consts.Vt * math.log(abs(dev.C[-1]) / consts.ni)
    target = s * 2.0 * phiF
    v = _vfb_guess(dev)
    dev.solve(v)
    # first guess: delta-depletion V_T for the body doping
    q, es = consts.q, consts.eps_si_abs
    vt0 = v + s * (2 * phiF + math.sqrt(2 * es * q * abs(dev.C[-1]) * 2 * phiF) / dev.Cox)
    for vv in np.linspace(v, vt0, math.ceil(abs(vt0 - v) / 0.1) + 1)[1:]:
        dev.solve(vv)
    v = vt0
    for _ in range(50):
        r = dev.psi_s - target
        dv = -r / dev.response("lf")[dev.iif]
        dv = float(np.clip(dv, -0.2, 0.2))
        v += dv
        dev.solve(v)
        if abs(dv) < tol:
            break
    else:
        raise ConvergenceError("threshold search did not converge")
    return float(v)


def lf_minimum_numeric(stack: MOSStack, consts: Constants, **mesh_opts):
    """Minimum of the numerical LF curve: (C/C_ox, V_G). Golden-section search on V_G between V_FB and V_T."""
    dev = MOSCapacitor1D(stack, consts, **mesh_opts)
    cf = closed_forms(stack, consts)
    a, b = cf["V_FB"], cf["V_T"]
    dev.solve(a)

    def f(v):
        cur = dev.VG
        for vv in np.linspace(cur, v, math.ceil(abs(v - cur) / 0.1) + 1)[1:]:
            dev.solve(vv)
        return dev.capacitance("lf") / dev.Cox

    g = (math.sqrt(5) - 1) / 2
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = f(c), f(d)
    while b - a > 1e-7:
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - g * (b - a)
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + g * (b - a)
            fd = f(d)
    v = 0.5 * (a + b)
    return f(v), v
