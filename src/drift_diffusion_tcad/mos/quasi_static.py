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
        self.psi = None
        self.VG = None
        self.iterations = 0

    # ---- residual and Jacobian on the interior unknowns (gate and body Dirichlet nodes eliminated) ----
    def gate_value(self, VG: float) -> float:
        """psi at the gate node: V_G - phi_ms + psi_bulk."""
        return VG - self.stack.phi_ms + self.psib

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
        if self.stack.Dit is not None:
            F[self.iif] += trap_charge(psi[self.iif], self.stack.Dit, self.c)[0]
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
        if traps and self.stack.Dit is not None:
            main[self.iif - 1] += trap_charge(psi[self.iif], self.stack.Dit, self.c)[1]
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
        if self.stack.Dit is not None:
            Q += trap_charge(self.psi[self.iif], self.stack.Dit, self.c)[0]
        body_flux = self.eps[-1] * (self.psi[-1] - self.psi[-2]) / self.h[-1]
        return float(self.Q_gate + Q - body_flux)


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
    VGs = np.atleast_1d(np.asarray(sweep, float))
    VFB = closed_forms(stack, consts)["V_FB"]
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
                     "hf_mode": hf_mode, "nodes": dev.N, "h_si0": float(dev.h[dev.iif]), "Qf": stack.Qf,
                     "Dit": None if stack.Dit is None else stack.Dit.label})
    return CVResult(VGs, res["C_lf"], res[hf_mode], res["Q"], res["psi_s"], dev.Cox, hf_mode, prov,
                    extra={"C_hf_brews": res["brews"], "C_hf_frozen": res["frozen"]})


def threshold_voltage(stack: MOSStack, consts: Constants, tol: float = 1e-12, **mesh_opts) -> float:
    """Numerical V_T: the V_G where psi_s = 2 phi_F (sign mirrored for n-type), by Newton on V_G using the exact
    LF sensitivity d psi_s/d V_G."""
    dev = MOSCapacitor1D(stack, consts, **mesh_opts)
    cf = closed_forms(stack, consts)
    s = 1.0 if stack.sub_type == "p" else -1.0
    target = s * 2.0 * cf["phi_F"]
    v = cf["V_FB"]
    dev.solve(v)
    vt0 = cf["V_T"]
    for vv in np.linspace(v, vt0, math.ceil(abs(vt0 - v) / 0.1) + 1)[1:]:
        dev.solve(vv)
    v = vt0
    for _ in range(50):
        r = dev.psi_s - target
        dps = dev.response("lf")[dev.iif]
        dv = -r / dps
        v += dv
        dev.solve(v)
        if abs(dv) < tol:
            break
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
