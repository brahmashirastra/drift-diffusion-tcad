"""Stopping gates for the coupled drift-diffusion Newton (D3 guide P2-P3; research/1219/solver-report.md finding 3).

The plan's gate (iii) divides the change of face current by |J| and cannot pass (measured 1.6 at 0 V on converged
solutions). The replacement, used here: every continuity-row residual divided by J0/q, the largest single
one-sided Scharfetter-Gummel term on the mesh, must be <= 1e-12 (measured 1e-15 to 5e-15). The Poisson rows are
divided by their own largest term (eps U_T/q |Delta|/h or the charge term q C V).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

EPS = np.finfo(float).eps


@dataclass
class StopReport:
    continuity_over_J0: float   # max |continuity residual| / (J0/q), free nodes
    poisson_rel: float          # max |Poisson residual| / largest Poisson term, free nodes
    J0: float                   # A/cm^2, largest single SG term times q
    face_spread_over_J0: float  # max - min of the total face current, over J0 (C-18 floor diagnostic)

    def passed(self, tol_cont=1e-12, tol_poisson=1e-12) -> bool:
        return self.continuity_over_J0 <= tol_cont and self.poisson_rel <= tol_poisson


def stop_report(system, u, n, p) -> StopReport:
    ef = system.fluxes(u, n, p)
    FP, FN, FH, _R = system.node_residuals(u, n, p, ef)
    fr = system.free
    J0q = ef.largest_term(n, p)
    cont = max(np.abs(FN[fr]).max(), np.abs(FH[fr]).max()) / J0q if J0q > 0 else 0.0
    gd = np.abs(system.g * ef.d)
    pscale = max(gd.max(), np.abs(system.Cvol).max(), np.abs(n * system.vol).max(), np.abs(p * system.vol).max())
    prel = np.abs(FP[fr]).max() / pscale
    tot = ef.Fn + ef.Fp
    return StopReport(float(cont), float(prel), float(system.consts.q * J0q), float(np.ptp(tot) / J0q))
