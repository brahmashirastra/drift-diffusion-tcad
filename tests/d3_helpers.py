"""Shared builders for the D3 tests (plan diode, models, sweeps). Not a test module."""
from __future__ import annotations

import functools

import numpy as np

from drift_diffusion_tcad.constants import get_constants
from drift_diffusion_tcad.dd import ConstantMobility, Recombination, plan_diode, sweep

CODATA = get_constants("codata2022")
S1 = np.log(10.0) * CODATA.Vt * 1e3   # n = 1 slope, mV/dec (59.526 at 300 K, codata)


def models(tau):
    """(recombination, mobility) with constant mobility 400/200 and SRH tau (None = SRH off)."""
    return (Recombination(tau, tau), ConstantMobility(400.0, 200.0))


@functools.lru_cache(maxsize=None)
def iv(tau, length=4e-4, n_nodes=801, vmax=0.5, dv=0.01):
    """J(V) on a 0.01 V grid for the plan diode with a node at the junction (cell-averaged doping)."""
    k = np.arcsinh(length / 2 / (2e-8 * 400))
    dev = plan_diode(n_nodes, length=length, k=k, junction="node")
    V = np.round(np.arange(0.0, vmax + 1e-9, dv), 4)
    rs = sweep(dev, "anode", V, CODATA, models=models(tau), step=dv)
    return V, np.array([r.current["anode"] for r in rs])


def central_slope(V, J):
    """Local slope dV/dlog10(J) in mV/dec by centred difference over 2 dV (golden g3 *_slope.csv estimator)."""
    keep = J > 0
    V, J = V[keep], J[keep]
    sl = 1e3 * (V[2:] - V[:-2]) / (np.log10(J[2:]) - np.log10(J[:-2]))
    return V[1:-1], sl
