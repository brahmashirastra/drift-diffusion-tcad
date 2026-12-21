"""Insulating / symmetry edge (spec D3 contacts row test_symmetry_edge; contacts-report.md sec. 3.5).

A device end with no contact has zero carrier flux and zero normal field, which the box method gives with no
extra code. Test: an n+ n n+ device (1e18 / 1e15) mirrored about its centre, both contacts at the same bias, with a
uniform generation rate G in the n region (holes generated there flow to both contacts: far from equilibrium, no
floating region), against its left half with the centre as an insulating edge. Node values on the half must equal the full device's (T6);
the full device's centre face carries zero current by symmetry; the one-contact half carries zero terminal current.
"""
import numpy as np
import pytest

from drift_diffusion_tcad.constants import get_constants
from drift_diffusion_tcad.dd import constant_models, solve_bias_1d
from drift_diffusion_tcad.dd.contacts import contact_values
from drift_diffusion_tcad.dd.newton import NewtonInfo, newton_solve
from drift_diffusion_tcad.dd.solve import build_system, equilibrium_state
from drift_diffusion_tcad.dd.stopping import stop_report
from drift_diffusion_tcad.mesh.grid1d import Mesh1D
from drift_diffusion_tcad.structure import Contact, Device1D

C = get_constants("codata2022")
XJ, HALF = 0.5e-4, 1.5e-4
G = 1e20  # cm^-3 s^-1 in the n region


def _half_nodes(n=301):
    s = np.linspace(0.0, 1.0, n)
    return HALF * (s + 0.15 * np.sin(np.pi * s) * (1 - s))   # graded, strictly increasing


def _doping(x):
    xm = np.minimum(x, 2 * HALF - x)          # mirror coordinate
    return np.where(xm < XJ, 1e18, 1e15), np.zeros_like(x)


def _solve(x, contacts, V):
    Nd, Na = _doping(x)
    dev = Device1D(Mesh1D(x), Nd, Na, contacts)
    s, _ = build_system(dev, C, constant_models(1e-6))
    gen = np.where(Nd < 1e17, G, 0.0)
    u, n, p = equilibrium_state(s)
    z = s.pack(u, n, p)
    bias = {c.name: V for c in contacts}
    fix = contact_values(dev, C, bias, system=s)
    for frac in 10.0 ** np.arange(-6, 0.5, 1.0):   # ramp the generation in by decades
        s.source = (np.zeros_like(x), -frac * gen, -frac * gen)
        z, _ = newton_solve(s, z, *fix, tol=1e-12, info=NewtonInfo())
    return s, s.unpack(z, *fix)


@pytest.mark.parametrize("V", [0.0, 0.2])
def test_symmetry_edge(V):
    xh = _half_nodes()
    xf = np.r_[xh, 2 * HALF - xh[-2::-1]]
    _sf, (uf, nf, pf) = _solve(xf, [Contact("a", 0), Contact("b", len(xf) - 1)], V)
    _sh, (uh, nh, ph) = _solve(xh, [Contact("a", 0)], V)
    k = len(xh)
    assert np.max(np.abs(uf[:k] - uh)) <= 1e-10
    assert np.max(np.abs(nf[:k] / nh - 1)) <= 1e-10
    assert np.max(np.abs(pf[:k] / ph - 1)) <= 1e-10
    # mirror: full device symmetric node by node
    assert np.max(np.abs(uf - uf[::-1])) <= 1e-10
    # generation is far from equilibrium: holes in the n region far above n_i^2/N_D
    assert ph[-1] > 1e3 * C.ni**2 / 1e15


def test_one_contact_equilibrium_current_zero():
    xh = _half_nodes()
    Nd, Na = _doping(xh)
    dev = Device1D(Mesh1D(xh), Nd, Na, [Contact("a", 0)])
    r = solve_bias_1d(dev, {"a": 0.3}, C, models=constant_models(1e-6))
    # The exact current is zero. With one contact it is read from the contact-edge electron flux, a majority flux
    # here, so the attainable floor is the round-off of the largest flux term J0, not the 1e-18 A/cm2 of the
    # minority form. Bound: 100 eps * J0, the floor spec D3 sets for majority-flux sums (test_zero_bias_floor);
    # DD-27. Measured: 1e-27 A/cm2 on AVX-512 machines, 2.9e-10 A/cm2 = 1.0e-16 J0 on GitHub's runners.
    s, _ = build_system(dev, C, constant_models(1e-6))
    j0 = stop_report(s, r.state.psi / s.Vt, r.state.n, r.state.p).J0
    assert abs(r.current["a"]) <= 100 * np.finfo(float).eps * j0
    assert np.max(np.abs(np.diff(r.state.psi[1:] - r.state.psi[1]))) < 1.0   # finite, solved
