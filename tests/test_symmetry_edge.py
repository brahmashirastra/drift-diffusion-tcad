"""Insulating / symmetry edge (contacts-report sec. 3.5; SPEC "Added from the contacts" row test_symmetry_edge, T6).

A finite-volume insulating edge needs no code: the missing face contributes nothing (zero flux, zero normal D).
Test: an n+ / p device with its contact at x = 0 and an insulating end at x = L equals, node for node, the left half
of the same device mirrored about x = L with ohmic contacts at both ends. Equilibrium Poisson now (D2); the
drift-diffusion form waits for a one-contact DD solve (main's DDSystem1D refuses fewer than two contacts, a stated
refusal). Measured on main d3ec764: max |psi_half - psi_full| = 0.0 V, mirror asymmetry 2.3e-15 V.
"""
import numpy as np

from drift_diffusion_tcad.constants import get_constants
from drift_diffusion_tcad.mesh.grid1d import Mesh1D
from drift_diffusion_tcad.poisson.equilibrium1d import solve_equilibrium_1d
from drift_diffusion_tcad.structure import Contact, Device1D


def _devices(n=401, L=2e-4):
    xh = np.linspace(0.0, L, n)
    nd_h = np.where(xh < 0.5e-4, 1e18, 0.0)
    na_h = np.full(n, 1e16)
    xf = np.r_[xh, 2 * L - xh[-2::-1]]
    half = Device1D(Mesh1D(xh), nd_h, na_h, [Contact("a", 0)])
    full = Device1D(Mesh1D(xf), np.r_[nd_h, nd_h[-2::-1]], np.r_[na_h, na_h[-2::-1]],
                    [Contact("a", 0), Contact("b", len(xf) - 1)])
    return half, full


def test_symmetry_edge():
    c = get_constants("codata2022")
    half, full = _devices()
    rh, rf = solve_equilibrium_1d(half, c), solve_equilibrium_1d(full, c)
    n = half.mesh.n_nodes
    scale = np.max(np.abs(rf.state.psi))
    assert np.max(np.abs(rh.state.psi - rf.state.psi[:n])) <= 1e-10 * scale          # T6
    assert np.max(np.abs(rf.state.psi - rf.state.psi[::-1])) <= 1e-10 * scale        # mirror symmetry itself
    assert np.allclose(rh.state.n, rf.state.n[:n], rtol=1e-10, atol=0)
    assert np.allclose(rh.state.p, rf.state.p[:n], rtol=1e-10, atol=0)
