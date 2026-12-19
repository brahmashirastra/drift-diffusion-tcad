"""D2: dose-keeping remap of doping onto the device grid (spec D2; SPEC.md rows test_remap_dose, test_remap_constant,
D2-15, class T6; guide research/1219/guides/D2.md pitfalls P5, P6; mesh-report sec. 6 and 7).

The producer's node values are control-volume averages, so its dual-cell sum equals its trapezoid dose; the remap
keeps that dose to round-off. Junction depth is checked separately (dose alone is not enough, mesh-report sec. 6).
"""
import numpy as np
import pytest

from drift_diffusion_tcad.errors import RefusalError
from drift_diffusion_tcad.mesh import remap as rm

RP, SG, DOSE = 1e-5, 3e-6, 1e14   # Gaussian B: R_p 0.1 um, sigma 0.03 um, 1e14 cm^-2


def gauss(x):
    return DOSE / (np.sqrt(2 * np.pi) * SG) * np.exp(-(x - RP) ** 2 / (2 * SG**2))


def target_grid():
    xt = np.sort(np.r_[np.linspace(0, 4e-5, 157), 1e-5 + np.sinh(np.linspace(-3, 3, 61)) * 1e-7])
    return np.unique(np.clip(xt, 0, 4e-5))


@pytest.mark.parametrize("hp", [2e-7, 1e-6, 3e-6])
def test_remap_dose(hp):
    """Gaussian dose on 2, 10, 30 nm producer meshes onto a 0.4 um graded target: dose before = after to 1e-12
    (measured 1.1e-16). The producer's trapezoid dose equals its dual-cell sum exactly (P5)."""
    xp = np.arange(0, 4e-5 + hp / 2, hp)
    cp = gauss(xp)
    trap = np.sum(0.5 * (cp[1:] + cp[:-1]) * np.diff(xp))
    cv = np.sum(cp * np.diff(rm.cv_edges(xp)))
    assert abs(trap / cv - 1) <= 1e-13
    ct, info = rm.remap_1d(cp, xp, target_grid())
    assert abs(info["dose_new"] / info["dose_old"] - 1) <= 1e-12
    assert abs(info["dose_old"] / cv - 1) <= 1e-15
    # the 4.3e-4 shortfall from 1e14 is the Gaussian tail cut at x = 0, not the remap
    assert abs(cv / DOSE - 1) < 1e-3


def test_remap_identity():
    x = np.linspace(0, 1, 11)
    v = np.random.default_rng(1).random(11)
    assert np.max(np.abs(rm.remap_1d(v, x, x)[0] - v)) <= 1e-15


def test_remap_constant():
    """Constant field coarse -> fine and fine -> coarse: exact (rows of the overlap matrix sum to 1)."""
    xc = np.linspace(0, 1, 11)
    xf = np.sort(np.r_[np.linspace(0, 1, 101), 0.123456])
    for a, b in ((xc, xf), (xf, xc)):
        out = rm.remap_1d(np.full(len(a), 3.7e17), a, b)[0]
        assert np.max(np.abs(out / 3.7e17 - 1)) <= 1e-15
    M = rm.overlap_matrix(xc, xf)
    assert np.max(np.abs(np.asarray(M.sum(axis=1)).ravel() - 1)) <= 1e-15


def test_overlap_matrix_equals_cumulative():
    xp = np.arange(0, 4e-5 + 1e-6 / 2, 1e-6)
    cp = gauss(xp)
    xt = target_grid()
    a = rm.remap_1d(cp, xp, xt)[0]
    b = rm.overlap_matrix(xp, xt) @ cp
    assert np.max(np.abs(a - b)) <= 1e-12 * cp.max()


def test_remap_edge_extension_recorded():
    """Beyond the producer's span the edge value is extended and the extension is recorded; 'refuse' refuses."""
    xp = np.linspace(0, 1e-5, 11)
    cp = np.full(11, 1e16)
    xt = np.linspace(-1e-6, 1.2e-5, 30)
    out, info = rm.remap_1d(cp, xp, xt)
    assert np.allclose(out, 1e16, rtol=1e-15)
    assert info["extended_cm"]["left"] > 0 and info["extended_cm"]["right"] > 0
    with pytest.raises(RefusalError):
        rm.remap_1d(cp, xp, xt, extend="refuse")


def test_remap_tensor_dose():
    """2D tensor remap C_new = My C Mx^T keeps the 2D dose to 1e-12 (mesh-report sec. 6)."""
    yp = np.linspace(0, 4e-5, 201)
    xp = np.linspace(-1e-4, 1e-4, 101)
    Cp = gauss(yp)[:, None] * (0.5 * (1 + np.tanh(xp / 2e-6)))[None, :] + 1e15
    yn = target_grid()
    xn = np.linspace(-1e-4, 1e-4, 37)
    Cn = rm.remap_tensor(Cp, yp, xp, yn, xn)
    wy, wx = np.diff(rm.cv_edges(yp)), np.diff(rm.cv_edges(xp))
    wyn, wxn = np.diff(rm.cv_edges(yn)), np.diff(rm.cv_edges(xn))
    d0 = wy @ Cp @ wx
    d1 = wyn @ Cn @ wxn
    assert abs(d1 / d0 - 1) <= 1e-12


def test_donors_acceptors_separate_and_xj():
    """Donors and acceptors are remapped separately and both kept (P6: mobility needs N_D + N_A); a refined grid
    keeps the junction within one local cell; a grid that loses a junction is refused. (The one-cell rule of
    mesh-report sec. 7 is loose: its 40 nm grid moved the junction 12.5 nm, inside one cell; refine first.)"""
    xp = np.linspace(0, 1e-4, 501)                        # 2 nm producer
    nd = 1e20 * np.exp(-(xp / 3e-6) ** 2)                # shallow donor implant
    na = np.full_like(xp, 1e16)
    xf = np.linspace(0, 1e-4, 401)                       # 2.5 nm device grid
    out = rm.remap_doping(xp, nd, na, xf)
    assert np.allclose(out.acceptors, 1e16, rtol=1e-14)
    assert np.allclose(out.total, out.donors + out.acceptors)
    assert abs(out.provenance["donors"]["dose_new"] / out.provenance["donors"]["dose_old"] - 1) <= 1e-12
    sh = out.provenance["junction"]["shift"]
    assert np.all(np.abs(sh) <= out.provenance["junction"]["local_cell"])
    # a thin n layer (4 nm, 4e16 in 1e16 p) vanishes on 20 nm cells: the junction count changes -> refused
    xq = np.linspace(0, 1e-4, 1001)
    ndq = np.where(np.abs(xq - 5e-6) <= 2e-7, 4e16, 0.0)
    rm.remap_doping(xq, ndq, np.full_like(xq, 1e16), np.linspace(0, 1e-4, 1001))
    with pytest.raises(RefusalError):
        rm.remap_doping(xq, ndq, np.full_like(xq, 1e16), np.linspace(0, 1e-4, 51))


def test_remap_conservative_interface_name():
    xp = np.linspace(0, 1, 21)
    v = np.sin(xp) + 2
    assert np.array_equal(rm.remap_conservative(xp, v, xp), rm.remap_1d(v, xp, xp)[0])
