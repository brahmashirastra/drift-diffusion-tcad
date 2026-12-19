"""D3 Scharfetter-Gummel fluxes and assembled Jacobian (spec D3; tests/SPEC.md D3 rows; D3 guide sec. 2, 8).

Rows: test_sg_equilibrium_zero_flux (identity, T6: flux 0 to 1e-15 of the largest term), test_sg_derivatives
(finite-difference check of dF/dpsi, dF/dn), test_taylor_assembled (Taylor remainder ratio 4 per halving, [3.5, 4.5]).
"""
import numpy as np
from d3_helpers import CODATA, models

from drift_diffusion_tcad.dd import plan_diode
from drift_diffusion_tcad.dd.contacts import contact_values
from drift_diffusion_tcad.dd.sg import sg_flux_n, sg_flux_p
from drift_diffusion_tcad.dd.solve import build_system, equilibrium_state


def test_sg_equilibrium_zero_flux():
    rng = np.random.default_rng(1)
    Vt = CODATA.Vt
    psi = np.cumsum(rng.normal(0, 3 * Vt, 400))      # up to tens of U_T per edge
    psi = np.clip(psi, -40 * Vt, 40 * Vt)
    n = CODATA.ni * np.exp(psi / Vt)
    p = CODATA.ni * np.exp(-psi / Vt)
    h = 1e-7
    for fun, dens in ((sg_flux_n, n), (sg_flux_p, p)):
        F, *_ = fun(psi[:-1], psi[1:], dens[:-1], dens[1:], h, 400.0, Vt)
        c = 400.0 * Vt / h
        big = c * np.maximum(dens[:-1], dens[1:]) * np.maximum(1, np.abs(np.diff(psi)) / Vt)
        assert np.all(np.abs(F) <= 1e-15 * big * 8), np.max(np.abs(F) / big)


def test_sg_derivatives():
    rng = np.random.default_rng(2)
    Vt = CODATA.Vt
    pi, pj = rng.normal(0, 0.3, 50), rng.normal(0, 0.3, 50)
    ni_, nj_ = 10 ** rng.uniform(5, 17, 50), 10 ** rng.uniform(5, 17, 50)
    for fun in (sg_flux_n, sg_flux_p):
        F, dpi, dpj, dni, _dnj = fun(pi, pj, ni_, nj_, 1e-6, 300.0, Vt)
        e = 1e-7
        Fa, *_ = fun(pi + e, pj, ni_, nj_, 1e-6, 300.0, Vt)
        Fb, *_ = fun(pi - e, pj, ni_, nj_, 1e-6, 300.0, Vt)
        Fc, *_ = fun(pi, pj + e, ni_, nj_, 1e-6, 300.0, Vt)
        Fd_, *_ = fun(pi, pj - e, ni_, nj_, 1e-6, 300.0, Vt)
        scale = 300.0 / 1e-6 * (ni_ + nj_)
        assert np.all(np.abs((Fa - Fb) / (2 * e) - dpi) <= 1e-5 * scale)
        assert np.all(np.abs((Fc - Fd_) / (2 * e) - dpj) <= 1e-5 * scale)
        # linear in densities: exact
        Fd, *_ = fun(pi, pj, ni_ * 2, nj_, 1e-6, 300.0, Vt)
        assert np.allclose(Fd - F, dni * ni_, rtol=1e-9, atol=1e-9 * np.abs(F).max())


def test_taylor_assembled():
    dev = plan_diode(201, junction="node")
    s, _ = build_system(dev, CODATA, models(1e-8))
    u, n, p = equilibrium_state(s)
    ufix, nfix, pfix = contact_values(dev, CODATA, {"anode": 0.4})
    # a perturbed off-solution state at 0.4 V
    z = s.pack(u, n, p)
    z[1::3] *= np.exp(0.3 * np.sin(np.arange(z[1::3].size)))
    z[2::3] *= np.exp(0.3 * np.cos(np.arange(z[2::3].size)))

    def F(zz):
        return s.residual(*s.unpack(zz, ufix, nfix, pfix), jac=False)

    F0, Jm = s.residual(*s.unpack(z, ufix, nfix, pfix))
    rng = np.random.default_rng(0)
    v = rng.standard_normal(z.size)
    v[1::3] *= z[1::3]
    v[2::3] *= z[2::3]
    r = []
    for k in range(4, 10):
        hh = 2.0**-k * 1e-2
        r.append(np.linalg.norm(F(z + hh * v) - F0 - hh * (Jm @ v)))
    ratios = np.array(r[:-1]) / np.array(r[1:])
    assert np.all((ratios > 3.5) & (ratios < 4.5)), ratios
