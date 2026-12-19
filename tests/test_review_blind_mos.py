"""Reviewer blind MOS stacks (not in SPEC): package quasi-static LF C-V vs the exact semi-infinite Boltzmann charge
integral (tests/derivations/device.py mos_lf_exact, 50 digits), on stacks nobody tuned against: n-type 3e16 / 5 nm /
phi_ms -0.25 / Q_f 2e11; p-type 5e15 / 20 nm / -0.9 / 5e10; p-type 2e18 / 3 nm / +0.2. Both constants modes,
V_G -3..3 V. Measured (review round 6, d5-mos e5fc14e): max |dC/C_ox| 6.5e-6 .. 4.6e-5 (mesh-limited, finest stack),
max |d psi_s| 1.7e-5 V. Gate 2e-4 abs (SPEC LF class is 5e-4) and 1e-4 V.
"""
import numpy as np
import pytest
from derivations import device as dv

from drift_diffusion_tcad.constants import get_constants
from drift_diffusion_tcad.mos.analytic import MOSStack
from drift_diffusion_tcad.mos.quasi_static import mos_cv

STACKS = [dict(N_sub=3e16, sub_type="n", t_ox=5e-7, phi_ms=-0.25, Qf=2e11),
          dict(N_sub=5e15, sub_type="p", t_ox=20e-7, phi_ms=-0.9, Qf=5e10),
          dict(N_sub=2e18, sub_type="p", t_ox=3e-7, phi_ms=0.2, Qf=0.0)]


@pytest.mark.medium
@pytest.mark.parametrize("mode", ["codata2022", "devsim_parity"])
@pytest.mark.parametrize("k", range(3))
def test_review_blind_mos_lf(mode, k):
    st = STACKS[k]
    V = np.linspace(-3, 3, 13)
    r = mos_cv(MOSStack(t_body=1e-4 if st["N_sub"] > 1e16 else 4e-4, **st), V, get_constants(mode))
    ref = dv.mos_lf_exact(V, mode=mode, **st)
    sign = 1 if st["sub_type"] == "p" else -1
    assert np.max(np.abs(r.C_lf / r.C_ox - np.array([c for c, _ in ref]))) <= 2e-4
    assert np.max(np.abs(sign * np.asarray(r.psi_s) - np.array([p for _, p in ref]))) <= 1e-4
