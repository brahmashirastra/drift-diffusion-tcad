"""D6 integration: process structure file -> device -> solver (ch05 integration gate; SPEC D6 rows).

SPEC rows: test_integration_vbi_from_file (T2, medium in SPEC; fast here). Added: the handoff run's DEVSIM 2.13.0
diode built from the implant repo's real file diode_B30k (research/1219/handoff/devsim_diode_results.json, script
handoff/scripts/devsim_diode_from_file.py): DEVSIM parity physics (eps_Si 11.1, n_i 1e10, mu 400/200, tau 1e-5 s),
2 um device, file remapped to the device mesh. Our mesh is not DEVSIM's node set (same 2 nm spacing to 0.6 um, then
uniform instead of DEVSIM's grading), so the comparison is at quoted digits (T2), not T9a parity: the current
agrees to 2e-8 relative (measured), the 7 digits quoted below allow 3.5e-7. C_j is the handoff script's integrated
p-side charge (q CODATA as in that script) by central difference, dV = 0.01 V.
"""
import json
from pathlib import Path

import numpy as np
import pytest
from tolerance import assert_T2

from drift_diffusion_tcad.constants import get_constants
from drift_diffusion_tcad.dd.solve import solve_bias_1d
from drift_diffusion_tcad.io import read_structure, write_structure
from drift_diffusion_tcad.mesh.grid1d import Mesh1D

DATA = Path(__file__).parent / "data" / "handoff"
DEVSIM = json.loads((Path(__file__).parent / "data" / "handoff" / "devsim_diode_results.json").read_text())
Q_SCRIPT = 1.602176634e-19       # the handoff script's charge() uses CODATA q (devsim_diode_from_file.py line 77)


def _diode_device():
    s = read_structure(DATA / "diode_B30k")
    x = np.concatenate([np.arange(0, 0.6e-4 + 1e-12, 2e-7), 0.6e-4 + np.linspace(0, 1.4e-4, 300)[1:]])
    return s, s.to_device1d(Mesh1D(x))


def _pside_charge(res, dev, x_cut):
    st = res.state
    rho = st.p - st.n + dev.Nd - dev.Na
    m = dev.mesh.x < x_cut
    return Q_SCRIPT * float(np.sum((rho * dev.mesh.vol)[m]))


@pytest.mark.medium
def test_integration_diode_from_file_vs_devsim():
    s, dev = _diode_device()
    c = get_constants("devsim_parity")
    ref = DEVSIM["file (nominal)"]
    r0 = solve_bias_1d(dev, {"top": 0.0, "bottom": 0.0}, c)
    assert_T2(r0.state.psi[-1] - r0.state.psi[0], "0.865349")            # V, DEVSIM 0.8653487689
    k0 = np.nonzero(np.diff(np.sign(s.net_doping)))[0][0]
    xcut = s.x[k0]                                                       # file node before the sign change
    cap = []
    for v in (0.0, -2.0):
        qa = _pside_charge(solve_bias_1d(dev, {"top": v - 0.01, "bottom": 0.0}, c), dev, xcut)
        qb = _pside_charge(solve_bias_1d(dev, {"top": v + 0.01, "bottom": 0.0}, c), dev, xcut)
        cap.append(abs(qb - qa) / 0.02 * 1e9)
    assert_T2(cap[0], "30.90")                                           # nF/cm^2, DEVSIM 30.9036
    assert_T2(cap[1], "16.31")                                           # nF/cm^2, DEVSIM 16.3115
    r = solve_bias_1d(dev, {"top": 0.5, "bottom": 0.0}, c)
    assert_T2(r.current["top"], "1.410448e-2")                           # A/cm^2, DEVSIM 1.410447999e-2
    assert ref["I05_A_cm2"] == pytest.approx(1.410447998777485e-2, rel=1e-15)
    assert r.provenance["constants_mode"] == "devsim_parity"


def test_integration_vbi_from_file(tmp_path):
    """SPEC: abrupt junction written to structure.h5; V_bi 0.77384 V from the file's own doping (codata2022,
    U_T ln(N_A N_D / n_i^2), 1e16 / 1e17); provenance fields survive into the device."""
    x = np.linspace(0.0, 2.0, 2001)                                      # um; junction at 1 um, on a node
    b = np.where(x < 1.0, 1e16, 0.0)
    ph = np.where(x > 1.0, 1e17, 0.0)
    b[1000], ph[1000] = 0.5e16, 0.5e17                                   # junction node: cell average (D2 rule)
    write_structure(tmp_path / "abrupt", x, {"boron": b, "phosphorus": ph}, schema_version="1.2",
                    extra={"recipe": {"name": "abrupt-test", "sha256": "0" * 64}})
    s = read_structure(tmp_path / "abrupt")
    dev = s.to_device1d()
    c = get_constants("codata2022")
    r = solve_bias_1d(dev, {"top": 0.0, "bottom": 0.0}, c)
    assert_T2(r.state.psi[-1] - r.state.psi[0], "0.77384")
    assert dev.provenance["recipe"]["name"] == "abrupt-test"
    assert dev.provenance["structure_schema"] == "1.2"
    assert dev.dopant_n == "phosphorus" and dev.dopant_p == "boron"
