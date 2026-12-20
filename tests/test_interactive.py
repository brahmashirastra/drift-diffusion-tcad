"""The notebook and live-page plot functions (src/drift_diffusion_tcad/interactive.py): each returns a matplotlib
Figure at its defaults and at its slider extremes, its numbers are the package's numbers, a refused combination
returns a readable figure and not a traceback, and the module needs nothing beyond numpy, scipy and matplotlib."""
import subprocess
import sys
import time

import numpy as np
import pytest

from drift_diffusion_tcad import interactive as ix

pytest.importorskip("matplotlib")
from matplotlib.figure import Figure  # noqa: E402

from drift_diffusion_tcad.constants import get_constants  # noqa: E402
from drift_diffusion_tcad.dd import solve_bias_1d  # noqa: E402
from drift_diffusion_tcad.physics import mobility as mob  # noqa: E402

LOW = {
    "pn_diode": dict(na_cm3=1e14, nd_cm3=1e14, bias_v=-2.0, tau_s=1e-5, mobility="caughey_thomas"),
    "mos_capacitor": dict(t_ox_nm=50.0, n_sub_cm3=1e14, sub_type="n", vg_v=-5.0),
    "mobility_models": dict(carrier="p", dopant="arsenic", temperature_k=450.0, doping_cm3=1e14),
    "junction_capacitance": dict(na_cm3=1e14, nd_cm3=1e19, freq_hz=1.0),
    "drift_velocity": dict(carrier="p", temperature_k=250.0, doping_cm3=1e13, canali_set="eq2"),
}
HIGH = {
    "pn_diode": dict(na_cm3=1e19, nd_cm3=1e19, bias_v=0.9, tau_s=1e-9, mobility="klaassen"),
    "mos_capacitor": dict(t_ox_nm=2.0, n_sub_cm3=1e18, sub_type="p", vg_v=5.0),
    "mobility_models": dict(carrier="n", dopant="phosphorus", temperature_k=250.0, doping_cm3=1e20),
    "junction_capacitance": dict(na_cm3=1e19, nd_cm3=1e14, freq_hz=1e9),
    "drift_velocity": dict(carrier="n", temperature_k=430.0, doping_cm3=1e19, canali_set="tableI"),
}


def test_five_functions():
    assert ix.FUNCTIONS == ("pn_diode", "mos_capacitor", "mobility_models", "junction_capacitance", "drift_velocity")
    assert all(callable(getattr(ix, n)) for n in ix.FUNCTIONS)


@pytest.mark.parametrize("name", ix.FUNCTIONS)
def test_returns_figure_at_defaults(name):
    fig = getattr(ix, name)()
    assert isinstance(fig, Figure) and fig.axes
    assert not hasattr(fig, "refusal"), getattr(fig, "refusal", "")


@pytest.mark.parametrize("name", ix.FUNCTIONS)
@pytest.mark.parametrize("extreme", [LOW, HIGH], ids=["low", "high"])
def test_returns_figure_at_slider_extremes(name, extreme):
    fig = getattr(ix, name)(**extreme[name])
    assert isinstance(fig, Figure) and fig.axes
    assert not hasattr(fig, "refusal"), getattr(fig, "refusal", "")


@pytest.mark.parametrize("name", ix.FUNCTIONS)
def test_arguments_are_keyword_only(name):
    with pytest.raises(TypeError):
        getattr(ix, name)(1e16)


@pytest.mark.parametrize("name", ix.FUNCTIONS)
def test_each_call_is_fast(name):
    t0 = time.perf_counter()
    getattr(ix, name)()
    assert time.perf_counter() - t0 < 3.0


@pytest.mark.parametrize("call", [
    lambda: ix.drift_velocity(temperature_k=350.0, canali_set="tableI"),   # Table I has rows at 300/370/430 K only
    lambda: ix.pn_diode(na_cm3=1e25),                                       # outside the panel range
    lambda: ix.pn_diode(bias_v=5.0),
    lambda: ix.pn_diode(mobility="nonsense"),
    lambda: ix.mos_capacitor(sub_type="x"),
    lambda: ix.mos_capacitor(t_ox_nm=-1.0),
    lambda: ix.mobility_models(carrier="q"),
    lambda: ix.junction_capacitance(freq_hz=float("nan")),
    lambda: ix.drift_velocity(temperature_k=2000.0),
])
def test_refusals_become_figures(call):
    fig = call()
    assert isinstance(fig, Figure) and "Refused" in fig.axes[0].texts[0].get_text()
    assert fig.refusal


def test_diode_current_is_the_solver_current():
    c = get_constants("codata2022")
    fig = ix.pn_diode(bias_v=0.4)
    k = int(np.argmin(np.abs(fig.data["V"] - 0.4)))
    assert abs(fig.data["V"][k] - 0.4) < 1e-9
    # same device, same models, direct solve at one bias (continuation from 0 V in 0.1 V steps)
    from drift_diffusion_tcad.dd.devices import plan_diode
    dev = plan_diode(ix.DIODE_NODES, NA=1e16, ND=1e17, length=fig.data["length_cm"], k=ix._diode_k(
        fig.data["length_cm"], ix.DIODE_NODES, 1e16, 1e17, c), junction="node")
    r = solve_bias_1d(dev, {"anode": 0.4}, c, models=ix._diode_model("constant", 1e-8))
    assert fig.data["J"][k] == pytest.approx(r.current["anode"], rel=1e-6)


def test_diode_built_in_voltage_is_the_equilibrium_value():
    c = get_constants("codata2022")
    fig = ix.pn_diode(bias_v=0.0)
    expected = c.Vt * np.log(1e16 * 1e17 / c.ni ** 2)
    assert fig.data["vbi"] == pytest.approx(expected, rel=1e-12)
    psi = fig.data["psi"]
    assert psi[-1] - psi[0] == pytest.approx(expected, abs=2e-3)      # potential drop across the device


def test_mos_threshold_and_minimum_are_the_closed_forms():
    fig = ix.mos_capacitor()
    cf = fig.data["closed_forms"]
    assert cf["V_T"] == pytest.approx(1.3150, abs=5e-4)               # README quick start: V_T 1.3151 V (numerical)
    assert fig.data["C_ox"] * 1e6 == pytest.approx(0.3453, abs=5e-4)  # uF/cm^2
    assert fig.data["regime"] == "weak inversion"                     # V_G = 1 V sits below V_T for the default stack


def test_mobility_models_are_drawn_only_where_the_package_allows_them():
    fig = ix.mobility_models(temperature_k=400.0)
    assert any("300 K fits" in n for n in fig.notes)
    labels = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
    assert "Masetti 1983" not in labels and "Klaassen 1992" in labels
    with pytest.raises(Exception, match="300 K fit"):
        mob.masetti(1e17, "n", "phosphorus", 400.0)


def test_mott_schottky_line_gives_back_the_doping():
    fig = ix.junction_capacitance()
    assert fig.data["N_fit"] == pytest.approx(fig.data["N_exact"], rel=0.01)


def test_drift_velocity_saturates_at_the_set_value():
    fig = ix.drift_velocity()
    assert fig.data["v"][-1] == pytest.approx(fig.data["v_sat"], rel=0.05)
    assert fig.data["mu"][0] == pytest.approx(fig.data["mu_low"], rel=2e-2)   # 100 V/cm: x = mu_L E / v_s is 0.014


def test_style_is_paperstyle_without_latex():
    import matplotlib

    from drift_diffusion_tcad import paperstyle
    ix.drift_velocity()
    assert ix.BLUE == paperstyle.PALETTE[0]
    assert matplotlib.rcParams["mathtext.fontset"] == "cm" and not matplotlib.rcParams["text.usetex"]
    assert matplotlib.rcParams["xtick.direction"] == "in" and not matplotlib.rcParams["axes.grid"]


def test_functions_do_not_open_pyplot_figures():
    import matplotlib.pyplot as plt
    before = set(plt.get_fignums())
    for name in ix.FUNCTIONS:
        getattr(ix, name)()
    assert set(plt.get_fignums()) == before


def test_import_does_not_load_matplotlib():
    code = "import sys, drift_diffusion_tcad.interactive; print('matplotlib' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


def test_runs_without_h5py_streamlit_pint_or_yaml():
    """Pyodide has numpy, scipy and matplotlib only: block everything else and draw all five panels."""
    code = (
        "import sys\n"
        "for m in ('h5py', 'streamlit', 'pint', 'yaml', 'sympy', 'mpmath', 'ipywidgets'):\n"
        "    sys.modules[m] = None\n"
        "from drift_diffusion_tcad import interactive as ix\n"
        "for n in ix.FUNCTIONS:\n"
        "    f = getattr(ix, n)()\n"
        "    assert not hasattr(f, 'refusal'), (n, f.refusal)\n"
        "print('ok')\n")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0 and out.stdout.strip() == "ok", out.stderr[-800:]
