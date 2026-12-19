"""D8 small-signal AC (owner d8-cv): quasi-Fermi unknowns with running balances (research/1219/cv-report.md s2.4).

``ac_solve(bias_result, device, consts, models=None, freqs=...)`` -> ACResult (Y, C, G per contact pair);
``mos_ac_cv(stack, sweep, consts, freqs)`` -> gate C and G over V_G and f from the D5 equilibrium states;
``hf_capacitance(model, mode)`` -> 'lf' | 'brews' | 'frozen' Poisson linearisations at a dc state.
"""
from .mos_ac import MOSACResult, mos_ac_cv  # noqa: F401
from .small_signal import (  # noqa: F401
    ACResult,
    InterfaceTraps,
    SmallSignalModel,
    ac_solve,
    admittance,
    gate_charge_response,
    hf_capacitance,
    junction_capacitance,
    linearize,
)
from .steady import dc_state, equilibrium_state  # noqa: F401
