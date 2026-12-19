"""1D drift-diffusion (D3): Scharfetter-Gummel fluxes, coupled Newton, Gummel start, minority-flux terminal current."""
from .devices import plan_diode
from .models_local import ConstantMobility, Recombination
from .solve import DDOptions, solve_bias_1d, sweep

__all__ = ["solve_bias_1d", "sweep", "DDOptions", "plan_diode", "Recombination", "ConstantMobility"]
