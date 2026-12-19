"""drift-diffusion-tcad: silicon device solver (cm, V, s). Module map: INTERFACE.md (device build).

Top-level API (tcad-plan vol1 ch04 sec. Public API): ``get_constants``, ``solve_equilibrium``, ``solve_bias``,
``mos_cv``, ``read_structure``. Each is imported lazily so a missing optional module never breaks the others.
"""
__version__ = "0.1.0.dev0"

from .constants import get_constants  # noqa: E402,F401


def solve_equilibrium(device, consts, **opts):
    """1D equilibrium Poisson (poisson.equilibrium1d.solve_equilibrium_1d)."""
    from .poisson.equilibrium1d import solve_equilibrium_1d
    return solve_equilibrium_1d(device, consts, **opts)


def solve_bias(device, bias, consts, models=None, **opts):
    """1D drift-diffusion at one bias (dd.solve_bias_1d)."""
    from .dd import solve_bias_1d
    return solve_bias_1d(device, bias, consts, models=models, **opts)


def mos_cv(stack, sweep, consts, **opts):
    """Quasi-static MOS C-V (mos.quasi_static.mos_cv)."""
    from .mos.quasi_static import mos_cv as _mos_cv
    return _mos_cv(stack, sweep, consts, **opts)


def read_structure(path):
    """Read a structure.h5 + JSON sidecar (io.structure_reader.read_structure)."""
    from .io.structure_reader import read_structure as _read
    return _read(path)
