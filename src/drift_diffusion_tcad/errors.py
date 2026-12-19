"""Exception types shared by every module (T8 refusal tests raise these)."""


class DeviceError(Exception):
    """Base class for all package errors."""


class RefusalError(DeviceError, ValueError):
    """An input is outside the physical or validated range (negative dose, T above Si melting point, ...)."""


class ModeMismatchError(RefusalError):
    """A fixture or input carries a constants mode different from the run's (codata2022 vs devsim_parity)."""


class ProvenanceError(RefusalError):
    """A parameter set mixes values from different sources (e.g. Sze Nc/Nv/Eg with a locked n_i)."""


class ConvergenceError(DeviceError, RuntimeError):
    """Newton or Gummel did not reach the stopping gate."""
