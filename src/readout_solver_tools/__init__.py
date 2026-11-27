"""Reference non-RWA transmon--resonator solver."""

from .core import (
    Basis,
    Circuit,
    Convergence,
    FixedStep,
    PulseSegment,
    SimulationResult,
    build_basis,
    simulate,
    validated_max_step_ns,
)
from .analytic import analytic_drive_only
from .reference import simulate_unsplit

__all__ = [
    "Basis",
    "Circuit",
    "Convergence",
    "FixedStep",
    "PulseSegment",
    "SimulationResult",
    "build_basis",
    "simulate",
    "validated_max_step_ns",
    "analytic_drive_only",
    "simulate_unsplit",
]

__version__ = "0.1.0"
