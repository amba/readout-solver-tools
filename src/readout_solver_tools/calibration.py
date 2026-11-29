"""Ring-down amplitude calibration for two-segment pulses.

The pulse is a constant-amplitude drive of ``active_ns`` followed by a
zero-amplitude ring-down of ``idle_ns``.  Bisection locates the drive amplitude
for which the final population of the initially populated transmon level is a
requested value, by default 0.99.
"""

from __future__ import annotations

from dataclasses import dataclass

import warnings

import numpy as np

from .core import (
    Circuit,
    FixedStep,
    PulseSegment,
    _as_finite_float,
    simulate,
)


@dataclass(frozen=True)
class RingdownEvaluation:
    """One simulated amplitude probe used during calibration.

    ``populations[k]`` is the complete final population vector in the undriven
    eigenbasis.  ``step_ns`` is the actual uniform step used for this probe.
    """

    amplitude_mhz: float
    populations: np.ndarray
    peak_photons: float
    step_ns: float


@dataclass(frozen=True)
class RingdownAmplitudeResult:
    """Outcome of :func:`find_ringdown_amplitude`.

    ``amplitude_mhz`` is the returned drive amplitude and ``final_population``
    is the final population of ``initial_level`` at that amplitude.
    ``populations`` and ``peak_photons`` come from the same final simulation.
    ``bracket_mhz`` is the final amplitude bracket and ``evaluations`` records
    every probe, including the initial bounds and complete population vectors.

    ``converged`` refers only to the amplitude bracket: it is true when the
    bracket is no wider than the requested tolerance.
    ``step_check_population_change`` and ``step_check_converged`` are ``None``
    unless the optional halving check was requested.
    """

    amplitude_mhz: float
    final_population: float
    target_population: float
    initial_level: int
    populations: np.ndarray
    peak_photons: float
    bracket_mhz: tuple[float, float]
    iterations: int
    converged: bool
    step_ns: float
    evaluations: tuple[RingdownEvaluation, ...]
    step_check_population_change: float | None = None
    step_check_converged: bool | None = None
    step_check_evaluation: RingdownEvaluation | None = None


def _positive_finite(value: float, name: str) -> float:
    out = _as_finite_float(value, name)
    if out <= 0.0:
        raise ValueError(f"{name} must be positive")
    return out


def _positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be a positive integer")
    out = int(value)
    if out <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return out


def find_ringdown_amplitude(
    circuit: Circuit,
    *,
    lower_mhz: float,
    upper_mhz: float,
    active_ns: float,
    idle_ns: float,
    phase_rad: float = 0.0,
    initial: int = 0,
    target_population: float = 0.99,
    dt_ns: float = 0.02,
    amplitude_tol_mhz: float = 1e-3,
    max_iterations: int = 60,
    check_step: bool = False,
    step_population_tol: float = 1e-3,
    backend: str = "numba",
) -> RingdownAmplitudeResult:
    """Find the drive amplitude for a target final population.

    The pulse is

        [PulseSegment(amplitude, phase_rad, active_ns),
         PulseSegment(0, 0, idle_ns)]

    and every probe uses fixed-step accuracy with ``dt_ns`` as the maximum
    step.  The function bisects the amplitude until the bracket is no wider
    than ``amplitude_tol_mhz``.  If the supplied bracket already satisfies the
    tolerance, the lower bound is returned without a midpoint probe.

    The supplied bounds must bracket the target in the physical direction:
    the population at ``lower_mhz`` must be at least ``target_population`` and
    the population at ``upper_mhz`` at most ``target_population``.  Otherwise
    ``ValueError`` is raised.  This convention matches the usual decay of the
    initial-state population as the drive amplitude grows.  Because the final
    population is not guaranteed to be monotonic in amplitude, the returned
    value is a crossing inside the bracket, not necessarily the first or only
    one.

    Parameters
    ----------
    circuit
        Static transmon and resonator parameters.
    lower_mhz, upper_mhz
        Amplitude bracket in MHz, with ``lower_mhz < upper_mhz``.  Signed
        amplitudes are accepted.
    active_ns, idle_ns
        Durations of the driven segment and the zero-amplitude ring-down in
        nanoseconds.  Both must be positive.
    phase_rad
        Phase of the driven segment in radians.
    initial
        Zero-based transmon level whose final population is targeted.  It is
        also the initial state, so the default ``0`` targets the level that
        starts with population 1.
    target_population
        Requested final population of ``initial``; must lie strictly between
        0 and 1.
    dt_ns
        Maximum fixed step in nanoseconds for every probe.
    amplitude_tol_mhz
        Bisection stops once the amplitude bracket is at most this wide.
    max_iterations
        Safety cap on the number of bisection probes.  If the cap is reached
        before the bracket tolerance, a ``RuntimeWarning`` is issued and the
        result has ``converged = False``.
    check_step
        If true, rerun the returned amplitude with the actual uniform step
        halved and compare the initial-level population.  This is a single
        local check, not a full convergence claim.
    step_population_tol
        The population change from halving the step must stay below this
        value.  A larger or equal change issues a ``RuntimeWarning`` and sets
        ``step_check_converged = False``.  It is validated only when
        ``check_step`` is true.
    backend
        Propagation kernel passed to :func:`simulate` for every probe;
        ``"numba"`` (default) or ``"c"``.

    Returns
    -------
    RingdownAmplitudeResult
        The amplitude, final populations, bracket, probe history, and optional
        step-check outcome.
    """
    lower = _as_finite_float(lower_mhz, "lower_mhz")
    upper = _as_finite_float(upper_mhz, "upper_mhz")
    if not lower < upper:
        raise ValueError("lower_mhz must be less than upper_mhz")

    active = _positive_finite(active_ns, "active_ns")
    idle = _positive_finite(idle_ns, "idle_ns")
    phase = _as_finite_float(phase_rad, "phase_rad")
    target = _as_finite_float(target_population, "target_population")
    if not 0.0 < target < 1.0:
        raise ValueError("target_population must be between 0 and 1")
    dt = _positive_finite(dt_ns, "dt_ns")
    amplitude_tol = _positive_finite(amplitude_tol_mhz, "amplitude_tol_mhz")
    max_probes = _positive_int(max_iterations, "max_iterations")
    if not isinstance(check_step, (bool, np.bool_)):
        raise TypeError("check_step must be a bool")
    check_step = bool(check_step)
    step_tol = (
        _positive_finite(step_population_tol, "step_population_tol")
        if check_step
        else None
    )

    if isinstance(initial, bool) or not isinstance(initial, (int, np.integer)):
        raise TypeError("initial must be a non-negative integer level")
    level = int(initial)
    if level < 0:
        raise ValueError("initial must be a non-negative integer level")
    if level >= circuit.n_charge_states:
        raise ValueError("initial is outside the charge-basis level range")

    def segments_for(amplitude_mhz: float) -> tuple[PulseSegment, PulseSegment]:
        return (
            PulseSegment(amplitude_mhz, phase, active),
            PulseSegment(0.0, 0.0, idle),
        )

    evaluations: list[RingdownEvaluation] = []

    def evaluate(amplitude_mhz: float, solver):
        result = solver(
            circuit,
            segments_for(amplitude_mhz),
            FixedStep(dt),
            initial=level,
            collect_trace=False,
            backend=backend,
        )
        population = float(result.populations[level])
        evaluations.append(
            RingdownEvaluation(
                amplitude_mhz=float(amplitude_mhz),
                populations=np.array(result.populations, dtype=float),
                peak_photons=float(result.peak_photons),
                step_ns=float(result.final_step_cap_ns),
            )
        )
        return result, population

    lo_result, p_lo = evaluate(lower, simulate)
    _, p_hi = evaluate(upper, simulate)

    if p_lo < target:
        raise ValueError(
            "the population at lower_mhz is below target_population; the "
            "lower bound must give a population of at least the target"
        )
    if p_hi > target:
        raise ValueError(
            "the population at upper_mhz is above target_population; the "
            "upper bound must give a population of at most the target"
        )

    iterations = 0
    converged = False

    if upper - lower <= amplitude_tol:
        final_amplitude = lower
        final_result = lo_result
        final_population = p_lo
        converged = True
    else:
        stalled = False
        while iterations < max_probes:
            mid = 0.5 * (lower + upper)
            if mid == lower or mid == upper:
                # The bracket cannot shrink further at this floating-point
                # resolution.
                warnings.warn(
                    "ring-down amplitude bisection stalled at the floating-"
                    f"point resolution of the bracket near {lower:g} MHz",
                    RuntimeWarning,
                    stacklevel=2,
                )
                final_amplitude = lower
                final_result = lo_result
                final_population = p_lo
                stalled = True
                break

            mid_result, p_mid = evaluate(mid, simulate)
            iterations += 1
            final_amplitude = mid
            final_result = mid_result
            final_population = p_mid

            if p_mid >= target:
                lower = mid
                lo_result = mid_result
                p_lo = p_mid
            else:
                upper = mid

            if upper - lower <= amplitude_tol:
                converged = True
                break

        if not converged and not stalled:
            warnings.warn(
                "ring-down amplitude bisection reached max_iterations="
                f"{max_probes} before the amplitude bracket tolerance; "
                f"reporting the last probe at {final_amplitude:g} MHz with "
                f"P = {final_population:g}",
                RuntimeWarning,
                stacklevel=2,
            )

    step_change = None
    step_converged = None
    step_evaluation = None
    if check_step:
        half_step_ns = 0.5 * float(final_result.final_step_cap_ns)
        checked = simulate(
            circuit,
            segments_for(final_amplitude),
            FixedStep(half_step_ns),
            initial=level,
            collect_trace=False,
            backend=backend,
        )
        step_evaluation = RingdownEvaluation(
            amplitude_mhz=float(final_amplitude),
            populations=np.array(checked.populations, dtype=float),
            peak_photons=float(checked.peak_photons),
            step_ns=float(checked.final_step_cap_ns),
        )
        step_change = abs(
            float(checked.populations[level]) - final_population
        )
        step_converged = step_change < step_tol
        if not step_converged:
            warnings.warn(
                "halving the step changed the final population of level "
                f"{level} by {step_change:g}, not below step_population_tol="
                f"{step_tol:g}; the fixed-step result is not step-converged",
                RuntimeWarning,
                stacklevel=2,
            )

    return RingdownAmplitudeResult(
        amplitude_mhz=float(final_amplitude),
        final_population=float(final_population),
        target_population=float(target),
        initial_level=level,
        populations=final_result.populations,
        peak_photons=float(final_result.peak_photons),
        bracket_mhz=(float(lower), float(upper)),
        iterations=int(iterations),
        converged=bool(converged),
        step_ns=float(final_result.final_step_cap_ns),
        evaluations=tuple(evaluations),
        step_check_population_change=step_change,
        step_check_converged=step_converged,
        step_check_evaluation=step_evaluation,
    )
