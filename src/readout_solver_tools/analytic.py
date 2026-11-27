"""Analytic driven-cavity checks for the g = 0 limit."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from .core import Circuit, PulseSegment, _coerce_segments, _TWO_PI_MHZ_TO_RAD_PER_NS


def analytic_drive_only(
    circuit: Circuit,
    segments: Sequence[PulseSegment] | Sequence[Sequence[float]],
    times_ns: np.ndarray | Sequence[float],
    *,
    initial_alpha: complex = 0.0j,
) -> np.ndarray:
    """Exact rotating-frame cavity field for ``g = 0``.

    The piecewise-constant drive is propagated with the closed-form solution of

        alpha_dot = -(i Delta + kappa/2) alpha
                    + epsilon cos(omega_d t + phi) exp(i omega_d t).

    This helper is intentionally independent of the split propagator.
    """
    segs = _coerce_segments(segments)
    knots = np.asarray([0.0] + list(np.cumsum([s.duration_ns for s in segs])), dtype=float)
    t_eval = np.asarray(times_ns, dtype=float)
    if np.any(t_eval < -1.0e-12) or np.any(t_eval > knots[-1] + 1.0e-12):
        raise ValueError("times_ns must lie inside the pulse")

    omega_d = circuit.omega_d
    capital_g = 1j * circuit.delta + 0.5 * circuit.kappa
    scale = _TWO_PI_MHZ_TO_RAD_PER_NS

    original_shape = np.shape(t_eval)
    flat_times = np.atleast_1d(t_eval).reshape(-1)
    out = np.empty(flat_times.shape, dtype=complex)
    for idx, t_target in enumerate(flat_times):
        t_now = 0.0
        alpha = complex(initial_alpha)
        for seg, t1 in zip(segs, knots[1:]):
            if t_target <= t1 + 1.0e-15:
                tau = max(0.0, float(t_target) - t_now)
                out[idx] = _advance_segment(
                    alpha, seg, tau, t_now, capital_g, omega_d, scale
                )
                break
            alpha = _advance_segment(
                alpha, seg, float(t1 - t_now), t_now, capital_g, omega_d, scale
            )
            t_now = float(t1)
        else:
            out[idx] = alpha
    return out.reshape(original_shape)


def _advance_segment(
    alpha0: complex,
    seg: PulseSegment,
    tau: float,
    t0: float,
    capital_g: complex,
    omega_d: float,
    scale: float,
) -> complex:
    if tau <= 0.0:
        return alpha0
    eps = seg.amplitude_mhz * scale
    # F(t) = eps cos(omega_d t + phi) exp(i omega_d t)
    #      = C0 + C2 exp(2 i omega_d t)
    c0 = 0.5 * eps * np.exp(-1j * seg.phase_rad)
    c2 = 0.5 * eps * np.exp(1j * seg.phase_rad)
    if abs(omega_d) < 1.0e-14:
        # Both drive terms coalesce into one constant forcing.
        c0 = c0 + c2
        c2 = 0.0

    z = capital_g * tau
    if abs(z) < 1.0e-8:
        one_minus_over_g = tau * (
            1.0 + z * (-0.5 + z * (1.0 / 6.0 + z * (-1.0 / 24.0)))
        )
    else:
        one_minus_over_g = -np.expm1(-z) / capital_g

    decay = np.exp(-z)
    alpha = decay * alpha0 + c0 * one_minus_over_g

    if abs(c2) > 1.0e-300:
        a = 2j * omega_d
        denom = capital_g + a
        if abs(denom * tau) < 1.0e-8:
            rotating_factor = decay * tau * (
                1.0 + denom * tau * (0.5 + denom * tau / 6.0)
            )
        else:
            rotating_factor = decay * np.expm1(denom * tau) / denom
        alpha += c2 * np.exp(a * t0) * rotating_factor
    return alpha
