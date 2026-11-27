"""Independent unsplit reference integrator used by the validation tests."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, Union

import math

import numpy as np
from scipy.integrate import solve_ivp

from .core import (
    Basis,
    Circuit,
    PulseSegment,
    _coerce_segments,
    _prepare_initial,
    _TWO_PI_MHZ_TO_RAD_PER_NS,
    build_basis,
)


@dataclass
class UnsplitResult:
    populations: np.ndarray
    peak_photons: float
    peak_abs_alpha: float
    final_alpha: complex
    basis: Basis
    times_ns: np.ndarray | None = None
    alpha: np.ndarray | None = None
    final_charge_state: np.ndarray | None = None


def simulate_unsplit(
    circuit: Circuit,
    segments: Sequence[PulseSegment] | Sequence[Sequence[float]],
    initial: Union[int, np.integer, Sequence[complex], np.ndarray] = 0,
    *,
    rtol: float = 1.0e-11,
    atol: float = 1.0e-13,
    max_step_ns: float | None = None,
    peak_samples_per_period: int = 64,
    collect_trace: bool = False,
) -> UnsplitResult:
    """Integrate the full non-RWA equations without Strang splitting.

    This is a slow validation reference, not the production splitter.  The
    state is ``[psi (charge basis), alpha (rotating frame)]``.
    """
    segs = _coerce_segments(segments)
    basis = build_basis(circuit)
    _, psi0 = _prepare_initial(basis, initial)

    knots = np.asarray([0.0] + list(np.cumsum([s.duration_ns for s in segs])), dtype=float)
    duration = float(knots[-1])
    scale = _TWO_PI_MHZ_TO_RAD_PER_NS
    amps = np.asarray([s.amplitude_mhz * scale for s in segs], dtype=float)
    phases = np.asarray([s.phase_rad for s in segs], dtype=float)

    charges = basis.charges
    q_diag = charges - circuit.N_g
    dim = basis.energies.size
    h0 = np.diag(4.0 * circuit.E_C * q_diag**2)
    off = -0.5 * circuit.E_J * np.ones(dim - 1)
    idx = np.arange(dim - 1)
    h0[idx, idx + 1] = off
    h0[idx + 1, idx] = off
    v_coupling = np.diag(q_diag)

    def forcing(t: float) -> float:
        k = int(np.searchsorted(knots, t, side="right") - 1)
        k = min(max(k, 0), len(segs) - 1)
        return amps[k] * math.cos(circuit.omega_d * t + phases[k])

    def rhs(t: float, state: np.ndarray) -> np.ndarray:
        psi = state[:dim]
        alpha = state[dim]
        q = float(np.real(np.vdot(psi, q_diag * psi)))
        h_eff = (
            h0
            + 2.0
            * circuit.g
            * np.imag(alpha * np.exp(-1j * circuit.omega_d * t))
            * v_coupling
        )
        dpsi = -1j * (h_eff @ psi)
        dalpha = (
            -(1j * circuit.delta + 0.5 * circuit.kappa) * alpha
            + forcing(t) * np.exp(1j * circuit.omega_d * t)
            + circuit.g * q * np.exp(1j * circuit.omega_d * t)
        )
        return np.concatenate((dpsi, np.asarray([dalpha], dtype=complex)))

    y0 = np.concatenate((psi0, np.asarray([0.0 + 0.0j], dtype=complex)))

    if max_step_ns is None:
        if abs(circuit.omega_d) > 0.0:
            carrier_period = 2.0 * math.pi / abs(circuit.omega_d)
            max_step_ns = carrier_period / 32.0
        else:
            max_step_ns = duration / 1000.0

    sol = solve_ivp(
        rhs,
        (0.0, duration),
        y0,
        method="DOP853",
        rtol=rtol,
        atol=atol,
        max_step=float(max_step_ns),
        dense_output=True,
    )
    if not sol.success:
        raise RuntimeError(f"unsplit reference integration failed: {sol.message}")

    # Peak sampling independent of the production solver.
    if abs(circuit.omega_d) > 0.0:
        period = math.pi / abs(circuit.omega_d)  # |alpha|^2 period of the 2*w term
    else:
        period = duration / 1000.0
    spacing = period / max(1, int(peak_samples_per_period))
    n_peak = max(2, int(math.ceil(duration / spacing)))
    t_peak = np.unique(
        np.concatenate((knots, np.linspace(0.0, duration, n_peak + 1)))
    )
    peak = 0.0
    chunk = 20000
    for start in range(0, t_peak.size, chunk):
        y_chunk = sol.sol(t_peak[start : start + chunk])
        peak = max(peak, float(np.max(np.abs(y_chunk[dim, :]) ** 2)))

    y_end = sol.sol(duration) if duration > 0.0 else y0
    psi_end = y_end[:dim]
    alpha_end = complex(y_end[dim])
    populations = np.abs(basis.eigenvectors.T @ psi_end) ** 2

    times = None
    alpha_trace = None
    if collect_trace:
        times = t_peak
        alpha_trace = np.empty(times.shape, dtype=complex)
        for start in range(0, times.size, chunk):
            alpha_trace[start : start + chunk] = sol.sol(
                times[start : start + chunk]
            )[dim, :]

    return UnsplitResult(
        populations=populations,
        peak_photons=peak,
        peak_abs_alpha=math.sqrt(max(0.0, peak)),
        final_alpha=alpha_end,
        basis=basis,
        times_ns=times,
        alpha=alpha_trace,
        final_charge_state=psi_end,
    )
