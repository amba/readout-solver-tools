"""Non-RWA semiclassical transmon--resonator reference solver.

The implementation follows ``plan-numerics-v1.txt``.  All public inputs use
MHz for frequencies and ns for time.  They are converted once, exactly as
specified, to internal angular rates in rad/ns.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence, Union

import math
import warnings

import numpy as np
from scipy.optimize import minimize_scalar

_TWO_PI_MHZ_TO_RAD_PER_NS = 2.0 * math.pi * 1.0e-3
_TINY = 1.0e-14


# ---------------------------------------------------------------------------
# Public configuration objects
# ---------------------------------------------------------------------------


def _as_finite_float(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"{name} must be a real number")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite")
    return out


def _to_internal_rate(value_mhz: float, name: str) -> float:
    """MHz (cycles/s) -> rad/ns, with the factor 2*pi*1e-3 applied once."""
    return _as_finite_float(value_mhz, name) * _TWO_PI_MHZ_TO_RAD_PER_NS


@dataclass(frozen=True)
class Circuit:
    """Static transmon and resonator parameters.

    Parameters are given in the units requested by the numerical plan:
    ``E_C_h_mhz`` and ``E_J_h_mhz`` are E_C/h and E_J/h in MHz, while the
    resonator frequency, drive frequency, coupling and linewidth are ordinary
    frequencies in MHz.
    """

    E_C_h_mhz: float
    E_J_h_mhz: float
    resonator_freq_mhz: float
    drive_freq_mhz: float
    coupling_mhz: float = 0.0
    kappa_mhz: float = 0.0
    N_g: float = 0.0
    n_cut: int = 50

    def __post_init__(self) -> None:
        ec = _as_finite_float(self.E_C_h_mhz, "E_C_h_mhz")
        ej = _as_finite_float(self.E_J_h_mhz, "E_J_h_mhz")
        wr = _as_finite_float(self.resonator_freq_mhz, "resonator_freq_mhz")
        wd = _as_finite_float(self.drive_freq_mhz, "drive_freq_mhz")
        g = _as_finite_float(self.coupling_mhz, "coupling_mhz")
        kappa = _as_finite_float(self.kappa_mhz, "kappa_mhz")
        ng = _as_finite_float(self.N_g, "N_g")
        n_cut = self.n_cut

        if ec < 0.0:
            raise ValueError("E_C_h_mhz must be non-negative")
        if ej < 0.0:
            raise ValueError("E_J_h_mhz must be non-negative")
        if kappa < 0.0:
            raise ValueError("kappa_mhz must be non-negative")
        if not (-0.5 <= ng <= 0.5):
            raise ValueError("N_g must satisfy -0.5 <= N_g <= 0.5")
        if isinstance(n_cut, bool) or not isinstance(n_cut, (int, np.integer)):
            raise TypeError("n_cut must be a positive integer")
        if int(n_cut) <= 0:
            raise ValueError("n_cut must be a positive integer")

    @property
    def E_C(self) -> float:
        """Charging energy in rad/ns."""
        return _to_internal_rate(self.E_C_h_mhz, "E_C_h_mhz")

    @property
    def E_J(self) -> float:
        """Josephson energy in rad/ns."""
        return _to_internal_rate(self.E_J_h_mhz, "E_J_h_mhz")

    @property
    def omega_r(self) -> float:
        """Resonator angular frequency in rad/ns."""
        return _to_internal_rate(self.resonator_freq_mhz, "resonator_freq_mhz")

    @property
    def omega_d(self) -> float:
        """Drive angular frequency in rad/ns."""
        return _to_internal_rate(self.drive_freq_mhz, "drive_freq_mhz")

    @property
    def g(self) -> float:
        """Coupling g in rad/ns."""
        return _to_internal_rate(self.coupling_mhz, "coupling_mhz")

    @property
    def kappa(self) -> float:
        """Resonator linewidth kappa in rad/ns."""
        return _to_internal_rate(self.kappa_mhz, "kappa_mhz")

    @property
    def delta(self) -> float:
        """Resonator--drive detuning, omega_r - omega_d."""
        return self.omega_r - self.omega_d

    @property
    def n_charge_states(self) -> int:
        return 2 * int(self.n_cut) + 1


@dataclass(frozen=True)
class PulseSegment:
    """One piecewise-constant drive segment.

    In the physical frame the forcing is
    ``amplitude * cos(omega_d * t + phase)`` where ``t`` is measured from the
    start of the pulse.
    """

    amplitude_mhz: float
    phase_rad: float
    duration_ns: float

    def __post_init__(self) -> None:
        _as_finite_float(self.amplitude_mhz, "amplitude_mhz")
        _as_finite_float(self.phase_rad, "phase_rad")
        duration = _as_finite_float(self.duration_ns, "duration_ns")
        if duration <= 0.0:
            raise ValueError("segment duration_ns must be positive")


@dataclass(frozen=True)
class FixedStep:
    """Fixed-maximum-step accuracy mode."""

    dt_ns: float

    def __post_init__(self) -> None:
        dt = _as_finite_float(self.dt_ns, "dt_ns")
        if dt <= 0.0:
            raise ValueError("dt_ns must be positive")


@dataclass(frozen=True)
class Convergence:
    """Whole-pulse step-refinement accuracy mode."""

    initial_dt_ns: float
    population_tol: float
    photon_tol: float
    max_refinements: int

    def __post_init__(self) -> None:
        dt = _as_finite_float(self.initial_dt_ns, "initial_dt_ns")
        ptol = _as_finite_float(self.population_tol, "population_tol")
        htol = _as_finite_float(self.photon_tol, "photon_tol")
        if dt <= 0.0:
            raise ValueError("initial_dt_ns must be positive")
        if ptol <= 0.0:
            raise ValueError("population_tol must be positive")
        if htol <= 0.0:
            raise ValueError("photon_tol must be positive")
        if isinstance(self.max_refinements, bool) or not isinstance(
            self.max_refinements, (int, np.integer)
        ):
            raise TypeError("max_refinements must be a positive integer")
        if int(self.max_refinements) <= 0:
            raise ValueError("max_refinements must be a positive integer")


Accuracy = Union[FixedStep, Convergence]


# ---------------------------------------------------------------------------
# Basis and initial state
# ---------------------------------------------------------------------------


@dataclass
class Basis:
    """Static undriven transmon eigenbasis.

    ``eigenvectors[:, k]`` is level ``k`` in the charge basis.  The columns
    are real and are sign-fixed so that their largest-magnitude charge
    component is positive (the first index wins a tie).  Energies are ordered
    increasingly.
    """

    charges: np.ndarray
    energies: np.ndarray
    eigenvectors: np.ndarray
    N_g: float

    def charge_to_eigen(self, psi_charge: np.ndarray) -> np.ndarray:
        return self.eigenvectors.T @ np.asarray(psi_charge, dtype=complex)

    def eigen_to_charge(self, amplitudes: np.ndarray) -> np.ndarray:
        return self.eigenvectors @ np.asarray(amplitudes, dtype=complex)

    def populations(self, psi_charge: np.ndarray) -> np.ndarray:
        amplitudes = self.charge_to_eigen(psi_charge)
        return np.abs(amplitudes) ** 2


def build_basis(circuit: Circuit) -> Basis:
    """Diagonalize the static transmon Hamiltonian once."""
    n_cut = int(circuit.n_cut)
    charges = np.arange(-n_cut, n_cut + 1, dtype=float)
    dim = charges.size
    diag = 4.0 * circuit.E_C * (charges - circuit.N_g) ** 2
    h0 = np.diag(diag)
    off = -0.5 * circuit.E_J * np.ones(dim - 1, dtype=float)
    idx = np.arange(dim - 1)
    h0[idx, idx + 1] = off
    h0[idx + 1, idx] = off
    energies, eigenvectors = np.linalg.eigh(h0)

    # Deterministic real-eigenvector phase convention.  At symmetric N_g the
    # two largest charge components can be physically tied; choose the first
    # index within a small relative tolerance instead of relying on LAPACK
    # roundoff.
    for k in range(dim):
        col = eigenvectors[:, k]
        max_abs = float(np.max(np.abs(col)))
        if max_abs > 0.0:
            candidates = np.nonzero(np.abs(col) >= max_abs * (1.0 - 1.0e-12))[0]
            pivot = int(candidates[0])
        else:
            pivot = 0
        if col[pivot] < 0.0:
            eigenvectors[:, k] = -col

    return Basis(
        charges=charges,
        energies=energies,
        eigenvectors=eigenvectors,
        N_g=float(circuit.N_g),
    )


def _prepare_initial(
    basis: Basis, initial: Union[int, np.integer, Sequence[complex], np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    dim = basis.energies.size
    if isinstance(initial, (int, np.integer)) and not isinstance(initial, bool):
        level = int(initial)
        if level < 0 or level >= dim:
            raise ValueError(f"initial level must be in [0, {dim - 1}]")
        amplitudes = np.zeros(dim, dtype=complex)
        amplitudes[level] = 1.0
    else:
        amplitudes = np.asarray(initial, dtype=complex)
        if amplitudes.shape != (dim,):
            raise ValueError(
                f"initial vector must have shape ({dim},) in the eigenbasis"
            )
        norm = float(np.linalg.norm(amplitudes))
        if not math.isfinite(norm) or abs(norm - 1.0) > 1.0e-8:
            raise ValueError("initial eigenbasis vector must be normalized")
        amplitudes = amplitudes.copy()

    psi = basis.eigenvectors @ amplitudes
    return amplitudes, psi


# ---------------------------------------------------------------------------
# Closed-form drive response
# ---------------------------------------------------------------------------


def _expint_scalar(c: complex, h: float) -> complex:
    """Integral of exp(c*s) from 0 to h, stable for small c*h."""
    if h == 0.0:
        return 0.0 + 0.0j
    z = c * h
    if abs(z) < 1.0e-7:
        # h * (1 + z/2 + z^2/6 + z^3/24 + ...)
        return h * (1.0 + z * (0.5 + z * (1.0 / 6.0 + z * (1.0 / 24.0 + z / 120.0))))
    return np.expm1(z) / c


def _expint_array(c: complex, dt: np.ndarray) -> np.ndarray:
    dt = np.asarray(dt, dtype=float)
    if abs(c) < _TINY:
        return dt.astype(complex)
    z = c * dt
    out = np.empty(dt.shape, dtype=complex)
    small = np.abs(z) < 1.0e-7
    if np.any(small):
        zs = z[small]
        ds = dt[small]
        out[small] = ds * (
            1.0 + zs * (0.5 + zs * (1.0 / 6.0 + zs * (1.0 / 24.0 + zs / 120.0)))
        )
    if np.any(~small):
        out[~small] = np.expm1(z[~small]) / c
    return out


def _scaled_expint_scalar(c: complex, gamma: complex, h: float, decay: complex) -> complex:
    """exp(-gamma*h) * integral_0^h exp(c*s) ds, without overflow."""
    z = c * h
    if abs(z) < 1.0e-7:
        return decay * h * (
            1.0 + z * (0.5 + z * (1.0 / 6.0 + z * (1.0 / 24.0 + z / 120.0)))
        )
    return (np.exp((c - gamma) * h) - decay) / c


def _scaled_expint_array(c: complex, gamma: complex, dt: np.ndarray) -> np.ndarray:
    """Vector version of :func:`_scaled_expint_scalar`."""
    dt = np.asarray(dt, dtype=float)
    decay = np.exp(-gamma * dt)
    z = c * dt
    out = np.empty(dt.shape, dtype=complex)
    small = np.abs(z) < 1.0e-7
    if np.any(small):
        zs = z[small]
        ds = dt[small]
        out[small] = decay[small] * ds * (
            1.0 + zs * (0.5 + zs * (1.0 / 6.0 + zs * (1.0 / 24.0 + zs / 120.0)))
        )
    if np.any(~small):
        out[~small] = (np.exp((c - gamma) * dt[~small]) - decay[~small]) / c
    return out


def _w_bracket(c: complex, h: float) -> complex:
    """Integral from 0 to h of (exp(c*u)-1)/c du."""
    z = c * h
    if abs(z) < 1.0e-5:
        return h * h * (
            0.5 + z * (1.0 / 6.0 + z * (1.0 / 24.0 + z * (1.0 / 120.0 + z / 720.0)))
        )
    return (_expint_scalar(c, h) - h) / c


class _DriveResponse:
    """Closed-form drive-only response for piecewise-constant segments.

    The envelope may change phase and amplitude at segment boundaries.  The
    co- and counter-rotating drive terms are both retained exactly.
    """

    def __init__(
        self,
        segments: Sequence[PulseSegment],
        omega_d: float,
        gamma: complex,
        initial_alpha: complex = 0.0j,
    ) -> None:
        self.omega_d = float(omega_d)
        self.gamma = complex(gamma)
        self.a0 = complex(initial_alpha)
        self.duration_ns = float(sum(s.duration_ns for s in segments))

        knots = [0.0]
        for seg in segments:
            knots.append(knots[-1] + float(seg.duration_ns))
        self.t_knots = np.asarray(knots, dtype=float)
        self.n_segments = len(segments)

        scale = _TWO_PI_MHZ_TO_RAD_PER_NS
        amp_plus = np.asarray(
            [seg.amplitude_mhz * scale * np.exp(1j * seg.phase_rad) for seg in segments],
            dtype=complex,
        )
        amp_minus = np.asarray(
            [
                seg.amplitude_mhz * scale * np.exp(-1j * seg.phase_rad)
                for seg in segments
            ],
            dtype=complex,
        )
        self.amp_plus = amp_plus
        self.amp_minus = amp_minus

        self.c_plus = self.gamma + 1j * self.omega_d
        self.c_minus = self.gamma - 1j * self.omega_d
        self.c_pi = 1j * self.omega_d
        self.c_mi = -1j * self.omega_d

        self.cum_jp = self._plain_cumulative(self.c_pi, amp_plus)
        self.cum_jm = self._plain_cumulative(self.c_mi, amp_minus)
        self._gamma_zero = abs(self.gamma) < _TINY
        if self._gamma_zero:
            self.cum_lcp = self.cum_jp.copy()
            self.cum_lcm = self.cum_jm.copy()
            self.cum_wp = self._w_cumulative(self.c_pi, amp_plus)
            self.cum_wm = self._w_cumulative(self.c_mi, amp_minus)
        else:
            self.cum_lcp = self._gamma_scaled_cumulative(self.c_plus, amp_plus)
            self.cum_lcm = self._gamma_scaled_cumulative(self.c_minus, amp_minus)

    # -- precomputation -------------------------------------------------
    def _plain_cumulative(self, c: complex, amps: np.ndarray) -> np.ndarray:
        out = np.zeros(self.n_segments + 1, dtype=complex)
        for j in range(self.n_segments):
            t0 = self.t_knots[j]
            h = self.t_knots[j + 1] - t0
            out[j + 1] = out[j] + amps[j] * np.exp(c * t0) * _expint_scalar(c, h)
        return out

    def _gamma_scaled_cumulative(self, c: complex, amps: np.ndarray) -> np.ndarray:
        """Cumulative L_c(t) = exp(-gamma*t) * integral_0^t A exp(c*s) ds."""
        out = np.zeros(self.n_segments + 1, dtype=complex)
        for j in range(self.n_segments):
            t0 = self.t_knots[j]
            h = self.t_knots[j + 1] - t0
            decay = np.exp(-self.gamma * h)
            out[j + 1] = (
                decay * out[j]
                + amps[j]
                * np.exp((c - self.gamma) * t0)
                * _scaled_expint_scalar(c, self.gamma, h, decay)
            )
        return out

    def _w_cumulative(self, c: complex, amps: np.ndarray) -> np.ndarray:
        """Cumulative integral of J_c(t) for the gamma == 0 fallback."""
        j_cum = self._plain_cumulative(c, amps)
        out = np.zeros(self.n_segments + 1, dtype=complex)
        for j in range(self.n_segments):
            t0 = self.t_knots[j]
            h = self.t_knots[j + 1] - t0
            out[j + 1] = (
                out[j]
                + h * j_cum[j]
                + amps[j] * np.exp(c * t0) * _w_bracket(c, h)
            )
        return out

    # -- evaluation -----------------------------------------------------
    def _segment_index(self, t: float) -> tuple[int, float]:
        if t <= 0.0:
            return 0, max(0.0, float(t))
        if t >= self.duration_ns:
            k = self.n_segments - 1
            return k, float(t - self.t_knots[k])
        k = int(np.searchsorted(self.t_knots, t, side="right") - 1)
        k = min(max(k, 0), self.n_segments - 1)
        return k, float(t - self.t_knots[k])

    def _segment_index_array(self, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        t = np.asarray(t, dtype=float)
        k = np.searchsorted(self.t_knots, t, side="right") - 1
        k = np.clip(k, 0, self.n_segments - 1)
        return k, t - self.t_knots[k]

    def _plain_eval(
        self, c: complex, amps: np.ndarray, cum: np.ndarray, t: float
    ) -> complex:
        k, dt = self._segment_index(t)
        if t <= 0.0:
            return 0.0 + 0.0j
        if t >= self.duration_ns:
            # Use the last segment explicitly to avoid relying on clipping.
            t0 = self.t_knots[k]
            return cum[k] + amps[k] * np.exp(c * t0) * _expint_scalar(c, t - t0)
        return cum[k] + amps[k] * np.exp(c * self.t_knots[k]) * _expint_scalar(c, dt)

    def _plain_eval_array(
        self, c: complex, amps: np.ndarray, cum: np.ndarray, t: np.ndarray
    ) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        k, dt = self._segment_index_array(t)
        out = cum[k] + amps[k] * np.exp(c * self.t_knots[k]) * _expint_array(c, dt)
        return out

    def _scaled_eval(
        self, c: complex, amps: np.ndarray, cum: np.ndarray, t: float
    ) -> complex:
        if t <= 0.0:
            return 0.0 + 0.0j
        k, dt = self._segment_index(t)
        decay = np.exp(-self.gamma * dt)
        return (
            decay * cum[k]
            + amps[k]
            * np.exp((c - self.gamma) * self.t_knots[k])
            * _scaled_expint_scalar(c, self.gamma, dt, decay)
        )

    def _scaled_eval_array(
        self, c: complex, amps: np.ndarray, cum: np.ndarray, t: np.ndarray
    ) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        k, dt = self._segment_index_array(t)
        decay = np.exp(-self.gamma * dt)
        return (
            decay * cum[k]
            + amps[k]
            * np.exp((c - self.gamma) * self.t_knots[k])
            * _scaled_expint_array(c, self.gamma, dt)
        )

    def _w_eval(
        self,
        c: complex,
        amps: np.ndarray,
        cum_w: np.ndarray,
        j_cum: np.ndarray,
        t: float,
    ) -> complex:
        if t <= 0.0:
            return 0.0 + 0.0j
        k, dt = self._segment_index(t)
        t0 = self.t_knots[k]
        return (
            cum_w[k]
            + dt * j_cum[k]
            + amps[k] * np.exp(c * t0) * _w_bracket(c, dt)
        )

    def a_d(self, t: float) -> complex:
        """Drive-only physical-frame amplitude a_d(t)."""
        if self._gamma_zero:
            jp = self._plain_eval(self.c_pi, self.amp_plus, self.cum_jp, t)
            jm = self._plain_eval(self.c_mi, self.amp_minus, self.cum_jm, t)
            return self.a0 + 0.5 * (jp + jm)
        lp = self._scaled_eval(self.c_plus, self.amp_plus, self.cum_lcp, t)
        lm = self._scaled_eval(self.c_minus, self.amp_minus, self.cum_lcm, t)
        return np.exp(-self.gamma * t) * self.a0 + 0.5 * (lp + lm)

    def a_d_array(self, t: np.ndarray) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        if self._gamma_zero:
            jp = self._plain_eval_array(self.c_pi, self.amp_plus, self.cum_jp, t)
            jm = self._plain_eval_array(self.c_mi, self.amp_minus, self.cum_jm, t)
            return self.a0 + 0.5 * (jp + jm)
        lp = self._scaled_eval_array(self.c_plus, self.amp_plus, self.cum_lcp, t)
        lm = self._scaled_eval_array(self.c_minus, self.amp_minus, self.cum_lcm, t)
        return np.exp(-self.gamma * t) * self.a0 + 0.5 * (lp + lm)

    def integral_a_d(self, t: float) -> complex:
        """Integral from 0 to t of a_d(s) ds."""
        if self._gamma_zero:
            wp = self._w_eval(
                self.c_pi, self.amp_plus, self.cum_wp, self.cum_jp, t
            )
            wm = self._w_eval(
                self.c_mi, self.amp_minus, self.cum_wm, self.cum_jm, t
            )
            return self.a0 * t + 0.5 * (wp + wm)

        e = np.exp(-self.gamma * t)
        jp = self._plain_eval(self.c_pi, self.amp_plus, self.cum_jp, t)
        jm = self._plain_eval(self.c_mi, self.amp_minus, self.cum_jm, t)
        lp = self._scaled_eval(self.c_plus, self.amp_plus, self.cum_lcp, t)
        lm = self._scaled_eval(self.c_minus, self.amp_minus, self.cum_lcm, t)
        return (
            self.a0 * (1.0 - e) / self.gamma
            + (1.0 / (2.0 * self.gamma)) * ((jp - lp) + (jm - lm))
        )

    def theta_d(self, t: float) -> float:
        return float(np.imag(self.integral_a_d(t)))


# ---------------------------------------------------------------------------
# Strang propagation helpers
# ---------------------------------------------------------------------------


def _b_update(b: complex, q: float, tau: float, g: float, gamma: complex) -> complex:
    if abs(gamma) < _TINY:
        return b + g * q * tau
    decay = np.exp(-gamma * tau)
    return decay * b + (g * q / gamma) * (-np.expm1(-gamma * tau))


def _theta_b(b: complex, q: float, tau: float, g: float, gamma: complex) -> float:
    if abs(gamma) < _TINY:
        return float(np.imag(b * tau + 0.5 * g * q * tau * tau))
    z = gamma * tau
    if abs(z) < 1.0e-4:
        # Avoid cancellation in tau - (1-exp(-gamma*tau))/gamma.
        one_minus_over_gamma = tau * (
            1.0 + z * (-0.5 + z * (1.0 / 6.0 + z * (-1.0 / 24.0)))
        )
        second = g * q * tau * tau * (
            0.5 + z * (-1.0 / 6.0 + z * (1.0 / 24.0 + z * (-1.0 / 120.0)))
        )
        value = b * one_minus_over_gamma + second
    else:
        one_minus = -np.expm1(-z)
        value = b * one_minus / gamma + (g * q / gamma) * (
            tau - one_minus / gamma
        )
    return float(np.imag(value))


def _step_schedule(
    duration_ns: float,
    boundaries: Sequence[float],
    dt_cap_ns: float,
    min_steps_per_segment: int = 1,
) -> np.ndarray:
    """Uniform-in-segment endpoints with steps no larger than the cap.

    ``min_steps_per_segment`` lets convergence mode refine every segment even
    when its duration is shorter than the global maximum step.  This prevents a
    short driven segment from being held at one step while only a long idle
    segment is refined.
    """
    times = [0.0]
    min_steps = max(1, int(min_steps_per_segment))
    for a, b in zip(boundaries[:-1], boundaries[1:]):
        length = float(b - a)
        if length <= 0.0:
            continue
        n = max(min_steps, int(math.ceil(length / dt_cap_ns - 1.0e-12)))
        h = length / n
        for i in range(1, n + 1):
            times.append(float(a + i * h))
    times[-1] = float(duration_ns)
    return np.asarray(times, dtype=float)


@dataclass
class _StepRecord:
    t0: float
    h: float
    b_start: complex
    b_mid: complex
    q_start: float
    q_end: float


@dataclass
class _RunOutput:
    populations: np.ndarray
    final_psi: np.ndarray
    final_b: complex
    final_q: float
    final_alpha: complex
    peak_photons: float
    peak_sampling: dict
    records: list[_StepRecord]
    times_ns: np.ndarray | None
    alpha: np.ndarray | None


def _propagate(
    *,
    basis: Basis,
    circuit: Circuit,
    drive: _DriveResponse,
    initial_psi: np.ndarray,
    boundaries: np.ndarray,
    dt_cap_ns: float,
    collect_trace: bool,
    peak_abs_tol: float,
    peak_base_spp: int,
    peak_max_refinements: int,
    min_steps_per_segment: int = 1,
) -> _RunOutput:
    psi = np.asarray(initial_psi, dtype=complex).copy()
    eigvec = basis.eigenvectors
    eigval = basis.energies
    q_diag = basis.charges - circuit.N_g
    gamma = complex(1j * circuit.omega_r + 0.5 * circuit.kappa)
    g = circuit.g
    omega_d = circuit.omega_d
    b = 0.0 + 0.0j
    q = float(np.real(np.sum(np.abs(psi) ** 2 * q_diag)))

    endpoints = _step_schedule(
        drive.duration_ns, boundaries, dt_cap_ns, min_steps_per_segment
    )
    records: list[_StepRecord] = []
    trace_times = [0.0] if collect_trace else None
    trace_alpha = [0.0 + 0.0j] if collect_trace else None

    n_steps = endpoints.size - 1
    for istep in range(n_steps):
        t0 = float(endpoints[istep])
        t1 = float(endpoints[istep + 1])
        h = t1 - t0
        tm = t0 + 0.5 * h

        b_start = b
        q_start = q

        # A, first half.
        d_theta_d = np.imag(drive.integral_a_d(tm) - drive.integral_a_d(t0))
        d_theta_b = _theta_b(b, q, 0.5 * h, g, gamma)
        theta_n = 2.0 * g * q_diag * (d_theta_d + d_theta_b)
        psi *= np.exp(-1j * theta_n)
        b = _b_update(b, q, 0.5 * h, g, gamma)
        b_mid = b

        # B, full step: exact static transmon flow.
        coeff = eigvec.T @ psi
        coeff *= np.exp(-1j * eigval * h)
        psi = eigvec @ coeff
        q_end = float(np.real(np.sum(np.abs(psi) ** 2 * q_diag)))
        q = q_end

        # A, second half.
        d_theta_d = np.imag(drive.integral_a_d(t1) - drive.integral_a_d(tm))
        d_theta_b = _theta_b(b, q, 0.5 * h, g, gamma)
        theta_n = 2.0 * g * q_diag * (d_theta_d + d_theta_b)
        psi *= np.exp(-1j * theta_n)
        b = _b_update(b, q, 0.5 * h, g, gamma)

        records.append(
            _StepRecord(
                t0=t0,
                h=h,
                b_start=b_start,
                b_mid=b_mid,
                q_start=q_start,
                q_end=q_end,
            )
        )

        if collect_trace:
            trace_times.append(t1)
            trace_alpha.append((drive.a_d(t1) + b) * np.exp(1j * omega_d * t1))

    populations = np.abs(eigvec.T @ psi) ** 2
    final_alpha = (drive.a_d(drive.duration_ns) + b) * np.exp(
        1j * omega_d * drive.duration_ns
    )

    peak_photons, peak_sampling = _estimate_peak(
        records=records,
        drive=drive,
        gamma=gamma,
        g=g,
        omega_d=omega_d,
        omega_r=circuit.omega_r,
        abs_tol=peak_abs_tol,
        base_spp=peak_base_spp,
        max_refinements=peak_max_refinements,
    )

    return _RunOutput(
        populations=populations,
        final_psi=psi,
        final_b=b,
        final_q=q,
        final_alpha=complex(final_alpha),
        peak_photons=float(peak_photons),
        peak_sampling=peak_sampling,
        records=records,
        times_ns=np.asarray(trace_times, dtype=float) if collect_trace else None,
        alpha=np.asarray(trace_alpha, dtype=complex) if collect_trace else None,
    )


# ---------------------------------------------------------------------------
# Peak |alpha(t)|^2 estimation
# ---------------------------------------------------------------------------


def _alpha_sq_point(
    s: float,
    record: _StepRecord,
    drive: _DriveResponse,
    gamma: complex,
    g: float,
    omega_d: float,
) -> float:
    t0 = record.t0
    h = record.h
    tm = t0 + 0.5 * h
    if s <= tm:
        tau = max(0.0, s - t0)
        b = _b_update(record.b_start, record.q_start, tau, g, gamma)
    else:
        tau = max(0.0, s - tm)
        b = _b_update(record.b_mid, record.q_end, tau, g, gamma)
    alpha = (drive.a_d(s) + b) * np.exp(1j * omega_d * s)
    return float(abs(alpha) ** 2)


def _alpha_sq_array(
    s: np.ndarray,
    record: _StepRecord,
    drive: _DriveResponse,
    gamma: complex,
    g: float,
    omega_d: float,
) -> np.ndarray:
    s = np.asarray(s, dtype=float)
    t0 = record.t0
    h = record.h
    tm = t0 + 0.5 * h
    first = s <= tm
    b = np.empty(s.shape, dtype=complex)
    if np.any(first):
        tau = np.maximum(0.0, s[first] - t0)
        b[first] = _b_update_array(record.b_start, record.q_start, tau, g, gamma)
    if np.any(~first):
        tau = np.maximum(0.0, s[~first] - tm)
        b[~first] = _b_update_array(record.b_mid, record.q_end, tau, g, gamma)
    alpha = (drive.a_d_array(s) + b) * np.exp(1j * omega_d * s)
    return np.abs(alpha) ** 2


def _b_update_array(
    b: complex, q: float, tau: np.ndarray, g: float, gamma: complex
) -> np.ndarray:
    tau = np.asarray(tau, dtype=float)
    if abs(gamma) < _TINY:
        return b + g * q * tau
    decay = np.exp(-gamma * tau)
    return decay * b + (g * q / gamma) * (-np.expm1(-gamma * tau))


def _peak_scan(
    records: Sequence[_StepRecord],
    drive: _DriveResponse,
    gamma: complex,
    g: float,
    omega_d: float,
    omega_r: float,
    samples_per_period: int,
    min_samples_per_step: int,
) -> float:
    omega_char = max(
        2.0 * abs(omega_d),
        abs(omega_r),
        2.0 * abs(g),
        abs(complex(gamma).imag),
        2.0 * abs(complex(gamma).real),
        1.0,
    )
    period = 2.0 * math.pi / omega_char
    target_spacing = period / float(max(1, samples_per_period))

    best = 0.0
    for record in records:
        h = record.h
        if h <= 0.0:
            continue
        n = max(
            max(2, int(min_samples_per_step)),
            int(math.ceil(h / target_spacing - 1.0e-12)),
        )
        s = np.linspace(record.t0, record.t0 + h, n + 1)
        values = _alpha_sq_array(s, record, drive, gamma, g, omega_d)
        local_best = float(np.max(values))
        if local_best > best:
            best = local_best

        # Refine every sampled local maximum, including maxima in the first
        # and last sampling intervals of the step.  Endpoint values themselves
        # are exact samples and are covered by the global maximum above.
        interior = np.nonzero(
            (values[1:-1] >= values[:-2]) & (values[1:-1] >= values[2:])
        )[0] + 1
        candidates = [int(i) for i in interior]
        if values[0] >= values[1]:
            candidates.append(0)
        if values[-1] >= values[-2]:
            candidates.append(n)

        for i in candidates:
            left = float(s[max(0, i - 1)])
            right = float(s[min(n, i + 1)])
            if right <= left:
                continue
            result = minimize_scalar(
                lambda x: -_alpha_sq_point(
                    float(x), record, drive, gamma, g, omega_d
                ),
                bounds=(left, right),
                method="bounded",
                options={
                    "xatol": max(1.0e-13, (right - left) * 1.0e-10),
                    "maxiter": 100,
                },
            )
            if result.success:
                candidate = -float(result.fun)
                if candidate > best:
                    best = candidate
    return best


def _estimate_peak(
    *,
    records: Sequence[_StepRecord],
    drive: _DriveResponse,
    gamma: complex,
    g: float,
    omega_d: float,
    omega_r: float,
    abs_tol: float,
    base_spp: int,
    max_refinements: int,
) -> tuple[float, dict]:
    """Adaptively refine an internal peak grid, independent of trace output.

    Every refinement increases both the carrier sampling and the minimum
    number of samples per step, so successive grids are genuinely different
    even for steps much shorter than a carrier period.
    """
    spp = max(2, int(base_spp))
    min_samples = 4
    previous: float | None = None
    last_change = math.inf
    max_scans = max(1, int(max_refinements))
    scans = 0
    for scan_index in range(max_scans):
        peak = _peak_scan(
            records,
            drive,
            gamma,
            g,
            omega_d,
            omega_r,
            samples_per_period=spp,
            min_samples_per_step=min_samples,
        )
        scans = scan_index + 1
        if previous is not None:
            last_change = abs(peak - previous)
            if last_change <= abs_tol:
                return peak, {
                    "samples_per_period": spp,
                    "min_samples_per_step": min_samples,
                    "scans": scans,
                    "refinements": scans - 1,
                    "last_change": last_change,
                }
        previous = peak
        spp *= 2
        min_samples *= 2

    assert previous is not None
    return previous, {
        "samples_per_period": spp // 2,
        "min_samples_per_step": max(4, min_samples // 2),
        "scans": scans,
        "refinements": max(0, scans - 1),
        "last_change": last_change,
    }


# ---------------------------------------------------------------------------
# Validated starting step
# ---------------------------------------------------------------------------


def validated_max_step_ns(
    circuit: Circuit,
    segments: Sequence[PulseSegment] | Iterable[Sequence[float]],
    initial: Union[int, np.integer, Sequence[complex], np.ndarray] = 0,
) -> float:
    """Conservative maximum step used to start convergence-mode refinement.

    The cap resolves the carrier, the resonator, the coupling, and the
    transmon transitions in the populated low-energy window.  It is deliberately
    non-commensurate with the drive period so that carrier-synchronous false
    zeros are not used as the starting grid.
    """
    segs = _coerce_segments(segments)
    basis = build_basis(circuit)
    dim = basis.energies.size

    if isinstance(initial, (int, np.integer)) and not isinstance(initial, bool):
        center = int(initial)
        highest = center
    else:
        amps = np.asarray(initial, dtype=complex)
        if amps.size == dim:
            probs = np.abs(amps) ** 2
            significant = np.nonzero(probs > 1.0e-8)[0]
            center = int(significant[0]) if significant.size else 0
            highest = int(significant[-1]) if significant.size else 0
        else:
            center = 0
            highest = 0

    # Resolve transitions in the populated low-energy window (plus a few
    # levels for drive-induced population), not the enormous charging
    # bandwidth of the unused high-lying states.
    lo = max(0, min(center, highest) - 2)
    hi = min(dim, max(highest + 4, 5))
    window = basis.energies[lo:hi]
    if window.size >= 2:
        max_transition = float(np.max(np.abs(window[:, None] - window[None, :])))
    else:
        max_transition = 0.0

    rates = [
        abs(circuit.omega_d),
        abs(circuit.omega_r),
        abs(circuit.delta),
        abs(circuit.kappa),
        2.0 * abs(circuit.g),
        max_transition,
    ]
    rate = max(rates)
    if rate <= 0.0:
        cap = math.inf
    else:
        cap = 0.5 / rate

    if abs(circuit.omega_d) > 0.0:
        period = 2.0 * math.pi / abs(circuit.omega_d)
        cap = min(cap, period / 17.3)

    if not math.isfinite(cap) or cap <= 0.0:
        cap = min(seg.duration_ns for seg in segs) / 1000.0
    return float(cap)


# ---------------------------------------------------------------------------
# Public simulation entry point
# ---------------------------------------------------------------------------


def _coerce_segments(
    segments: Sequence[PulseSegment] | Iterable[Sequence[float]],
) -> list[PulseSegment]:
    out: list[PulseSegment] = []
    for item in segments:
        if isinstance(item, PulseSegment):
            out.append(item)
        else:
            values = tuple(item)
            if len(values) != 3:
                raise ValueError(
                    "each segment must be PulseSegment or (amplitude, phase, duration)"
                )
            out.append(PulseSegment(*values))
    if not out:
        raise ValueError("at least one pulse segment is required")
    return out


@dataclass
class SimulationResult:
    """Final observables and accuracy metadata."""

    populations: np.ndarray
    peak_photons: float
    peak_abs_alpha: float
    basis: Basis
    final_alpha: complex
    final_time_ns: float
    initial_eigen_amplitudes: np.ndarray
    final_eigen_amplitudes: np.ndarray
    final_charge_state: np.ndarray
    mode: str
    final_step_cap_ns: float
    refinement_count: int | None = None
    population_change: float | None = None
    photon_change: float | None = None
    converged: bool | None = None
    initial_step_cap_ns: float | None = None
    validated_step_cap_ns: float | None = None
    times_ns: np.ndarray | None = None
    alpha: np.ndarray | None = None
    peak_sampling: dict = field(default_factory=dict)
    edge_populations: tuple[float, float] = (0.0, 0.0)

    @property
    def dt_ns(self) -> float:
        return self.final_step_cap_ns

    @property
    def refinements(self) -> int | None:
        return self.refinement_count


def simulate(
    circuit: Circuit,
    segments: Sequence[PulseSegment] | Iterable[Sequence[float]],
    accuracy: Accuracy,
    initial: Union[int, np.integer, Sequence[complex], np.ndarray] = 0,
    *,
    collect_trace: bool = False,
    peak_samples_per_period: int = 16,
    peak_max_refinements: int = 8,
    peak_abs_tol: float | None = None,
    start_dt_cap_ns: float | None = None,
) -> SimulationResult:
    """Run one whole pulse with either fixed-step or convergence accuracy.

    Parameters
    ----------
    circuit
        Static transmon and resonator parameters.
    segments
        Ordered ``PulseSegment`` objects (or 3-tuples ``(amplitude, phase,
        duration)``).  Durations must be positive.
    accuracy
        Exactly one of :class:`FixedStep` or :class:`Convergence`.
    initial
        Zero-based transmon level index, or a normalized complex vector in the
        undriven eigenbasis at ``circuit.N_g``.  The resonator starts at
        ``alpha = 0``.
    collect_trace
        If true, return ``(times_ns, alpha)`` at the accepted run's step
        endpoints.  Trace collection does not affect propagation or accuracy
        decisions.
    start_dt_cap_ns
        Optional override for the convergence-mode starting step.  It is
        clipped to :func:`validated_max_step_ns` so that the false-zero guard
        cannot be bypassed.
    """
    if peak_abs_tol is not None:
        peak_abs_tol = _as_finite_float(peak_abs_tol, "peak_abs_tol")
        if peak_abs_tol <= 0.0:
            raise ValueError("peak_abs_tol must be positive")
    if peak_samples_per_period <= 0:
        raise ValueError("peak_samples_per_period must be positive")
    if peak_max_refinements <= 0:
        raise ValueError("peak_max_refinements must be positive")

    segs = _coerce_segments(segments)
    boundaries = np.asarray(
        [0.0] + list(np.cumsum([seg.duration_ns for seg in segs])), dtype=float
    )
    basis = build_basis(circuit)
    initial_amplitudes, initial_psi = _prepare_initial(basis, initial)

    gamma = complex(1j * circuit.omega_r + 0.5 * circuit.kappa)
    drive = _DriveResponse(segs, circuit.omega_d, gamma, initial_alpha=0.0j)

    base_spp = max(2, int(peak_samples_per_period))
    max_peak_ref = max(1, int(peak_max_refinements))

    if isinstance(accuracy, FixedStep):
        if peak_abs_tol is None:
            target_peak_tol = 1.0e-10
        else:
            target_peak_tol = float(peak_abs_tol)
        run = _propagate(
            basis=basis,
            circuit=circuit,
            drive=drive,
            initial_psi=initial_psi,
            boundaries=boundaries,
            dt_cap_ns=accuracy.dt_ns,
            collect_trace=collect_trace,
            peak_abs_tol=target_peak_tol,
            peak_base_spp=base_spp,
            peak_max_refinements=max_peak_ref,
        )
        final_amplitudes = basis.charge_to_eigen(run.final_psi)
        return SimulationResult(
            populations=run.populations,
            peak_photons=run.peak_photons,
            peak_abs_alpha=math.sqrt(max(0.0, run.peak_photons)),
            basis=basis,
            final_alpha=run.final_alpha,
            final_time_ns=drive.duration_ns,
            initial_eigen_amplitudes=initial_amplitudes,
            final_eigen_amplitudes=final_amplitudes,
            final_charge_state=run.final_psi,
            mode="fixed_step",
            final_step_cap_ns=float(accuracy.dt_ns),
            converged=None,
            initial_step_cap_ns=float(accuracy.dt_ns),
            validated_step_cap_ns=None,
            times_ns=run.times_ns,
            alpha=run.alpha,
            peak_sampling=run.peak_sampling,
            edge_populations=(
                float(abs(run.final_psi[0]) ** 2),
                float(abs(run.final_psi[-1]) ** 2),
            ),
        )

    if not isinstance(accuracy, Convergence):
        raise TypeError("accuracy must be a FixedStep or Convergence instance")

    computed_cap = validated_max_step_ns(circuit, segs, initial)
    if start_dt_cap_ns is None:
        validated_cap = computed_cap
    else:
        supplied_cap = _as_finite_float(start_dt_cap_ns, "start_dt_cap_ns")
        if supplied_cap <= 0.0:
            raise ValueError("start_dt_cap_ns must be positive")
        if supplied_cap > computed_cap:
            warnings.warn(
                "start_dt_cap_ns exceeds the validated maximum step for this "
                "parameter regime; using the validated cap instead",
                RuntimeWarning,
                stacklevel=2,
            )
            validated_cap = computed_cap
        else:
            validated_cap = supplied_cap
    if validated_cap <= 0.0:
        raise ValueError("validated starting step must be positive")
    initial_cap = float(accuracy.initial_dt_ns)
    if initial_cap > validated_cap:
        warnings.warn(
            "initial_dt_ns exceeds the validated maximum step for this "
            "parameter regime; starting from the validated cap instead",
            RuntimeWarning,
            stacklevel=2,
        )
    # Ensure the first halving actually changes at least one segment's grid.
    # This also avoids a false "zero change" when the whole pulse is shorter
    # than the requested maximum step.
    dt_cap = min(initial_cap, validated_cap, 0.5 * max(s.duration_ns for s in segs))

    peak_target = max(float(accuracy.photon_tol) / 10.0, 1.0e-13)
    if peak_abs_tol is not None:
        peak_target = min(peak_target, float(peak_abs_tol))

    coarse = _propagate(
        basis=basis,
        circuit=circuit,
        drive=drive,
        initial_psi=initial_psi,
        boundaries=boundaries,
        dt_cap_ns=dt_cap,
        collect_trace=collect_trace,
        peak_abs_tol=peak_target,
        peak_base_spp=base_spp,
        peak_max_refinements=max_peak_ref,
        min_steps_per_segment=1,
    )

    refinement_count = 0
    population_change = math.nan
    photon_change = math.nan
    converged = False
    final_run = coarse
    final_dt = dt_cap

    for _ in range(int(accuracy.max_refinements)):
        refined_dt = dt_cap * 0.5 ** (refinement_count + 1)
        fine = _propagate(
            basis=basis,
            circuit=circuit,
            drive=drive,
            initial_psi=initial_psi,
            boundaries=boundaries,
            dt_cap_ns=refined_dt,
            collect_trace=collect_trace,
            peak_abs_tol=peak_target,
            peak_base_spp=base_spp,
            peak_max_refinements=max_peak_ref,
            min_steps_per_segment=2 ** (refinement_count + 1),
        )
        refinement_count += 1
        population_change = float(np.max(np.abs(fine.populations - coarse.populations)))
        photon_change = float(abs(fine.peak_photons - coarse.peak_photons))

        if (
            population_change <= float(accuracy.population_tol)
            and photon_change <= float(accuracy.photon_tol)
        ):
            converged = True
            final_run = fine
            final_dt = refined_dt
            break

        coarse = fine
        final_run = fine
        final_dt = refined_dt

    if not converged:
        warnings.warn(
            "convergence tolerance was not reached within max_refinements; "
            f"reporting the nonconverged finest run at dt={final_dt:g} ns",
            RuntimeWarning,
            stacklevel=2,
        )

    final_amplitudes = basis.charge_to_eigen(final_run.final_psi)
    return SimulationResult(
        populations=final_run.populations,
        peak_photons=final_run.peak_photons,
        peak_abs_alpha=math.sqrt(max(0.0, final_run.peak_photons)),
        basis=basis,
        final_alpha=final_run.final_alpha,
        final_time_ns=drive.duration_ns,
        initial_eigen_amplitudes=initial_amplitudes,
        final_eigen_amplitudes=final_amplitudes,
        final_charge_state=final_run.final_psi,
        mode="convergence",
        final_step_cap_ns=float(final_dt),
        refinement_count=refinement_count,
        population_change=float(population_change),
        photon_change=float(photon_change),
        converged=bool(converged),
        initial_step_cap_ns=float(dt_cap),
        validated_step_cap_ns=float(validated_cap),
        times_ns=final_run.times_ns,
        alpha=final_run.alpha,
        peak_sampling=final_run.peak_sampling,
        edge_populations=(
            float(abs(final_run.final_psi[0]) ** 2),
            float(abs(final_run.final_psi[-1]) ** 2),
        ),
    )
