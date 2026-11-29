"""Non-RWA semiclassical transmon--resonator reference solver.

The implementation follows ``plan-numerics-v1.txt``.  All public inputs use
MHz for frequencies and ns for time.  They are converted once, exactly as
specified, to internal angular rates in rad/ns.  The maximum photon number uses
the sampled-peak simplification in ``plan-photon-number.txt``, which supersedes
the intrastep peak refinement described in the numerical plan.  Each run uses a
single uniform Strang step size, so the static transmon propagator is
precomputed once per propagation pass.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence, Union

import math
import warnings

import numpy as np
from numba import njit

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

    def integral_a_d_array(self, t: np.ndarray) -> np.ndarray:
        """Vectorized integral from 0 to each time in ``t``."""
        t = np.asarray(t, dtype=float)
        if self._gamma_zero:
            return np.asarray([self.integral_a_d(float(x)) for x in t], dtype=complex)

        e = np.exp(-self.gamma * t)
        jp = self._plain_eval_array(self.c_pi, self.amp_plus, self.cum_jp, t)
        jm = self._plain_eval_array(self.c_mi, self.amp_minus, self.cum_jm, t)
        lp = self._scaled_eval_array(self.c_plus, self.amp_plus, self.cum_lcp, t)
        lm = self._scaled_eval_array(self.c_minus, self.amp_minus, self.cum_lcm, t)
        return (
            self.a0 * (1.0 - e) / self.gamma
            + (1.0 / (2.0 * self.gamma)) * ((jp - lp) + (jm - lm))
        )

    def theta_d(self, t: float) -> float:
        return float(np.imag(self.integral_a_d(t)))

    def field_and_theta_on_grid(self, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate both samples on a sorted grid, sharing the harmonic integrals."""
        if self._gamma_zero or self.n_segments > max(32, len(t) // 32):
            return self.a_d_array(t), self.integral_a_d_array(t).imag
        field = np.empty(t.shape, dtype=complex)
        theta = np.empty(t.shape, dtype=float)
        stops = np.searchsorted(t, self.t_knots[1:-1])
        lo = 0
        for k, hi in enumerate((*stops, len(t))):
            if lo == hi:
                continue
            sl = slice(lo, hi)
            lo = hi
            t0 = self.t_knots[k]
            dt = t[sl] - t0
            decay = np.exp(-self.gamma * dt)
            lp, lm = decay * self.cum_lcp[k], decay * self.cum_lcm[k]
            jp, jm = self.cum_jp[k], self.cum_jm[k]
            if self.amp_plus[k] != 0:
                # Same closed forms and small-argument branches as a_d_array
                # and integral_a_d_array. A ringdown needs only the decay.
                for plus in (True, False):
                    c, w, amp = ((self.c_plus, self.c_pi, self.amp_plus[k]) if plus else
                                 (self.c_minus, self.c_mi, self.amp_minus[k]))
                    scaled = (amp * np.exp((c - self.gamma) * t0)
                              * _scaled_expint_array(c, self.gamma, dt))
                    plain = amp * np.exp(w * t0) * _expint_array(w, dt)
                    if plus:
                        lp += scaled
                        jp += plain
                    else:
                        lm += scaled
                        jm += plain
            field[sl] = 0.5 * (lp + lm)
            integral = (0.5 / self.gamma) * ((jp - lp) + (jm - lm))
            if self.a0 != 0:
                e = np.exp(-self.gamma * t[sl])
                field[sl] += self.a0 * e
                integral += self.a0 * (1.0 - e) / self.gamma
            theta[sl] = integral.imag
        return field, theta


# ---------------------------------------------------------------------------
# Strang propagation helpers
# ---------------------------------------------------------------------------


@njit(cache=True, inline="always")
def _b_update(b, q, tau, g, gr, gi):
    gamma = gr + 1j * gi
    if abs(gamma) < 1.0e-14:
        return b + g * q * tau
    z = gamma * tau
    decay = np.exp(-z)
    if abs(z) < 1.0e-4:
        one_minus = z * (
            1.0 + z * (-0.5 + z * (1.0 / 6.0 + z * (-1.0 / 24.0)))
        )
    else:
        one_minus = -np.expm1(-z)
    return decay * b + (g * q / gamma) * one_minus


@njit(cache=True, inline="always")
def _theta_b(b, q, tau, g, gr, gi):
    gamma = gr + 1j * gi
    if abs(gamma) < 1.0e-14:
        return (b * tau + 0.5 * g * q * tau * tau).imag
    z = gamma * tau
    if abs(z) < 1.0e-4:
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
    return value.imag


def _static_propagator(basis: Basis, h: float) -> np.ndarray:
    """Dense charge-basis propagator exp(-i H0 h) for one fixed step ``h``.

    ``Basis.eigenvectors`` is real, so the transpose is also the adjoint.  The
    result is complex symmetric, not Hermitian.
    """
    phase = np.exp(-1j * basis.energies * h)
    return np.ascontiguousarray((basis.eigenvectors * phase) @ basis.eigenvectors.T)


@njit(cache=True)
def _propagate_numba(
    psi0,
    propagator,
    q_diag,
    nsteps,
    h,
    duration_ns,
    theta_end,
    theta_mid,
    a_d_end,
    a_d_mid,
    gr,
    gi,
    g,
    omega_d,
    collect_trace,
    matvec=None,
):
    dim = psi0.size

    psi = psi0.copy()

    if collect_trace:
        trace_alpha = np.empty(nsteps + 1, dtype=np.complex128)
        trace_alpha[0] = 0.0 + 0.0j
    else:
        trace_alpha = np.empty(0, dtype=np.complex128)

    q = 0.0
    for j in range(dim):
        q += (psi[j].real * psi[j].real + psi[j].imag * psi[j].imag) * q_diag[j]
    b = 0.0 + 0.0j
    peak_photons = 0.0

    for i in range(nsteps):
        # A, first half.
        d_theta_d = theta_mid[i] - theta_end[i]
        d_theta_b = _theta_b(b, q, 0.5 * h, g, gr, gi)
        phase_scale = 2.0 * g * (d_theta_d + d_theta_b)
        for j in range(dim):
            psi[j] *= np.exp(-1j * phase_scale * q_diag[j])
        b = _b_update(b, q, 0.5 * h, g, gr, gi)
        field = a_d_mid[i] + b
        photons = field.real * field.real + field.imag * field.imag
        if photons > peak_photons:
            peak_photons = photons

        # B, full step.  The static transmon propagator is precomputed for the
        # run's single step size and applied in the charge basis.
        # An optional compiled matvec lets benchmarks specialize this step.
        if matvec is None:
            psi = np.dot(propagator, psi)
        else:
            psi = matvec(propagator, psi)

        q = 0.0
        for j in range(dim):
            q += (
                psi[j].real * psi[j].real + psi[j].imag * psi[j].imag
            ) * q_diag[j]

        # A, second half.
        d_theta_d = theta_end[i + 1] - theta_mid[i]
        d_theta_b = _theta_b(b, q, 0.5 * h, g, gr, gi)
        phase_scale = 2.0 * g * (d_theta_d + d_theta_b)
        for j in range(dim):
            psi[j] *= np.exp(-1j * phase_scale * q_diag[j])
        b = _b_update(b, q, 0.5 * h, g, gr, gi)
        field = a_d_end[i + 1] + b
        photons = field.real * field.real + field.imag * field.imag
        if photons > peak_photons:
            peak_photons = photons

        if collect_trace:
            # Use the exact pulse end on the last step; the arange grid can
            # differ from N*h by one ulp.
            t1 = duration_ns if i + 1 == nsteps else (i + 1) * h
            trace_alpha[i + 1] = (a_d_end[i + 1] + b) * np.exp(1j * omega_d * t1)

    return psi, b, peak_photons, trace_alpha


# Radius screened below. Must equal BAND12_RADIUS in _band12.h; the native
# extension reports its own value and the mismatch is rejected at run time.
_BAND_RADIUS = 12
# Largest discarded absolute row sum accepted for one matvec.
_BAND_ROW_TOL = 1.0e-12


def _band_only_error(propagator, q_diag):
    """Largest discarded absolute row sum of the radius-12 band, or ``None``.

    ``None`` means the band cannot be used at all: the native phase rotation
    needs unit-spaced charges, which the built-in basis always gives. The row
    sum bounds the perturbation of a single matvec; it is a screening
    criterion, not a tolerance guarantee on feedback observables, because
    errors can accumulate over the pulse.
    """
    dim = q_diag.size
    if dim < 1:
        return None
    if dim > 1 and not np.allclose(np.diff(q_diag), 1.0, rtol=0.0, atol=1e-12):
        return None
    index = np.arange(dim)
    outside = np.abs(index[:, None] - index) > _BAND_RADIUS
    row_sums = np.where(outside, np.abs(propagator), 0.0).sum(axis=1)
    return float(row_sums.max())


def _load_native():
    """Import the optional extension and confirm it bands like this module."""
    try:
        from . import _native
    except ImportError as exc:
        raise ImportError("backend='c' requires the optional native extension; "
                          "reinstall readout-solver-tools with a C compiler "
                          "available, or pass backend='numba'") from exc
    if _native.radius() != _BAND_RADIUS:
        raise RuntimeError(
            f"native band radius {_native.radius()} does not match the "
            f"screened radius {_BAND_RADIUS}; reinstall the package"
        )
    return _native


def _propagate_c(psi, propagator, q_diag, nsteps, h, duration_ns, theta_end,
                 theta_mid, a_d_end, a_d_mid, gr, gi, g, omega_d, collect_trace):
    _native = _load_native()
    trace = np.empty(nsteps + 1 if collect_trace else 0, dtype=np.complex128)
    # The propagator is already row-major for the kernel, so it is never
    # repacked; only the two sampled theta arrays may need a contiguous copy.
    b, peak = _native.propagate(psi, propagator, q_diag,
                                np.ascontiguousarray(theta_end),
                                np.ascontiguousarray(theta_mid),
                                a_d_end, a_d_mid, trace, h, duration_ns,
                                gr, gi, g, omega_d)
    return psi, b, peak, trace


def _step_count(duration_ns: float, dt_max_ns: float) -> int:
    """Equal-step count with h at most the cap up to floating-point rounding."""
    return max(1, int(math.ceil(duration_ns / dt_max_ns - 1.0e-12)))


@dataclass
class _RunOutput:
    populations: np.ndarray
    final_psi: np.ndarray
    final_alpha: complex
    peak_photons: float
    step_ns: float
    times_ns: np.ndarray | None
    alpha: np.ndarray | None


def _propagate(
    *,
    basis: Basis,
    circuit: Circuit,
    drive: _DriveResponse,
    initial_psi: np.ndarray,
    nsteps: int,
    collect_trace: bool,
    backend: str = "numba",
) -> _RunOutput:
    nsteps = max(1, int(nsteps))
    h = drive.duration_ns / nsteps
    psi = np.asarray(initial_psi, dtype=complex).copy()
    eigvec = basis.eigenvectors
    q_diag = basis.charges - circuit.N_g
    gamma = complex(1j * circuit.omega_r + 0.5 * circuit.kappa)
    g = circuit.g
    omega_d = circuit.omega_d

    # One step size per run, so the static transmon propagator is built once.
    propagator = _static_propagator(basis, h)

    endpoints = np.arange(nsteps + 1, dtype=float) * h
    endpoints[-1] = drive.duration_ns
    midpoints = 0.5 * (endpoints[:-1] + endpoints[1:])
    native = backend == "c"
    if native:
        # Report a missing extension before the band screen can mask it.
        _load_native()
        a_d_end, theta_end = drive.field_and_theta_on_grid(endpoints)
        a_d_mid, theta_mid = drive.field_and_theta_on_grid(midpoints)
    else:
        a_d_end = drive.a_d_array(endpoints)
        a_d_mid = drive.a_d_array(midpoints)
        theta_end = np.imag(drive.integral_a_d_array(endpoints))
        theta_mid = np.imag(drive.integral_a_d_array(midpoints))

    # The native kernel is banded, so this pass falls back to dense Numba when
    # its step size would make the truncation visible.
    band_error = _band_only_error(propagator, q_diag) if native else None
    if native and band_error is not None and band_error <= _BAND_ROW_TOL:
        kernel = _propagate_c
    else:
        kernel = _propagate_numba
        if native:
            if band_error is None:
                detail = "the charge grid is not unit-spaced"
            else:
                detail = (f"the radius-{_BAND_RADIUS} band discards "
                          f"{band_error:.1e} per matvec at dt={h:g} ns")
            warnings.warn(
                f"backend='c' fell back to the dense Numba kernel because "
                f"{detail}; use a smaller step for the native kernel",
                RuntimeWarning,
                stacklevel=3,
            )
    psi, b, peak_photons, trace_alpha_array = kernel(
        psi,
        propagator,
        q_diag,
        nsteps,
        h,
        drive.duration_ns,
        theta_end,
        theta_mid,
        a_d_end,
        a_d_mid,
        gamma.real,
        gamma.imag,
        g,
        omega_d,
        collect_trace,
    )

    populations = np.abs(eigvec.T @ psi) ** 2
    final_alpha = (a_d_end[-1] + b) * np.exp(1j * omega_d * drive.duration_ns)
    trace_times = endpoints if collect_trace else None
    trace_alpha = trace_alpha_array if collect_trace else None
    return _RunOutput(
        populations=populations,
        final_psi=psi,
        final_alpha=complex(final_alpha),
        peak_photons=float(peak_photons),
        step_ns=float(h),
        times_ns=np.asarray(trace_times, dtype=float) if collect_trace else None,
        alpha=np.asarray(trace_alpha, dtype=complex) if collect_trace else None,
    )


# ---------------------------------------------------------------------------
# Validated starting step
# ---------------------------------------------------------------------------


def validated_max_step_ns(
    circuit: Circuit,
    segments: Sequence[PulseSegment] | Iterable[Sequence[float]],
    initial: Union[int, np.integer, Sequence[complex], np.ndarray] = 0,
) -> float:
    """Upper bound on the step used to start convergence-mode refinement.

    The cap resolves the carrier, the resonator, the coupling, and the
    transmon transitions in the populated low-energy window.  It is deliberately
    not a simple fraction of the drive period so that carrier-synchronous false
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
        cap = sum(seg.duration_ns for seg in segs) / 1000.0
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
    """Final observables and accuracy metadata.

    ``final_step_cap_ns`` and ``initial_step_cap_ns`` hold the actual uniform
    step size h = T/N used by the accepted and starting runs; the requested
    value is only a maximum.  ``dt_ns`` is an alias for ``final_step_cap_ns``.
    """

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
    start_dt_cap_ns: float | None = None,
    backend: str = "numba",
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
        If true, return ``(times_ns, alpha)`` at the accepted run's uniform step
        endpoints.  Trace collection does not affect propagation or accuracy
        decisions.
    start_dt_cap_ns
        Optional cap on the convergence-mode starting step.  It is clipped to
        :func:`validated_max_step_ns` so that the false-zero guard cannot be
        bypassed.  It is ignored in fixed-step mode.
    backend
        FP64 propagation kernel: dense ``"numba"`` (default) or the native
        banded ``"c"``.  ``"c"`` falls back to Numba, with a
        ``RuntimeWarning``, for any pass whose step size makes the band too
        inaccurate, and raises ``ImportError`` if the optional extension is
        unavailable.
    """
    if backend not in ("numba", "c"):
        raise ValueError("backend must be 'numba' or 'c'")
    segs = _coerce_segments(segments)
    basis = build_basis(circuit)
    initial_amplitudes, initial_psi = _prepare_initial(basis, initial)

    gamma = complex(1j * circuit.omega_r + 0.5 * circuit.kappa)
    drive = _DriveResponse(segs, circuit.omega_d, gamma, initial_alpha=0.0j)

    if isinstance(accuracy, FixedStep):
        nsteps = _step_count(drive.duration_ns, float(accuracy.dt_ns))
        run = _propagate(
            basis=basis,
            circuit=circuit,
            drive=drive,
            initial_psi=initial_psi,
            nsteps=nsteps,
            collect_trace=collect_trace,
            backend=backend,
        )
        step_ns = run.step_ns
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
            final_step_cap_ns=float(step_ns),
            converged=None,
            initial_step_cap_ns=float(step_ns),
            validated_step_cap_ns=None,
            times_ns=run.times_ns,
            alpha=run.alpha,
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
    # Ensure the first refinement actually changes the grid and avoid a
    # false "zero change" when the whole pulse is shorter than the requested
    # maximum step.
    dt_cap = min(initial_cap, validated_cap, 0.5 * drive.duration_ns)
    nsteps = _step_count(drive.duration_ns, dt_cap)

    coarse = _propagate(
        basis=basis,
        circuit=circuit,
        drive=drive,
        initial_psi=initial_psi,
        nsteps=nsteps,
        collect_trace=collect_trace,
        backend=backend,
    )
    initial_step_ns = coarse.step_ns

    refinement_count = 0
    population_change = math.nan
    photon_change = math.nan
    converged = False
    final_run = coarse
    final_step_ns = initial_step_ns

    for _ in range(int(accuracy.max_refinements)):
        # Doubling the step count halves the single uniform step exactly.
        refined_nsteps = nsteps * 2 ** (refinement_count + 1)
        fine = _propagate(
            basis=basis,
            circuit=circuit,
            drive=drive,
            initial_psi=initial_psi,
            nsteps=refined_nsteps,
            collect_trace=collect_trace,
            backend=backend,
        )
        refinement_count += 1
        refined_step_ns = fine.step_ns
        population_change = float(np.max(np.abs(fine.populations - coarse.populations)))
        photon_change = float(abs(fine.peak_photons - coarse.peak_photons))

        if (
            population_change <= float(accuracy.population_tol)
            and photon_change <= float(accuracy.photon_tol)
        ):
            converged = True
            final_run = fine
            final_step_ns = refined_step_ns
            break

        coarse = fine
        final_run = fine
        final_step_ns = refined_step_ns

    if not converged:
        warnings.warn(
            "convergence tolerance was not reached within max_refinements; "
            f"reporting the nonconverged finest run at dt={final_step_ns:g} ns",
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
        final_step_cap_ns=float(final_step_ns),
        refinement_count=refinement_count,
        population_change=float(population_change),
        photon_change=float(photon_change),
        converged=bool(converged),
        initial_step_cap_ns=float(initial_step_ns),
        validated_step_cap_ns=float(validated_cap),
        times_ns=final_run.times_ns,
        alpha=final_run.alpha,
        edge_populations=(
            float(abs(final_run.final_psi[0]) ** 2),
            float(abs(final_run.final_psi[-1]) ** 2),
        ),
    )
