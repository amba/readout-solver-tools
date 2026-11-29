"""Analytic midpoint estimate for the readout drive frequency.

Implements ``midpoint-estimation.txt``.  For equal peak photon numbers the
weak readout drive is placed halfway between the resonator frequencies seen by
the two transmon states used for readout,

    f_mid = ((f_r + df_0) + (f_r + df_1)) / 2 = f_r + (df_0 + df_1) / 2,

where ``df_j`` is the second-order dispersive shift of the resonator when the
transmon starts in level ``j = 0, 1``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .core import (
    Basis,
    Circuit,
    _TWO_PI_MHZ_TO_RAD_PER_NS,
    _as_finite_float,
    build_basis,
)


@dataclass(frozen=True)
class MidpointEstimate:
    """State-dependent dispersive shifts and the resulting midpoint frequency.

    All values are ordinary frequencies in MHz.  ``resonator_freq_mhz`` is the
    bare resonator frequency and ``shift_level0_mhz`` / ``shift_level1_mhz``
    are its dispersive shifts for initial transmon levels 0 and 1.
    ``midpoint_freq_mhz`` is the recommended weak-drive frequency for equal
    peak photon numbers.
    """

    resonator_freq_mhz: float
    shift_level0_mhz: float
    shift_level1_mhz: float
    midpoint_freq_mhz: float


def midpoint_drive_freq_estimate(circuit: Circuit) -> MidpointEstimate:
    """Estimate the readout drive frequency for equal peak photon numbers.

    The undriven transmon is diagonalized at ``circuit.N_g`` and, for each
    initial level ``j = 0, 1``, the second-order dispersive shift is

        df_j = g_f^2 * sum_{k != j} |Q_jk|^2
               * (1 / (d_jk + f_r) + 1 / (d_jk - f_r)).

    Here ``Q_jk = <j|n - N_g|k>``, ``d_jk = (E_j - E_k) / h`` is the signed
    transition frequency, ``g_f = g / (2*pi)``, and all quantities are in MHz.
    ``circuit.coupling_mhz`` already stores ``g / (2*pi)`` in MHz, so it is
    used directly as ``g_f``.  Both the rotating and counter-rotating
    denominators are retained.  The result assumes a weak drive and
    ``|d_jk +- f_r| >> |g_f Q_jk|`` for appreciably coupled transitions, so
    ``resonator_freq_mhz`` must not coincide with a retained transition; when
    the coupling is nonzero, a coincident transition raises ``ValueError``.

    The sum is truncated at ``circuit.n_cut``.  Use enough charge states that
    the shifts are converged; of order ten levels is typical for transmon
    parameters.

    ``circuit.drive_freq_mhz`` is not used: the estimate depends only on the
    static transmon and resonator parameters.
    """
    basis = build_basis(circuit)
    shift0, shift1 = _dispersive_shifts_mhz(basis, circuit)
    return MidpointEstimate(
        resonator_freq_mhz=float(circuit.resonator_freq_mhz),
        shift_level0_mhz=shift0,
        shift_level1_mhz=shift1,
        midpoint_freq_mhz=float(
            circuit.resonator_freq_mhz + 0.5 * (shift0 + shift1)
        ),
    )


def coupling_from_chi_estimate(circuit: Circuit, chi_mhz: float) -> float:
    """Estimate the coupling magnitude from the dispersive shift.

    The input is the conventional dispersive shift

        chi = (f_e - f_g) / 2 = (df_1 - df_0) / 2,

    where ``f_g`` and ``f_e`` are the resonator frequencies with the transmon
    in its ground and first excited state and ``df_j`` are the second-order
    shifts returned by :func:`midpoint_drive_freq_estimate`.  ``chi_mhz`` must
    be the full second-order shift difference, including the counter-rotating
    terms, not an RWA value or a directly measured chi from a different model.
    Since those shifts are quadratic in ``g_f = g / (2*pi)``, the second-order
    sum inverts exactly:

        g_f = sqrt(2 * chi / (S_1 - S_0)),

    with ``S_j = df_j / g_f**2`` evaluated from the same undriven transmon
    basis and truncated sum.  Only ``|g|`` is determined; the sign of the
    coupling is not.  ``chi_mhz`` may be negative and must have the same sign
    as ``S_1 - S_0``.

    ``circuit.coupling_mhz`` is ignored.  The result is in MHz, in the same
    convention as ``Circuit.coupling_mhz``.  The transmon parameters,
    ``N_g``, ``resonator_freq_mhz``, and ``n_cut`` must match those used to
    define ``chi_mhz``; use enough charge states that ``S_1 - S_0`` is
    converged.  The same perturbative condition as the forward estimate
    applies, ``|d_jk +- f_r| >> |g_f Q_jk|`` for appreciably coupled
    transitions.  ``chi_mhz = 0`` returns ``0.0``.

    Raises ``TypeError`` if ``chi_mhz`` is not a real number, and
    ``ValueError`` if it is not finite.  ``chi_mhz = 0`` is treated as
    ``g = 0`` and returns ``0.0`` before the remaining checks.  For nonzero
    ``chi_mhz``, also raises ``ValueError`` if the value is too large for the
    circuit's shift coefficients, if its sign is inconsistent with the
    second-order estimate, if the two states have equal shift coefficients (so
    ``g`` is undetermined), or if ``resonator_freq_mhz`` coincides with a
    retained transmon transition.
    """
    chi = _as_finite_float(chi_mhz, "chi_mhz")
    if chi == 0.0:
        return 0.0

    basis = build_basis(circuit)
    coefficient0, coefficient1 = _dispersive_shift_coefficients_mhz(
        basis, circuit
    )
    coefficient_gap = coefficient1 - coefficient0
    if coefficient_gap == 0.0:
        raise ValueError(
            "levels 0 and 1 have equal second-order shift coefficients; "
            "the coupling cannot be inferred from chi_mhz"
        )

    ratio = chi / (0.5 * coefficient_gap)
    if np.signbit(ratio):
        raise ValueError(
            "chi_mhz has the wrong sign for this circuit: the second-order "
            "shift difference S_1 - S_0 has the opposite sign"
        )
    if not np.isfinite(ratio):
        raise ValueError(
            "chi_mhz is too large for this circuit's shift coefficients"
        )
    return float(np.sqrt(ratio))


def _dispersive_shifts_mhz(
    basis: Basis, circuit: Circuit
) -> tuple[float, float]:
    """Second-order dispersive shifts of levels 0 and 1 in MHz."""
    g_f = float(circuit.coupling_mhz)
    if g_f == 0.0:
        # Without coupling there is no state dependence.  Returning early also
        # avoids 0 * inf if the bare resonator sits on a transition.
        return 0.0, 0.0

    coefficient0, coefficient1 = _dispersive_shift_coefficients_mhz(
        basis, circuit
    )
    g_squared = g_f**2
    return g_squared * coefficient0, g_squared * coefficient1


def _dispersive_shift_coefficients_mhz(
    basis: Basis, circuit: Circuit
) -> tuple[float, float]:
    """Shifts per unit ``g_f**2`` for levels 0 and 1.

    The coefficients have units of inverse MHz and are independent of the
    coupling.
    """
    charges = basis.charges - basis.N_g
    # Q_jk = <j|n - N_g|k> in the undriven energy eigenbasis.
    q_matrix = basis.eigenvectors.T @ (charges[:, None] * basis.eigenvectors)

    # Signed transition frequencies d_jk in MHz.
    transition_mhz = (
        basis.energies[:, None] - basis.energies[None, :]
    ) / _TWO_PI_MHZ_TO_RAD_PER_NS

    # Exclude k == j.  Its zero transition frequency would cancel exactly in
    # the bracket, and infinity makes both terms vanish without a special case.
    np.fill_diagonal(transition_mhz, np.inf)

    f_r = float(circuit.resonator_freq_mhz)
    with np.errstate(divide="ignore"):
        denominators = (
            1.0 / (transition_mhz + f_r) + 1.0 / (transition_mhz - f_r)
        )
    if not np.all(np.isfinite(denominators)):
        raise ValueError(
            "resonator_freq_mhz coincides with a retained transmon "
            "transition; the second-order dispersive-shift estimate is "
            "invalid there"
        )
    weights = np.abs(q_matrix) ** 2
    coefficients = (weights * denominators).sum(axis=1)

    return float(coefficients[0]), float(coefficients[1])
