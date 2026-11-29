"""Invert transmon transition frequencies for E_J and E_C.

The forward relation used here is the library's own undriven transmon
Hamiltonian, diagonalized in the charge basis at ``N_g = 0``:

    f01 = (E_1 - E_0) / h,    f12 = (E_2 - E_1) / h.

Unlike the leading-order transmon formula, which gives
``f01 = sqrt(8 E_J E_C) - E_C`` and ``f12 = f01 - E_C``, the inversion below
keeps the full charge-basis spectrum.  The leading-order result is only used as
the starting guess for a Newton iteration.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .core import (
    Circuit,
    _TWO_PI_MHZ_TO_RAD_PER_NS,
    _as_finite_float,
    build_basis,
)


@dataclass(frozen=True)
class TransmonEnergies:
    """Transmon energies recovered from ``f01`` and ``f12``.

    ``E_J_h_mhz`` and ``E_C_h_mhz`` use the same convention as
    :class:`Circuit`: ``E_J/h`` and ``E_C/h`` in MHz.  ``f01_mhz`` and
    ``f12_mhz`` are the transition frequencies actually produced by the
    diagonalized Hamiltonian at the returned parameters, so they can be
    compared directly with the requested values.
    """

    E_J_h_mhz: float
    E_C_h_mhz: float
    f01_mhz: float
    f12_mhz: float

    @property
    def anharmonicity_mhz(self) -> float:
        """Anharmonicity ``f12 - f01`` in MHz (negative for a transmon)."""
        return self.f12_mhz - self.f01_mhz

    @property
    def E_J_over_E_C(self) -> float:
        """Dimensionless ratio ``E_J / E_C``."""
        return self.E_J_h_mhz / self.E_C_h_mhz


def ej_ec_from_frequencies(
    f01_mhz: float,
    f12_mhz: float,
    *,
    n_cut: int = 50,
    tol_mhz: float = 1.0e-9,
    max_iterations: int = 50,
) -> TransmonEnergies:
    """Find ``E_J/h`` and ``E_C/h`` from the transitions ``f01`` and ``f12``.

    The undriven transmon is diagonalized in the charge basis
    ``-n_cut, ..., +n_cut`` at ``N_g = 0``.  For trial values of ``E_C/h`` and
    ``E_J/h`` the transitions are

        f01 = (E_1 - E_0) / h,    f12 = (E_2 - E_1) / h,

    and a damped Newton iteration drives them to ``f01_mhz`` and
    ``f12_mhz``.  The Jacobian follows from the Hellmann--Feynman theorem, so
    no finite-difference step is involved.  The starting guess is the
    leading-order transmon result

        E_C/h = f01 - f12,
        E_J/h = (f01 + E_C/h)**2 / (8 E_C/h),

    which the iteration then corrects for the full charge-basis spectrum.

    Parameters
    ----------
    f01_mhz
        Ground-to-first-excited transition frequency in MHz.
    f12_mhz
        First-to-second-excited transition frequency in MHz.  A transmon has
        ``0 < f12 < f01``; both conditions are required.
    n_cut
        Charge cutoff for the diagonalization.  The returned parameters satisfy
        the requested frequencies for this cutoff.  The result is converged
        when ``n_cut`` is large enough that levels 0, 1, and 2 no longer
        change; the default is sufficient for typical transmon parameters.  The
        returned frequencies always reproduce the request, so they do not
        reveal cutoff error: for a very small anharmonicity (large
        ``E_J/E_C``) increase ``n_cut`` until the energies stop changing.
    tol_mhz
        Convergence tolerance on each transition frequency, in MHz.
    max_iterations
        Maximum number of Newton iterations.

    Returns
    -------
    TransmonEnergies
        The recovered ``E_J/h`` and ``E_C/h`` plus the transition frequencies
        they produce.

    Raises
    ------
    TypeError
        If a frequency, ``n_cut``, ``max_iterations``, or ``tol_mhz`` has the
        wrong type.
    ValueError
        If a frequency is not finite or positive, if ``f12_mhz >= f01_mhz``
        (no transmon solution with ``E_C > 0``), if ``n_cut`` or
        ``max_iterations`` is not positive, if ``tol_mhz`` is not positive,
        or if the requested frequencies are too close or too large for a
        finite inversion.
    RuntimeError
        If the Newton iteration does not meet ``tol_mhz`` within
        ``max_iterations``, or if the solve cannot reduce its residual.
    """
    f01 = _as_finite_float(f01_mhz, "f01_mhz")
    f12 = _as_finite_float(f12_mhz, "f12_mhz")
    tol = _as_finite_float(tol_mhz, "tol_mhz")
    if f01 <= 0.0:
        raise ValueError("f01_mhz must be positive")
    if f12 <= 0.0:
        raise ValueError("f12_mhz must be positive")
    if f12 >= f01:
        raise ValueError(
            "f12_mhz must be below f01_mhz for a transmon "
            "(the anharmonicity f12 - f01 must be negative)"
        )
    if isinstance(n_cut, bool) or not isinstance(n_cut, (int, np.integer)):
        raise TypeError("n_cut must be a positive integer")
    if int(n_cut) <= 0:
        raise ValueError("n_cut must be a positive integer")
    if isinstance(max_iterations, bool) or not isinstance(
        max_iterations, (int, np.integer)
    ):
        raise TypeError("max_iterations must be a positive integer")
    if int(max_iterations) <= 0:
        raise ValueError("max_iterations must be a positive integer")
    if tol <= 0.0:
        raise ValueError("tol_mhz must be positive")

    cutoff = int(n_cut)
    target = np.array([f01, f12], dtype=float)

    # Leading-order transmon inversion as the starting guess.
    e_c = f01 - f12
    try:
        e_j = (f01 + e_c) ** 2 / (8.0 * e_c)
    except OverflowError as exc:
        raise ValueError(
            "the requested frequencies are too large for a finite transmon "
            "inversion"
        ) from exc
    if not (
        math.isfinite(e_c) and math.isfinite(e_j) and e_c > 0.0 and e_j > 0.0
    ):
        raise ValueError(
            "the requested frequencies are too close for a finite transmon "
            "inversion"
        )

    residual_norm = math.inf
    for _ in range(int(max_iterations)):
        frequencies, jacobian = _frequencies_and_jacobian(e_c, e_j, cutoff)
        residual = frequencies - target
        residual_norm = float(np.max(np.abs(residual)))
        if residual_norm <= tol:
            return TransmonEnergies(
                E_J_h_mhz=float(e_j),
                E_C_h_mhz=float(e_c),
                f01_mhz=float(frequencies[0]),
                f12_mhz=float(frequencies[1]),
            )

        try:
            step = np.linalg.solve(jacobian, -residual)
        except np.linalg.LinAlgError as exc:
            raise RuntimeError(
                "the transmon frequency Jacobian is singular; the requested "
                "frequencies do not define a well-conditioned inversion"
            ) from exc
        if not np.all(np.isfinite(step)):
            raise RuntimeError(
                "the transmon frequency inversion produced a non-finite step"
            )

        # Backtracking keeps the trial parameters physical and the residual
        # decreasing.  Near the solution the full Newton step is accepted.
        scale = 1.0
        for _ in range(60):
            trial_e_c = e_c + scale * step[0]
            trial_e_j = e_j + scale * step[1]
            if trial_e_c > 0.0 and trial_e_j > 0.0:
                trial = _frequencies_and_jacobian(
                    trial_e_c, trial_e_j, cutoff
                )[0]
                if float(np.max(np.abs(trial - target))) < residual_norm:
                    e_c, e_j = trial_e_c, trial_e_j
                    break
            scale *= 0.5
        else:
            raise RuntimeError(
                "the transmon frequency inversion could not reduce the "
                "residual; the solve is ill-conditioned or the tolerance is "
                "below the eigensolver precision"
            )

    raise RuntimeError(
        "the transmon frequency inversion did not converge within "
        f"max_iterations={int(max_iterations)}; last residual was "
        f"{residual_norm:g} MHz"
    )


def _frequencies_and_jacobian(
    E_C_h_mhz: float, E_J_h_mhz: float, n_cut: int
) -> tuple[np.ndarray, np.ndarray]:
    """Transitions in MHz and their Jacobian with respect to E_C/h, E_J/h."""
    circuit = Circuit(
        E_C_h_mhz=E_C_h_mhz,
        E_J_h_mhz=E_J_h_mhz,
        resonator_freq_mhz=0.0,
        drive_freq_mhz=0.0,
        N_g=0.0,
        n_cut=n_cut,
    )
    basis = build_basis(circuit)
    energies = basis.energies
    frequencies = np.array(
        [energies[1] - energies[0], energies[2] - energies[1]], dtype=float
    ) / _TWO_PI_MHZ_TO_RAD_PER_NS

    vectors = basis.eigenvectors
    charge_squared = (vectors**2).T @ ((basis.charges - basis.N_g) ** 2)
    # <k|a + a^dagger|k> = 2 sum_n v_nk v_(n+1)k.
    hopping = 2.0 * (vectors[:-1, :] * vectors[1:, :]).sum(axis=0)

    # d E_k / d E_C = 4 <(n - N_g)^2>_k and
    # d E_k / d E_J = -0.5 <a + a^dagger>_k, both by Hellmann--Feynman.
    jacobian = np.array(
        [
            [
                4.0 * (charge_squared[1] - charge_squared[0]),
                -0.5 * (hopping[1] - hopping[0]),
            ],
            [
                4.0 * (charge_squared[2] - charge_squared[1]),
                -0.5 * (hopping[2] - hopping[1]),
            ],
        ],
        dtype=float,
    )
    return frequencies, jacobian
