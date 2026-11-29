import numpy as np
import pytest

from readout_solver_tools import (
    Circuit,
    FixedStep,
    PulseSegment,
    build_basis,
    coupling_from_chi_estimate,
    midpoint_drive_freq_estimate,
    simulate,
)
from readout_solver_tools.core import _TWO_PI_MHZ_TO_RAD_PER_NS


def _circuit(**overrides):
    values = dict(
        E_C_h_mhz=200.0,
        E_J_h_mhz=20000.0,
        resonator_freq_mhz=7000.0,
        drive_freq_mhz=6900.0,  # irrelevant to the estimate
        coupling_mhz=50.0,
        kappa_mhz=10.0,
        N_g=0.0,
        n_cut=10,
    )
    values.update(overrides)
    return Circuit(**values)


def test_midpoint_without_coupling_is_bare_resonator():
    estimate = midpoint_drive_freq_estimate(_circuit(coupling_mhz=0.0))
    assert estimate.resonator_freq_mhz == 7000.0
    assert estimate.shift_level0_mhz == 0.0
    assert estimate.shift_level1_mhz == 0.0
    assert estimate.midpoint_freq_mhz == 7000.0


def test_midpoint_ignores_drive_frequency():
    low = midpoint_drive_freq_estimate(_circuit(drive_freq_mhz=6100.0))
    high = midpoint_drive_freq_estimate(_circuit(drive_freq_mhz=7300.0))
    assert low == high


def test_midpoint_matches_explicit_second_order_sums():
    circuit = _circuit(N_g=0.17, n_cut=18)
    basis = build_basis(circuit)
    charges = basis.charges - circuit.N_g
    q_matrix = basis.eigenvectors.T @ (charges[:, None] * basis.eigenvectors)

    expected = []
    for j in (0, 1):
        total = 0.0
        for k in range(basis.energies.size):
            if k == j:
                continue
            d_mhz = (
                basis.energies[j] - basis.energies[k]
            ) / _TWO_PI_MHZ_TO_RAD_PER_NS
            f_r = circuit.resonator_freq_mhz
            total += abs(q_matrix[j, k]) ** 2 * (
                1.0 / (d_mhz + f_r) + 1.0 / (d_mhz - f_r)
            )
        expected.append(circuit.coupling_mhz**2 * total)

    estimate = midpoint_drive_freq_estimate(circuit)
    assert estimate.shift_level0_mhz == pytest.approx(
        expected[0], rel=1e-12, abs=0.0
    )
    assert estimate.shift_level1_mhz == pytest.approx(
        expected[1], rel=1e-12, abs=0.0
    )
    assert estimate.midpoint_freq_mhz == pytest.approx(
        circuit.resonator_freq_mhz + 0.5 * (expected[0] + expected[1]),
        rel=1e-12,
        abs=0.0,
    )


def test_midpoint_shift_ordering_and_cutoff_convergence():
    # With the resonator above the qubit the dressed |0> resonance is pulled
    # up more than the dressed |1> resonance.
    estimate = midpoint_drive_freq_estimate(_circuit())
    assert estimate.shift_level0_mhz > estimate.shift_level1_mhz > 0.0
    assert estimate.midpoint_freq_mhz > estimate.resonator_freq_mhz

    # Summing over all retained levels must be converged at this cutoff.
    coarse = midpoint_drive_freq_estimate(_circuit(n_cut=10))
    fine = midpoint_drive_freq_estimate(_circuit(n_cut=24))
    assert coarse.shift_level0_mhz == pytest.approx(
        fine.shift_level0_mhz, rel=0.0, abs=1e-6
    )
    assert coarse.shift_level1_mhz == pytest.approx(
        fine.shift_level1_mhz, rel=0.0, abs=1e-6
    )


def test_coupling_from_chi_inverts_second_order_sum():
    for n_g in (0.0, 0.17, 0.4):
        circuit = _circuit(N_g=n_g, n_cut=18)
        estimate = midpoint_drive_freq_estimate(circuit)
        chi = 0.5 * (estimate.shift_level1_mhz - estimate.shift_level0_mhz)

        recovered = coupling_from_chi_estimate(circuit, chi)
        assert recovered == pytest.approx(
            circuit.coupling_mhz, rel=1e-12, abs=0.0
        )

        # Feeding the recovered coupling back must reproduce the estimate.
        check = midpoint_drive_freq_estimate(
            _circuit(N_g=n_g, n_cut=18, coupling_mhz=recovered)
        )
        assert check.shift_level0_mhz == pytest.approx(
            estimate.shift_level0_mhz, rel=1e-12, abs=1e-15
        )
        assert check.shift_level1_mhz == pytest.approx(
            estimate.shift_level1_mhz, rel=1e-12, abs=1e-15
        )
        assert check.midpoint_freq_mhz == pytest.approx(
            estimate.midpoint_freq_mhz, rel=1e-12, abs=1e-15
        )


def test_coupling_from_chi_ignores_circuit_coupling():
    circuit = _circuit(N_g=0.17, n_cut=18)
    estimate = midpoint_drive_freq_estimate(circuit)
    chi = 0.5 * (estimate.shift_level1_mhz - estimate.shift_level0_mhz)

    low = coupling_from_chi_estimate(
        _circuit(N_g=0.17, n_cut=18, coupling_mhz=1.0), chi
    )
    high = coupling_from_chi_estimate(
        _circuit(N_g=0.17, n_cut=18, coupling_mhz=80.0), chi
    )
    assert low == high


def test_coupling_from_chi_zero_and_invalid_inputs():
    circuit = _circuit()
    estimate = midpoint_drive_freq_estimate(circuit)
    chi = 0.5 * (estimate.shift_level1_mhz - estimate.shift_level0_mhz)
    # The level-1 shift is below the level-0 shift, so chi is negative.
    assert chi < 0.0

    zero = coupling_from_chi_estimate(circuit, 0.0)
    assert zero == 0.0
    assert not np.signbit(zero)

    with pytest.raises(ValueError):
        coupling_from_chi_estimate(circuit, -chi)
    with pytest.raises(ValueError):
        coupling_from_chi_estimate(circuit, chi * 1e308)
    with pytest.raises(ValueError):
        coupling_from_chi_estimate(circuit, float("nan"))
    with pytest.raises(ValueError):
        coupling_from_chi_estimate(circuit, float("inf"))
    with pytest.raises(TypeError):
        coupling_from_chi_estimate(circuit, True)
    with pytest.raises(TypeError):
        coupling_from_chi_estimate(circuit, "0.5")


def test_midpoint_matches_simulated_peak_photon_crossing():
    # Weak drive, equal linewidths.  The peak photon numbers of the two
    # initial states cross near the estimated midpoint frequency.
    base = dict(
        E_C_h_mhz=200.0,
        E_J_h_mhz=20000.0,
        resonator_freq_mhz=7000.0,
        coupling_mhz=20.0,
        kappa_mhz=10.0,
        N_g=0.0,
        n_cut=10,
    )
    estimate = midpoint_drive_freq_estimate(Circuit(drive_freq_mhz=7000.0, **base))
    segments = [PulseSegment(amplitude_mhz=1.0, phase_rad=0.0, duration_ns=200.0)]

    def peak_difference(freq_mhz):
        circuit = Circuit(drive_freq_mhz=freq_mhz, **base)
        peak0 = simulate(circuit, segments, FixedStep(0.01), initial=0).peak_photons
        peak1 = simulate(circuit, segments, FixedStep(0.01), initial=1).peak_photons
        return peak0 - peak1

    lo = estimate.midpoint_freq_mhz - 2.0
    hi = estimate.midpoint_freq_mhz + 2.0
    assert peak_difference(lo) < 0.0
    assert peak_difference(hi) > 0.0
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        if peak_difference(mid) < 0.0:
            lo = mid
        else:
            hi = mid
    crossing = 0.5 * (lo + hi)

    distance = abs(crossing - estimate.midpoint_freq_mhz)
    assert distance < 0.005
    # The estimate must be much better than driving at the bare resonator.
    assert distance < 0.2 * abs(crossing - base["resonator_freq_mhz"])


def test_resonant_resonator_is_rejected_and_uncoupled_result_is_finite():
    probe = _circuit()
    basis = build_basis(probe)
    f_01_mhz = (basis.energies[1] - basis.energies[0]) / _TWO_PI_MHZ_TO_RAD_PER_NS

    with pytest.raises(ValueError):
        midpoint_drive_freq_estimate(_circuit(resonator_freq_mhz=f_01_mhz))
    with pytest.raises(ValueError):
        coupling_from_chi_estimate(
            _circuit(resonator_freq_mhz=f_01_mhz), -0.1
        )

    # Without coupling the shifts are exactly zero, even on resonance.
    estimate = midpoint_drive_freq_estimate(
        _circuit(resonator_freq_mhz=f_01_mhz, coupling_mhz=0.0)
    )
    assert estimate.shift_level0_mhz == 0.0
    assert estimate.shift_level1_mhz == 0.0
    assert estimate.midpoint_freq_mhz == f_01_mhz
