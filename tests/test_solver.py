import math
import sys
import warnings

import numpy as np
import pytest
from scipy.integrate import quad

from readout_solver_tools import (
    Circuit,
    Convergence,
    FixedStep,
    PulseSegment,
    analytic_drive_only,
    build_basis,
    simulate,
    simulate_unsplit,
    validated_max_step_ns,
)
from readout_solver_tools import core
from readout_solver_tools.core import (
    _DriveResponse,
    _static_propagator,
    _TWO_PI_MHZ_TO_RAD_PER_NS,
)


def _circuit(**overrides):
    values = dict(
        E_C_h_mhz=300.0,
        E_J_h_mhz=8000.0,
        resonator_freq_mhz=6500.0,
        drive_freq_mhz=6500.0,
        coupling_mhz=0.0,
        kappa_mhz=2.0,
        N_g=0.05,
        n_cut=12,
    )
    values.update(overrides)
    return Circuit(**values)


@pytest.mark.parametrize("accuracy,trace,resonator_mhz", [
    (FixedStep(0.02), True, 6400.0),
    (FixedStep(0.02), False, 0.002),  # small gamma*h branch
    (Convergence(0.001, 1.e-5, 1.e-5, 4), True, 6400.0),
])
def test_native_backend_matches_numba(accuracy, trace, resonator_mhz):
    pytest.importorskip("readout_solver_tools._native")
    circuit = _circuit(n_cut=4, N_g=0.27, coupling_mhz=61.0,
                       resonator_freq_mhz=resonator_mhz, kappa_mhz=0.001)
    initial = np.zeros(9, dtype=complex)
    initial[:2] = [1 / np.sqrt(2), 1j / np.sqrt(2)]
    args = circuit, [(53., 0.4, 0.1513), (0., 0., 0.11)], accuracy, initial
    expected = simulate(*args, collect_trace=trace)
    # The circuit is small enough that the whole matrix is inside the band, so
    # this also asserts that the native kernel really ran.
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        actual = simulate(*args, backend="c", collect_trace=trace)
    for name in ("final_charge_state", "final_eigen_amplitudes", "populations",
                 "final_alpha", "peak_photons"):
        np.testing.assert_allclose(getattr(actual, name), getattr(expected, name),
                                   rtol=1e-10, atol=1e-12)
    assert actual.final_step_cap_ns == expected.final_step_cap_ns
    assert actual.converged == expected.converged
    if trace:
        np.testing.assert_array_equal(actual.times_ns, expected.times_ns)
        np.testing.assert_allclose(actual.alpha, expected.alpha, rtol=1e-10, atol=1e-12)
    else:
        assert actual.times_ns is actual.alpha is None


@pytest.mark.parametrize("step", [0.01, 0.5])
def test_native_backend_against_dense_numba(step):
    pytest.importorskip("readout_solver_tools._native")
    circuit = _circuit(n_cut=20, E_J_h_mhz=20000., N_g=0.38, coupling_mhz=61.)
    args = circuit, [(53., .4, 2.517), (-18., .1, 5.003)], FixedStep(step)
    dense = simulate(*args, collect_trace=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # fallback on 0.5
        band = simulate(*args, backend="c", collect_trace=True)
    for name in ("final_charge_state", "populations", "peak_photons", "final_alpha"):
        np.testing.assert_allclose(getattr(band, name), getattr(dense, name),
                                   atol=1e-10, rtol=0)
    np.testing.assert_allclose(band.alpha, dense.alpha, atol=1e-10, rtol=0)


def test_band_gate_follows_step_size():
    circuit = _circuit(n_cut=20, E_J_h_mhz=20000.)
    basis = build_basis(circuit)
    charges = basis.charges - circuit.N_g
    fine_error = core._band_only_error(_static_propagator(basis, 0.01), charges)
    coarse_error = core._band_only_error(_static_propagator(basis, 0.5), charges)
    assert fine_error <= core._BAND_ROW_TOL
    assert coarse_error > core._BAND_ROW_TOL
    # The native rotation needs unit-spaced charges.
    assert core._band_only_error(
        _static_propagator(basis, 0.01), charges + 0.3 * np.arange(charges.size)
    ) is None


def test_c_backend_warns_when_it_falls_back():
    pytest.importorskip("readout_solver_tools._native")
    args = _circuit(n_cut=20, E_J_h_mhz=20000.), [(53., .4, 2.517)], FixedStep(0.5)
    with pytest.warns(RuntimeWarning, match="fell back to the dense Numba kernel"):
        simulate(*args, backend="c")


def test_c_backend_requires_its_extension(monkeypatch):
    import readout_solver_tools

    # A ``None`` entry makes importing the extension fail, which is what a
    # build without a C compiler produces.
    monkeypatch.setitem(sys.modules, "readout_solver_tools._native", None)
    monkeypatch.delattr(readout_solver_tools, "_native", raising=False)
    # The missing extension is reported before the band screen can fall back.
    args = _circuit(), [(53., .4, 2.517)], FixedStep(0.5)
    with pytest.raises(ImportError, match="optional native extension"):
        simulate(*args, backend="c")


def test_unknown_backend_is_rejected():
    args = _circuit(), [(53., .4, 2.517)], FixedStep(0.5)
    with pytest.raises(ValueError, match="backend must be"):
        simulate(*args, backend="cuda")


def test_drive_response_against_quadrature():
    circuit = _circuit(
        resonator_freq_mhz=7000.0,
        drive_freq_mhz=6500.0,
        kappa_mhz=1.5,
        N_g=0.17,
    )
    segments = [
        PulseSegment(50.0, 0.1, 0.7),
        PulseSegment(30.0, -0.4, 0.9),
        PulseSegment(0.0, 0.0, 0.3),
    ]
    gamma = 1j * circuit.omega_r + 0.5 * circuit.kappa
    drive = _DriveResponse(segments, circuit.omega_d, gamma)
    knots = drive.t_knots
    scale = _TWO_PI_MHZ_TO_RAD_PER_NS

    def segment_at(t):
        k = int(np.searchsorted(knots, t, side="right") - 1)
        return segments[min(max(k, 0), len(segments) - 1)]

    def forcing(s):
        seg = segment_at(s)
        return (
            seg.amplitude_mhz
            * scale
            * np.cos(circuit.omega_d * s + seg.phase_rad)
        )

    for t in (0.1, knots[1], 0.75, knots[2], 1.8, knots[-1]):
        def integrand(s):
            return forcing(s) * np.exp(-gamma * (t - s))

        expected = quad(
            lambda s: integrand(s).real, 0.0, t, epsabs=1e-11, limit=200
        )[0] + 1j * quad(
            lambda s: integrand(s).imag, 0.0, t, epsabs=1e-11, limit=200
        )[0]
        assert abs(drive.a_d(t) - expected) < 2e-10

    sample_times = np.array([0.0, 0.1, knots[1], 0.75, knots[2], 1.9])
    assert np.allclose(
        drive.a_d_array(sample_times),
        [drive.a_d(float(t)) for t in sample_times],
        rtol=0.0,
        atol=1e-14,
    )
    assert np.allclose(
        drive.integral_a_d_array(sample_times),
        [drive.integral_a_d(float(t)) for t in sample_times],
        rtol=0.0,
        atol=1e-14,
    )

    zero_gamma_drive = _DriveResponse(segments, circuit.omega_d, 0.0j)
    assert np.allclose(
        zero_gamma_drive.a_d_array(sample_times),
        [zero_gamma_drive.a_d(float(t)) for t in sample_times],
        rtol=0.0,
        atol=1e-14,
    )
    assert np.allclose(
        zero_gamma_drive.integral_a_d_array(sample_times),
        [zero_gamma_drive.integral_a_d(float(t)) for t in sample_times],
        rtol=0.0,
        atol=1e-14,
    )

    # The accumulated drive phase must differentiate to Im(a_d).
    for t in (0.2, 0.7, 1.2, 1.9):
        h = 1e-6
        derivative = (
            drive.integral_a_d(t + h) - drive.integral_a_d(t - h)
        ) / (2.0 * h)
        assert abs(derivative - drive.a_d(t)) < 1e-7


def test_g_zero_phase_change_matches_analytic_and_preserves_populations():
    circuit = _circuit(
        coupling_mhz=0.0,
        resonator_freq_mhz=7000.0,
        drive_freq_mhz=6800.0,
        kappa_mhz=1.5,
        N_g=0.12,
    )
    segments = [PulseSegment(25.0, 0.0, 1.2), PulseSegment(15.0, 1.1, 0.8)]
    result = simulate(
        circuit,
        segments,
        FixedStep(0.005),
        initial=0,
        collect_trace=True,
    )

    assert np.isclose(result.populations[0], 1.0, atol=1e-20)
    assert np.all(result.populations[1:] < 1e-18)
    assert np.isclose(np.sum(result.populations), 1.0, atol=1e-12)

    expected_alpha = analytic_drive_only(circuit, segments, result.times_ns)
    assert np.max(np.abs(result.alpha - expected_alpha)) < 1e-11

    assert result.times_ns[0] == 0.0
    assert result.times_ns[-1] == pytest.approx(2.0)

    midpoints = 0.5 * (result.times_ns[:-1] + result.times_ns[1:])
    sample_times = np.concatenate((result.times_ns, midpoints))
    expected_sampled_peak = float(
        np.max(np.abs(analytic_drive_only(circuit, segments, sample_times)) ** 2)
    )
    assert result.peak_photons == pytest.approx(
        expected_sampled_peak, rel=0.0, abs=1e-14
    )
    assert result.peak_abs_alpha == pytest.approx(
        math.sqrt(result.peak_photons), rel=0.0, abs=1e-15
    )


def test_sampled_peak_converges_when_step_is_halved():
    circuit = _circuit(
        coupling_mhz=0.0,
        resonator_freq_mhz=6500.0,
        drive_freq_mhz=6500.0,
        kappa_mhz=25.0,
        N_g=0.0,
    )
    segments = [PulseSegment(60.0, 0.0, 0.05), PulseSegment(0.0, 0.0, 1.0)]
    times = np.linspace(0.0, 1.05, 2000001)
    true_peak = float(
        np.max(np.abs(analytic_drive_only(circuit, segments, times)) ** 2)
    )

    coarse = simulate(circuit, segments, FixedStep(0.05), initial=0)
    fine = simulate(circuit, segments, FixedStep(0.025), initial=0)
    coarse_error = abs(coarse.peak_photons - true_peak) / true_peak
    fine_error = abs(fine.peak_photons - true_peak) / true_peak

    # The true maximum lies between the coarse sample times.  Halving the step
    # must bring the sampled peak within a tolerance appropriate for the run.
    assert coarse_error > 2e-2
    assert fine_error < 2e-3
    assert fine_error < coarse_error / 10.0


def test_trace_collection_does_not_change_result():
    circuit = _circuit(coupling_mhz=70.0, drive_freq_mhz=6400.0, N_g=0.2)
    segments = [PulseSegment(60.0, 0.0, 0.7), PulseSegment(30.0, 0.8, 0.5)]
    fixed = FixedStep(0.005)

    no_trace = simulate(circuit, segments, fixed, initial=0, collect_trace=False)
    with_trace = simulate(circuit, segments, fixed, initial=0, collect_trace=True)

    assert np.array_equal(no_trace.populations, with_trace.populations)
    assert no_trace.peak_photons == with_trace.peak_photons
    assert with_trace.times_ns[0] == 0.0
    assert with_trace.times_ns[-1] == pytest.approx(1.2)
    assert len(with_trace.times_ns) == len(with_trace.alpha)


def test_trace_does_not_force_segment_boundaries_onto_grid():
    circuit = _circuit(coupling_mhz=40.0)
    segments = [PulseSegment(30.0, 0.0, 0.3), PulseSegment(20.0, 0.5, 0.5)]
    result = simulate(
        circuit, segments, FixedStep(0.19), initial=0, collect_trace=True
    )
    # T / dt rounds up to five steps of 0.16 ns, so 0.3 lies strictly inside
    # the second step.
    assert len(result.times_ns) == 6
    assert 0.3 not in result.times_ns
    assert np.allclose(np.diff(result.times_ns), 0.16, rtol=0.0, atol=1e-15)


def test_convergence_trace_on_off_agreement():
    circuit = _circuit(coupling_mhz=70.0, drive_freq_mhz=6500.0, N_g=0.1)
    segments = [PulseSegment(55.0, 0.0, 0.5), PulseSegment(25.0, 0.7, 0.3)]
    criteria = Convergence(
        initial_dt_ns=0.005,
        population_tol=1e-5,
        photon_tol=1e-7,
        max_refinements=4,
    )
    no_trace = simulate(circuit, segments, criteria, initial=0, collect_trace=False)
    with_trace = simulate(circuit, segments, criteria, initial=0, collect_trace=True)
    assert no_trace.converged == with_trace.converged
    assert no_trace.refinement_count == with_trace.refinement_count
    assert no_trace.population_change == with_trace.population_change
    assert no_trace.photon_change == with_trace.photon_change
    assert np.array_equal(no_trace.populations, with_trace.populations)
    assert no_trace.peak_photons == with_trace.peak_photons
    assert np.allclose(with_trace.alpha[-1], with_trace.final_alpha)
    deltas = np.diff(with_trace.times_ns)
    assert np.allclose(deltas, deltas[0], rtol=0.0, atol=1e-15)


@pytest.mark.parametrize("N_g", [-0.5, 0.5])
def test_gate_charge_endpoints(N_g):
    circuit = _circuit(N_g=N_g, coupling_mhz=60.0)
    segments = [PulseSegment(50.0, 0.1, 0.4), PulseSegment(30.0, 0.8, 0.3)]
    result = simulate(circuit, segments, FixedStep(0.005), initial=0)
    assert np.isclose(np.sum(result.populations), 1.0, atol=1e-11)
    assert result.populations[0] > 0.99
    assert result.basis.charges[0] == -circuit.n_cut
    assert result.basis.charges[-1] == circuit.n_cut

    with pytest.raises(ValueError):
        Circuit(
            E_C_h_mhz=300.0,
            E_J_h_mhz=8000.0,
            resonator_freq_mhz=6500.0,
            drive_freq_mhz=6500.0,
            N_g=N_g + (0.01 if N_g > 0 else -0.01),
            n_cut=12,
        )


def test_charge_cutoff_refinement():
    base = dict(
        E_C_h_mhz=300.0,
        E_J_h_mhz=8000.0,
        resonator_freq_mhz=6500.0,
        drive_freq_mhz=6400.0,
        coupling_mhz=60.0,
        kappa_mhz=2.0,
        N_g=0.2,
    )
    segments = [PulseSegment(60.0, 0.0, 0.7), PulseSegment(30.0, 0.8, 0.5)]
    coarse = simulate(
        Circuit(**base, n_cut=10), segments, FixedStep(0.005), initial=0
    )
    fine = simulate(
        Circuit(**base, n_cut=16), segments, FixedStep(0.005), initial=0
    )

    assert max(coarse.edge_populations) < 1e-15
    assert max(fine.edge_populations) < 1e-30
    assert np.max(np.abs(coarse.populations[:10] - fine.populations[:10])) < 1e-10
    assert abs(coarse.peak_photons - fine.peak_photons) < 1e-12


@pytest.mark.parametrize(
    "circuit, segments",
    [
        (
            _circuit(
                E_J_h_mhz=8000.0,
                resonator_freq_mhz=6500.0,
                drive_freq_mhz=6500.0,
                coupling_mhz=80.0,
                kappa_mhz=2.0,
                N_g=0.05,
            ),
            [PulseSegment(70.0, 0.0, 0.8), PulseSegment(45.0, 0.6, 0.6)],
        ),
        (
            _circuit(
                E_J_h_mhz=9000.0,
                resonator_freq_mhz=7200.0,
                drive_freq_mhz=6800.0,
                coupling_mhz=70.0,
                kappa_mhz=1.0,
                N_g=0.3,
            ),
            [PulseSegment(55.0, 0.2, 0.9), PulseSegment(35.0, -0.9, 0.7)],
        ),
    ],
    ids=["resonant", "dispersive"],
)
def test_coupled_pulses_against_unsplit_reference(circuit, segments):
    reference = simulate_unsplit(
        circuit,
        segments,
        initial=0,
        rtol=1e-10,
        atol=1e-12,
        max_step_ns=0.002,
    )
    split = simulate(
        circuit,
        segments,
        FixedStep(0.0025),
        initial=0,
    )

    assert np.max(np.abs(split.populations - reference.populations)) < 5e-8
    assert abs(split.peak_photons - reference.peak_photons) < 1e-6


def test_second_order_strang_refinement():
    circuit = _circuit(
        E_J_h_mhz=8000.0,
        resonator_freq_mhz=6500.0,
        drive_freq_mhz=6500.0,
        coupling_mhz=80.0,
        kappa_mhz=2.0,
        N_g=0.05,
    )
    segments = [PulseSegment(70.0, 0.0, 1.0)]
    reference = simulate(
        circuit,
        segments,
        FixedStep(0.00015625),
        initial=0,
    )
    errors = []
    for dt in (0.01, 0.005, 0.0025):
        run = simulate(
            circuit,
            segments,
            FixedStep(dt),
            initial=0,
        )
        errors.append(float(np.linalg.norm(run.populations - reference.populations)))

    slopes = [math.log2(errors[i - 1] / errors[i]) for i in range(1, len(errors))]
    assert all(slope > 1.85 for slope in slopes)


def test_carrier_synchronous_grid_can_miss_driven_transition():
    probe = _circuit(n_cut=12)
    probe_basis = build_basis(probe)
    omega_01 = float(probe_basis.energies[1] - probe_basis.energies[0])
    f_01_mhz = omega_01 / (2.0 * math.pi * 1e-3)

    circuit = Circuit(
        E_C_h_mhz=300.0,
        E_J_h_mhz=8000.0,
        resonator_freq_mhz=f_01_mhz,
        drive_freq_mhz=f_01_mhz,
        coupling_mhz=50.0,
        kappa_mhz=1.0,
        N_g=0.0,
        n_cut=12,
    )
    carrier_period = 2.0 * math.pi / circuit.omega_d
    segments = [PulseSegment(1.0, 0.0, 8.0 * carrier_period)]
    cap = validated_max_step_ns(circuit, segments, 0)

    reference = simulate(
        circuit,
        segments,
        FixedStep(cap / 16.0),
        initial=0,
    )
    synchronous = simulate(
        circuit,
        segments,
        FixedStep(4.0 * carrier_period),
        initial=0,
    )
    at_cap = simulate(
        circuit, segments, FixedStep(cap), initial=0
    )

    assert abs(synchronous.populations[1] - reference.populations[1]) > 1e-7
    assert abs(at_cap.populations[1] - reference.populations[1]) < 1e-7
    assert abs(at_cap.peak_photons - reference.peak_photons) < 1e-7


def test_validated_cap_on_nonsynchronous_grid_matches_reference():
    circuit = _circuit(
        E_J_h_mhz=8000.0,
        resonator_freq_mhz=6500.0,
        drive_freq_mhz=6500.0,
        coupling_mhz=80.0,
        kappa_mhz=2.0,
        N_g=0.05,
    )
    segments = [PulseSegment(70.0, 0.0, 0.8), PulseSegment(45.0, 0.6, 0.6)]
    cap = validated_max_step_ns(circuit, segments, 0)

    carrier_period = 2.0 * math.pi / abs(circuit.omega_d)
    synchronous_distance = abs((cap % carrier_period) / carrier_period)
    assert min(synchronous_distance, 1.0 - synchronous_distance) > 1e-3

    reference = simulate_unsplit(
        circuit,
        segments,
        initial=0,
        rtol=1e-10,
        atol=1e-12,
        max_step_ns=0.002,
    )
    at_cap = simulate(circuit, segments, FixedStep(cap), initial=0)
    assert np.max(np.abs(at_cap.populations - reference.populations)) < 2e-7
    assert abs(at_cap.peak_photons - reference.peak_photons) < 5e-7


def test_convergence_mode_and_refinement_limit_failure():
    circuit = _circuit(coupling_mhz=80.0, drive_freq_mhz=6500.0)
    segments = [PulseSegment(70.0, 0.0, 0.6)]

    cap = validated_max_step_ns(circuit, segments, 0)
    assert cap > 0.0
    assert cap != pytest.approx(2.0 * math.pi / circuit.omega_d)

    result = simulate(
        circuit,
        segments,
        Convergence(
            initial_dt_ns=0.005,
            population_tol=1e-5,
            photon_tol=1e-7,
            max_refinements=5,
        ),
        initial=0,
    )
    assert result.converged is True
    assert result.refinement_count is not None and result.refinement_count >= 1
    assert result.final_step_cap_ns <= result.initial_step_cap_ns
    assert result.initial_step_cap_ns == pytest.approx(
        result.final_step_cap_ns * 2 ** result.refinement_count, rel=1e-12
    )
    assert result.population_change <= 1e-5
    assert result.photon_change <= 1e-7

    with pytest.warns(RuntimeWarning):
        failed = simulate(
            circuit,
            segments,
            Convergence(
                initial_dt_ns=0.02,
                population_tol=1e-30,
                photon_tol=1e-12,
                max_refinements=1,
            ),
            initial=0,
        )
    assert failed.converged is False
    assert failed.refinement_count == 1
    assert failed.population_change > 1e-30


def test_fixed_step_uses_one_uniform_step_size():
    circuit = _circuit(coupling_mhz=40.0)
    segments = [PulseSegment(30.0, 0.0, 0.3), PulseSegment(20.0, 0.5, 0.5)]
    result = simulate(
        circuit, segments, FixedStep(0.007), initial=0, collect_trace=True
    )
    nsteps = math.ceil(0.8 / 0.007)
    step_ns = 0.8 / nsteps
    deltas = np.diff(result.times_ns)
    assert result.times_ns.size == nsteps + 1
    assert np.allclose(deltas, step_ns, rtol=0.0, atol=1e-15)
    assert np.max(deltas) <= 0.007 + 1e-14
    assert result.times_ns[0] == 0.0
    assert result.times_ns[-1] == pytest.approx(0.8)
    assert result.final_step_cap_ns == pytest.approx(step_ns, rel=0.0, abs=1e-15)
    assert result.dt_ns == pytest.approx(step_ns, rel=0.0, abs=1e-15)


def test_static_propagator_is_unitary_and_matches_eigenphases():
    circuit = _circuit()
    basis = build_basis(circuit)
    h = 0.0123
    propagator = _static_propagator(basis, h)

    identity = np.eye(propagator.shape[0], dtype=complex)
    assert np.max(np.abs(propagator.conj().T @ propagator - identity)) < 1e-12
    for level in range(5):
        evolved = propagator @ basis.eigenvectors[:, level]
        expected = (
            np.exp(-1j * basis.energies[level] * h) * basis.eigenvectors[:, level]
        )
        assert np.max(np.abs(evolved - expected)) < 1e-12


def test_initial_vector_and_basis_convention():
    circuit = _circuit(n_cut=10)
    basis = build_basis(circuit)
    for k in range(5):
        column = basis.eigenvectors[:, k]
        pivot = int(np.argmax(np.abs(column)))
        assert column[pivot] > 0.0

    # Check the tie handling at the symmetry point as well.
    endpoint_basis = build_basis(_circuit(N_g=0.5, n_cut=10))
    for k in range(5):
        column = endpoint_basis.eigenvectors[:, k]
        max_abs = np.max(np.abs(column))
        candidates = np.nonzero(np.abs(column) >= max_abs * (1.0 - 1e-12))[0]
        assert column[int(candidates[0])] > 0.0

    level = 2
    vector = np.zeros(2 * circuit.n_cut + 1, dtype=complex)
    vector[level] = 1.0
    via_level = simulate(
        circuit, [PulseSegment(20.0, 0.0, 0.1)], FixedStep(0.005), initial=level
    )
    via_vector = simulate(
        circuit, [PulseSegment(20.0, 0.0, 0.1)], FixedStep(0.005), initial=vector
    )
    assert np.allclose(via_level.populations, via_vector.populations, atol=1e-14)
    assert np.allclose(via_level.final_charge_state, via_vector.final_charge_state)

    with pytest.raises(ValueError):
        simulate(
            circuit,
            [PulseSegment(20.0, 0.0, 0.1)],
            FixedStep(0.005),
            initial=2.0 * vector,
        )


def test_analytic_small_damping_and_scalar_time():
    circuit = _circuit(
        coupling_mhz=0.0,
        resonator_freq_mhz=7000.0,
        drive_freq_mhz=6800.0,
        kappa_mhz=1e-9,
        N_g=0.1,
    )
    segments = [PulseSegment(25.0, 0.0, 0.5)]
    scalar = analytic_drive_only(circuit, segments, 0.5)
    array = analytic_drive_only(circuit, segments, np.array([0.5]))
    assert np.ndim(scalar) == 0
    assert np.allclose(scalar, array[0])

    result = simulate(circuit, segments, FixedStep(0.002), initial=0, collect_trace=True)
    expected = analytic_drive_only(circuit, segments, result.times_ns)
    assert np.max(np.abs(result.alpha - expected)) < 1e-12


def test_short_active_segment_is_not_falsely_converged():
    circuit = Circuit(
        E_C_h_mhz=5.0,
        E_J_h_mhz=100.0,
        resonator_freq_mhz=100.0,
        drive_freq_mhz=100.0,
        coupling_mhz=50.0,
        kappa_mhz=0.0,
        N_g=0.0,
        n_cut=10,
    )
    segments = [PulseSegment(0.0, 0.0, 10.0), PulseSegment(500.0, 0.0, 0.2)]
    with pytest.warns(RuntimeWarning, match="convergence tolerance was not reached"):
        result = simulate(
            circuit,
            segments,
            Convergence(0.454, 1e-12, 1e-12, 3),
            initial=0,
        )
    assert result.converged is False
    reference = simulate(circuit, segments, FixedStep(0.001), initial=0)
    assert np.max(np.abs(result.populations - reference.populations)) < 1e-9
    assert abs(result.peak_photons - reference.peak_photons) < 5e-8


def test_gamma_zero_edge_case():
    circuit = Circuit(
        E_C_h_mhz=300.0,
        E_J_h_mhz=8000.0,
        resonator_freq_mhz=0.0,
        drive_freq_mhz=6500.0,
        coupling_mhz=20.0,
        kappa_mhz=0.0,
        N_g=0.0,
        n_cut=8,
    )
    segments = [PulseSegment(20.0, 0.2, 0.1), PulseSegment(10.0, 0.8, 0.1)]
    result = simulate(
        circuit, segments, FixedStep(0.002), initial=0, collect_trace=True
    )
    reference = simulate_unsplit(
        circuit,
        segments,
        initial=0,
        rtol=1e-10,
        atol=1e-12,
        max_step_ns=0.001,
        peak_samples_per_period=64,
    )

    assert np.isclose(np.sum(result.populations), 1.0, atol=1e-12)
    assert np.max(np.abs(result.populations - reference.populations)) < 1e-12
    assert abs(result.peak_photons - reference.peak_photons) < 1e-11
    assert result.times_ns[-1] == pytest.approx(0.2)
    assert np.all(np.isfinite(result.alpha))


def test_peak_sampled_on_uniform_grid_matches_analytic():
    circuit = Circuit(
        E_C_h_mhz=300.0,
        E_J_h_mhz=8000.0,
        resonator_freq_mhz=6500.0,
        drive_freq_mhz=6500.0,
        coupling_mhz=0.0,
        kappa_mhz=1.0,
        N_g=0.0,
        n_cut=4,
    )
    segments = [PulseSegment(50.0, 0.0, 0.9), PulseSegment(0.0, 0.0, 0.1)]
    result = simulate(
        circuit,
        segments,
        FixedStep(0.15),
        initial=0,
        collect_trace=True,
    )
    midpoints = 0.5 * (result.times_ns[:-1] + result.times_ns[1:])
    sample_times = np.concatenate((result.times_ns, midpoints))
    expected_sampled_peak = float(
        np.max(np.abs(analytic_drive_only(circuit, segments, sample_times)) ** 2)
    )

    # With h = 1/7 ns the drive-off boundary at 0.9 ns is neither a step
    # endpoint nor a midpoint, so the sampled peak misses the true maximum.
    assert 0.9 not in result.times_ns
    assert not np.any(np.isclose(midpoints, 0.9, rtol=0.0, atol=1e-14))
    assert result.peak_photons == pytest.approx(
        expected_sampled_peak, rel=0.0, abs=1e-10
    )
    dense_peak = float(
        np.max(
            np.abs(
                analytic_drive_only(circuit, segments, np.linspace(0.0, 1.0, 200001))
            )
            ** 2
        )
    )
    assert result.peak_photons < dense_peak


def test_input_validation():
    with pytest.raises(ValueError):
        PulseSegment(10.0, 0.0, 0.0)
    with pytest.raises(ValueError):
        FixedStep(0.0)
    with pytest.raises(TypeError):
        FixedStep("0.1")
    with pytest.raises(TypeError):
        FixedStep(True)
    with pytest.raises(ValueError):
        Convergence(0.1, 1e-6, 1e-6, 0)
    with pytest.raises(ValueError):
        simulate(
            _circuit(n_cut=0),
            [PulseSegment(10.0, 0.0, 0.1)],
            FixedStep(0.01),
        )
    with pytest.raises(ValueError):
        simulate(_circuit(), [], FixedStep(0.01))
