import numpy as np
import pytest

from readout_solver_tools import (
    Circuit,
    FixedStep,
    PulseSegment,
    find_ringdown_amplitude,
    simulate,
)


ACTIVE_NS = 50.0
IDLE_NS = 50.0
DT_NS = 0.01


def _circuit(**overrides):
    values = dict(
        E_C_h_mhz=200.0,
        E_J_h_mhz=20000.0,
        resonator_freq_mhz=7000.0,
        drive_freq_mhz=7000.0,
        coupling_mhz=50.0,
        kappa_mhz=10.0,
        N_g=0.0,
        n_cut=12,
    )
    values.update(overrides)
    return Circuit(**values)


def _segments(amplitude_mhz):
    return [
        PulseSegment(amplitude_mhz, 0.0, ACTIVE_NS),
        PulseSegment(0.0, 0.0, IDLE_NS),
    ]


def _calibrate(**overrides):
    values = dict(
        lower_mhz=100.0,
        upper_mhz=300.0,
        active_ns=ACTIVE_NS,
        idle_ns=IDLE_NS,
        dt_ns=DT_NS,
        amplitude_tol_mhz=1e-3,
    )
    values.update(overrides)
    return find_ringdown_amplitude(_circuit(), **values)


def test_calibration_finds_target_population():
    result = _calibrate()

    assert result.converged is True
    assert result.initial_level == 0
    assert result.target_population == 0.99
    assert 100.0 <= result.amplitude_mhz <= 300.0
    assert result.bracket_mhz[1] - result.bracket_mhz[0] <= 1e-3
    assert result.final_population == pytest.approx(0.99, abs=1e-5)
    assert result.iterations == len(result.evaluations) - 2
    assert result.evaluations[0].amplitude_mhz == 100.0
    assert result.evaluations[1].amplitude_mhz == 300.0
    assert result.step_check_population_change is None
    assert result.step_check_converged is None
    assert result.step_check_evaluation is None
    for evaluation in result.evaluations:
        assert evaluation.populations.shape == result.populations.shape
        assert np.sum(evaluation.populations) == pytest.approx(1.0, abs=1e-10)
        assert evaluation.peak_photons >= 0.0
        assert evaluation.step_ns > 0.0

    populations_by_amplitude = {
        evaluation.amplitude_mhz: evaluation.populations
        for evaluation in result.evaluations
    }
    assert populations_by_amplitude[result.bracket_mhz[0]][0] >= 0.99
    assert populations_by_amplitude[result.bracket_mhz[1]][0] <= 0.99

    rerun = simulate(
        _circuit(),
        _segments(result.amplitude_mhz),
        FixedStep(DT_NS),
        initial=0,
    )
    assert np.array_equal(rerun.populations, result.populations)
    assert rerun.peak_photons == result.peak_photons
    assert rerun.populations[0] == result.final_population

    first = result.evaluations[0]
    first_rerun = simulate(
        _circuit(),
        _segments(first.amplitude_mhz),
        FixedStep(DT_NS),
        initial=0,
    )
    assert np.array_equal(first_rerun.populations, first.populations)
    assert first_rerun.peak_photons == first.peak_photons


def test_calibration_with_initial_level_one():
    result = find_ringdown_amplitude(
        _circuit(),
        lower_mhz=75.0,
        upper_mhz=100.0,
        active_ns=ACTIVE_NS,
        idle_ns=IDLE_NS,
        dt_ns=DT_NS,
        initial=1,
        amplitude_tol_mhz=1e-3,
    )
    assert result.initial_level == 1
    assert result.converged is True
    assert result.final_population == pytest.approx(0.99, abs=1e-5)

    rerun = simulate(
        _circuit(),
        _segments(result.amplitude_mhz),
        FixedStep(DT_NS),
        initial=1,
    )
    assert rerun.populations[1] == result.final_population


def test_bounds_must_bracket_the_target_in_the_decaying_direction():
    # 300 MHz already leaves P[0] below 0.99.
    with pytest.raises(ValueError, match="lower_mhz"):
        _calibrate(lower_mhz=300.0, upper_mhz=1000.0)

    # 110 MHz still leaves P[0] above 0.99.
    with pytest.raises(ValueError, match="upper_mhz"):
        _calibrate(lower_mhz=100.0, upper_mhz=110.0)

    with pytest.raises(ValueError, match="less than"):
        _calibrate(lower_mhz=300.0, upper_mhz=100.0)
    with pytest.raises(ValueError, match="less than"):
        _calibrate(lower_mhz=100.0, upper_mhz=100.0)


def test_input_validation():
    with pytest.raises(ValueError, match="target_population"):
        _calibrate(target_population=0.0)
    with pytest.raises(ValueError, match="target_population"):
        _calibrate(target_population=1.0)
    with pytest.raises(ValueError, match="active_ns"):
        _calibrate(active_ns=0.0)
    with pytest.raises(ValueError, match="idle_ns"):
        _calibrate(idle_ns=-1.0)
    with pytest.raises(ValueError, match="dt_ns"):
        _calibrate(dt_ns=0.0)
    with pytest.raises(ValueError, match="amplitude_tol_mhz"):
        _calibrate(amplitude_tol_mhz=0.0)
    with pytest.raises(ValueError, match="lower_mhz"):
        _calibrate(lower_mhz=float("nan"))
    with pytest.raises(TypeError, match="upper_mhz"):
        _calibrate(upper_mhz="300")
    with pytest.raises(ValueError, match="max_iterations"):
        _calibrate(max_iterations=0)
    with pytest.raises(TypeError, match="max_iterations"):
        _calibrate(max_iterations=True)
    with pytest.raises(TypeError, match="check_step"):
        _calibrate(check_step=1)
    with pytest.raises(TypeError, match="initial"):
        _calibrate(initial=1.5)
    with pytest.raises(TypeError, match="initial"):
        _calibrate(initial=True)
    with pytest.raises(ValueError, match="initial"):
        _calibrate(initial=-1)
    with pytest.raises(ValueError, match="initial"):
        _calibrate(initial=2 * _circuit().n_cut + 1)

    # The step tolerance is unused unless the optional check is requested.
    unused = _calibrate(step_population_tol=0.0)
    assert unused.step_check_converged is None


def test_step_check_matches_explicit_half_step_run():
    result = _calibrate(check_step=True)

    checked = simulate(
        _circuit(),
        _segments(result.amplitude_mhz),
        FixedStep(0.5 * result.step_ns),
        initial=0,
    )
    expected = abs(checked.populations[0] - result.final_population)

    assert result.step_check_population_change == pytest.approx(
        expected, rel=1e-12, abs=0.0
    )
    assert result.step_check_converged is bool(expected < 1e-3)
    assert result.step_check_evaluation is not None
    assert np.array_equal(
        result.step_check_evaluation.populations, checked.populations
    )
    assert result.step_check_evaluation.amplitude_mhz == result.amplitude_mhz
    assert result.step_check_evaluation.step_ns == pytest.approx(
        0.5 * result.step_ns, rel=1e-12, abs=1e-15
    )


def test_step_check_uses_actual_uniform_step():
    # 100 ns / 0.03 ns does not divide evenly, so the requested dt is not the
    # actual step.  The check must halve the actual step.
    result = _calibrate(
        dt_ns=0.03,
        amplitude_tol_mhz=1e-2,
        check_step=True,
    )
    assert result.step_ns != 0.03
    assert result.step_ns <= 0.03

    checked = simulate(
        _circuit(),
        _segments(result.amplitude_mhz),
        FixedStep(0.5 * result.step_ns),
        initial=0,
    )
    expected = abs(checked.populations[0] - result.final_population)
    assert result.step_check_population_change == pytest.approx(
        expected, rel=1e-12, abs=0.0
    )


def test_bracket_already_within_tolerance_returns_lower_bound():
    result = _calibrate(amplitude_tol_mhz=300.0)
    assert result.converged is True
    assert result.iterations == 0
    assert result.amplitude_mhz == 100.0
    at_lower = simulate(
        _circuit(), _segments(100.0), FixedStep(DT_NS), initial=0
    )
    assert result.final_population == at_lower.populations[0]
    assert len(result.evaluations) == 2


def test_step_check_failure_warns():
    with pytest.warns(RuntimeWarning, match="halving the step"):
        result = _calibrate(
            amplitude_tol_mhz=1e-2,
            check_step=True,
            step_population_tol=1e-12,
        )
    assert result.step_check_converged is False
    assert result.step_check_population_change > 1e-12


def test_iteration_limit_warns_and_reports_nonconvergence():
    with pytest.warns(RuntimeWarning, match="max_iterations"):
        result = _calibrate(
            amplitude_tol_mhz=1e-12,
            max_iterations=2,
        )
    assert result.converged is False
    assert result.iterations == 2
    assert len(result.evaluations) == 4
    assert result.bracket_mhz[1] - result.bracket_mhz[0] > 1e-12
