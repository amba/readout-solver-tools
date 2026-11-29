import math

import pytest

from readout_solver_tools import (
    Circuit,
    TransmonEnergies,
    build_basis,
    ej_ec_from_frequencies,
)
from readout_solver_tools.core import _TWO_PI_MHZ_TO_RAD_PER_NS


def _circuit(**overrides):
    values = dict(
        E_C_h_mhz=300.0,
        E_J_h_mhz=8000.0,
        resonator_freq_mhz=6500.0,
        drive_freq_mhz=6500.0,
        coupling_mhz=0.0,
        kappa_mhz=0.0,
        N_g=0.0,
        n_cut=50,
    )
    values.update(overrides)
    return Circuit(**values)


def _frequencies_mhz(circuit):
    basis = build_basis(circuit)
    energies = basis.energies
    scale = _TWO_PI_MHZ_TO_RAD_PER_NS
    return (
        (energies[1] - energies[0]) / scale,
        (energies[2] - energies[1]) / scale,
    )


@pytest.mark.parametrize(
    "E_C_h_mhz, E_J_h_mhz",
    [
        (300.0, 8000.0),
        (200.0, 20000.0),
        (150.0, 5000.0),
        (1000.0, 3000.0),
    ],
)
def test_round_trip_recovers_transmon_energies(E_C_h_mhz, E_J_h_mhz):
    circuit = _circuit(E_C_h_mhz=E_C_h_mhz, E_J_h_mhz=E_J_h_mhz)
    f01, f12 = _frequencies_mhz(circuit)

    result = ej_ec_from_frequencies(f01, f12)

    assert isinstance(result, TransmonEnergies)
    assert result.E_C_h_mhz == pytest.approx(E_C_h_mhz, rel=1e-9, abs=0.0)
    assert result.E_J_h_mhz == pytest.approx(E_J_h_mhz, rel=1e-9, abs=0.0)
    assert result.f01_mhz == pytest.approx(f01, rel=1e-9, abs=1e-9)
    assert result.f12_mhz == pytest.approx(f12, rel=1e-9, abs=1e-9)
    assert result.anharmonicity_mhz == pytest.approx(
        f12 - f01, rel=1e-9, abs=1e-9
    )
    assert result.anharmonicity_mhz < 0.0


def test_returned_energies_reproduce_the_input_frequencies():
    f01, f12 = 4860.0, 4560.0
    result = ej_ec_from_frequencies(f01, f12)

    rebuilt = _circuit(
        E_C_h_mhz=result.E_C_h_mhz, E_J_h_mhz=result.E_J_h_mhz
    )
    got01, got12 = _frequencies_mhz(rebuilt)
    assert got01 == pytest.approx(f01, rel=1e-9, abs=0.0)
    assert got12 == pytest.approx(f12, rel=1e-9, abs=0.0)


def test_result_matches_leading_order_formula_in_transmon_limit():
    # The full-basis answer for f01 = 5449 MHz and f12 = 5229 MHz is known;
    # it differs from the leading-order guess by about 9% in E_C, so this also
    # checks that the Newton refinement actually ran.
    f01, f12 = 5449.0, 5229.0
    result = ej_ec_from_frequencies(f01, f12)

    assert result.E_C_h_mhz == pytest.approx(200.7462948, rel=1e-7)
    assert result.E_J_h_mhz == pytest.approx(19931.14181, rel=1e-7)
    assert abs(result.E_C_h_mhz - (f01 - f12)) > 0.05 * (f01 - f12)
    assert result.E_J_over_E_C > 20.0


def test_cutoff_convergence():
    f01, f12 = _frequencies_mhz(_circuit())
    coarse = ej_ec_from_frequencies(f01, f12, n_cut=12)
    fine = ej_ec_from_frequencies(f01, f12, n_cut=50)

    assert coarse.E_C_h_mhz == pytest.approx(
        fine.E_C_h_mhz, rel=0.0, abs=1e-6
    )
    assert coarse.E_J_h_mhz == pytest.approx(
        fine.E_J_h_mhz, rel=0.0, abs=1e-4
    )


def test_invalid_frequencies_are_rejected():
    for f01, f12 in [
        (0.0, -300.0),
        (-100.0, -400.0),
        (5000.0, 0.0),
        (5000.0, -200.0),
        (5000.0, 5000.0),
        (5000.0, 5200.0),
    ]:
        with pytest.raises(ValueError):
            ej_ec_from_frequencies(f01, f12)

    for bad in (float("nan"), float("inf"), -float("inf")):
        with pytest.raises(ValueError):
            ej_ec_from_frequencies(bad, 4600.0)
        with pytest.raises(ValueError):
            ej_ec_from_frequencies(4900.0, bad)

    with pytest.raises(TypeError):
        ej_ec_from_frequencies(True, 4600.0)
    with pytest.raises(TypeError):
        ej_ec_from_frequencies("4900", 4600.0)


def test_invalid_options_are_rejected():
    with pytest.raises(TypeError):
        ej_ec_from_frequencies(4900.0, 4600.0, n_cut=12.0)
    with pytest.raises(TypeError):
        ej_ec_from_frequencies(4900.0, 4600.0, n_cut=True)
    with pytest.raises(ValueError):
        ej_ec_from_frequencies(4900.0, 4600.0, n_cut=0)
    with pytest.raises(TypeError):
        ej_ec_from_frequencies(4900.0, 4600.0, max_iterations=2.0)
    with pytest.raises(ValueError):
        ej_ec_from_frequencies(4900.0, 4600.0, max_iterations=0)
    with pytest.raises(ValueError):
        ej_ec_from_frequencies(4900.0, 4600.0, tol_mhz=0.0)
    with pytest.raises(ValueError):
        ej_ec_from_frequencies(4900.0, 4600.0, tol_mhz=-1.0)
    with pytest.raises(ValueError):
        ej_ec_from_frequencies(4900.0, 4600.0, tol_mhz=float("nan"))


def test_unreachable_tolerance_raises_runtime_error():
    f01, f12 = _frequencies_mhz(_circuit())
    # A tolerance far below the double-precision floor of the eigenproblem
    # cannot be reached, so the iteration limit is reported.
    with pytest.raises(RuntimeError):
        ej_ec_from_frequencies(
            f01, f12, tol_mhz=1e-30, max_iterations=3
        )


def test_frequencies_are_finite_for_a_wide_range_of_anharmonicities():
    for f12 in (100.0, 1000.0, 4000.0, 4800.0):
        result = ej_ec_from_frequencies(4900.0, f12, n_cut=100)
        assert math.isfinite(result.E_C_h_mhz)
        assert math.isfinite(result.E_J_h_mhz)
        assert result.E_C_h_mhz > 0.0
        assert result.E_J_h_mhz > 0.0
        assert result.f01_mhz == pytest.approx(4900.0, rel=1e-9, abs=1e-9)
        assert result.f12_mhz == pytest.approx(f12, rel=1e-9, abs=1e-9)


def test_small_anharmonicity_needs_a_large_cutoff():
    # With a 1 MHz anharmonicity the wavefunction is wide, and n_cut=50 is not
    # converged: the returned frequencies still match, but E_C is far off.
    # This is why the cutoff is documented as a convergence parameter.
    f01, f12 = 5000.0, 4999.0
    coarse = ej_ec_from_frequencies(f01, f12, n_cut=50)
    fine = ej_ec_from_frequencies(f01, f12, n_cut=200)

    assert fine.E_C_h_mhz == pytest.approx(1.0, rel=2e-2)
    assert abs(coarse.E_C_h_mhz - fine.E_C_h_mhz) > 1.0
