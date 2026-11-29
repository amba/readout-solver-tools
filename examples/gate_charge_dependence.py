#!/usr/bin/env python3
"""Gate-charge dependence of the two-segment ring-down calibration amplitude.

For each gate charge N_g = 0, ..., 0.5 (12 equally spaced values) the script
calibrates the drive amplitude that leaves the initially populated transmon
level at P = 0.99, separately for initial levels 0 and 1.

The circuit and pulse parameters match ``two_segment_ringdown.py``.  The
transmon energies are inverted once at N_g = 0, and g/(2*pi) is derived once
at N_g = 0 from the requested magnitude of 2*chi/(2*pi).  That coupling is
held fixed while N_g varies; the midpoint drive frequency is recomputed for
each gate charge.

The amplitude bracket is found automatically: start at
``--amplitude-start-mhz``, confirm the population is at least the target, then
multiply by ``--amplitude-growth-factor`` until the population is below the
target.  The bracket is passed to
:func:`readout_solver_tools.find_ringdown_amplitude`.

The script writes a timestamped folder under ``examples/`` containing the
script copy, the exact command, metadata, CSVs with every evaluated amplitude
and population, and three figures: calibrated amplitude versus N_g and one
populations-versus-amplitude grid per initial state.  The folder is created as
soon as the arguments are validated.  Bracket-search rows are appended and
flushed as each simulation finishes; bisection rows are written when the
calibration returns.  After every completed calibration the amplitude plot,
the grid of the state just calibrated, and the metadata are refreshed, so an
interrupted run keeps everything produced so far.

For gate charges other than N_g = 0, a resonator detuning below ten linewidths
makes the second-order dispersive estimate unreliable; such gate charges are
reported as warnings and the run continues.  The check at N_g = 0 is still
fatal, because it defines the fixed coupling.

The full 20 us pulse is long and each calibration needs many runs.  Use
shorter ``--active-us``/``--idle-us`` and a smaller ``--n-cut`` for a smoke
test.

Every simulation uses ``backend="c"``, the native radius-12 banded FP64 kernel.
If a requested ``--dt-ns`` is too coarse for that band, each affected pass logs
the fallback warning and runs on the dense Numba kernel instead.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shlex
import shutil
import sys
import warnings
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

import numpy as np

try:
    from readout_solver_tools import (
        Circuit,
        FixedStep,
        PulseSegment,
        build_basis,
        coupling_from_chi_estimate,
        ej_ec_from_frequencies,
        find_ringdown_amplitude,
        midpoint_drive_freq_estimate,
        simulate,
    )
except ModuleNotFoundError:
    # Allow running directly from a checkout without installing the package.
    # The upward search also works for the copy stored inside a run folder.
    for _parent in Path(__file__).resolve().parents:
        _candidate = _parent / "src"
        if (_candidate / "readout_solver_tools").is_dir():
            sys.path.insert(0, str(_candidate))
            break
    from readout_solver_tools import (
        Circuit,
        FixedStep,
        PulseSegment,
        build_basis,
        coupling_from_chi_estimate,
        ej_ec_from_frequencies,
        find_ringdown_amplitude,
        midpoint_drive_freq_estimate,
        simulate,
    )


N_G_VALUES = np.linspace(0.0, 0.5, 12)
# Native radius-12 banded FP64 kernel. At the default dt_ns=0.02 the truncated
# propagator entries stay well inside the accuracy screen, so every probe runs
# natively; a step that fails the screen logs a fallback warning and uses the
# dense Numba kernel instead.
BACKEND = "c"
PLOT_SIGNIFICANT_POPULATION = 1e-3
PLOT_POPULATION_FLOOR = 1e-6

CALIBRATION_FIELDS = [
    "n_g",
    "initial",
    "amplitude_mhz",
    "final_population",
    "peak_photons",
    "converged",
    "iterations",
    "bracket_low_mhz",
    "bracket_high_mhz",
    "drive_freq_mhz",
    "coupling_mhz",
    "shift_level0_mhz",
    "shift_level1_mhz",
    "step_check_population_change",
    "step_check_converged",
]
PROBE_SUMMARY_FIELDS = [
    "n_g",
    "initial",
    "source",
    "amplitude_mhz",
    "step_ns",
    "peak_photons",
    "initial_population",
]
POPULATION_FIELDS = [
    "n_g",
    "initial",
    "source",
    "amplitude_mhz",
    "step_ns",
    "level",
    "population",
]


@dataclass(frozen=True)
class ProbeRecord:
    """One evaluated amplitude, including its complete population vector."""

    n_g: float
    initial: int
    source: str
    amplitude_mhz: float
    populations: np.ndarray
    peak_photons: float
    step_ns: float


@dataclass(frozen=True)
class CalibrationRecord:
    """Final calibration result for one gate charge and initial state."""

    n_g: float
    initial: int
    amplitude_mhz: float
    final_population: float
    peak_photons: float
    converged: bool
    iterations: int
    bracket_low_mhz: float
    bracket_high_mhz: float
    drive_freq_mhz: float
    coupling_mhz: float
    shift_level0_mhz: float
    shift_level1_mhz: float
    step_check_population_change: float | None
    step_check_converged: bool | None


class _Logger:
    """Print to stdout and to the run log."""

    def __init__(self, path: Path) -> None:
        self._file = path.open("w", encoding="utf-8")

    def __call__(self, message: str = "") -> None:
        print(message, flush=True)
        print(message, file=self._file, flush=True)

    def close(self) -> None:
        self._file.close()


class _CsvTable:
    """Open CSV table that is flushed after every batch of rows."""

    def __init__(self, path: Path, fieldnames: list[str]) -> None:
        self._handle = path.open("w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._handle, fieldnames=fieldnames)
        self._writer.writeheader()
        self._handle.flush()

    def write(self, row: dict) -> None:
        self._writer.writerow(row)

    def flush(self) -> None:
        self._handle.flush()

    def close(self) -> None:
        self._handle.close()


class _DataWriter:
    """Append results to the CSV tables as soon as they are available."""

    def __init__(self, output_dir: Path) -> None:
        self._calibrations = _CsvTable(
            output_dir / "calibration.csv", CALIBRATION_FIELDS
        )
        self._probes = _CsvTable(
            output_dir / "probe_summary.csv", PROBE_SUMMARY_FIELDS
        )
        self._populations = _CsvTable(
            output_dir / "populations.csv", POPULATION_FIELDS
        )

    def add_probe(self, probe: ProbeRecord) -> None:
        self._probes.write(
            {
                "n_g": _fmt(probe.n_g),
                "initial": _fmt(probe.initial),
                "source": probe.source,
                "amplitude_mhz": _fmt(probe.amplitude_mhz),
                "step_ns": _fmt(probe.step_ns),
                "peak_photons": _fmt(probe.peak_photons),
                "initial_population": _fmt(
                    probe.populations[probe.initial]
                ),
            }
        )
        for level, population in enumerate(probe.populations):
            self._populations.write(
                {
                    "n_g": _fmt(probe.n_g),
                    "initial": _fmt(probe.initial),
                    "source": probe.source,
                    "amplitude_mhz": _fmt(probe.amplitude_mhz),
                    "step_ns": _fmt(probe.step_ns),
                    "level": _fmt(level),
                    "population": _fmt(population),
                }
            )
        self._probes.flush()
        self._populations.flush()

    def add_calibration(self, record: CalibrationRecord) -> None:
        self._calibrations.write(
            {
                "n_g": _fmt(record.n_g),
                "initial": _fmt(record.initial),
                "amplitude_mhz": _fmt(record.amplitude_mhz),
                "final_population": _fmt(record.final_population),
                "peak_photons": _fmt(record.peak_photons),
                "converged": _fmt(record.converged),
                "iterations": _fmt(record.iterations),
                "bracket_low_mhz": _fmt(record.bracket_low_mhz),
                "bracket_high_mhz": _fmt(record.bracket_high_mhz),
                "drive_freq_mhz": _fmt(record.drive_freq_mhz),
                "coupling_mhz": _fmt(record.coupling_mhz),
                "shift_level0_mhz": _fmt(record.shift_level0_mhz),
                "shift_level1_mhz": _fmt(record.shift_level1_mhz),
                "step_check_population_change": _fmt(
                    record.step_check_population_change
                ),
                "step_check_converged": _fmt(
                    record.step_check_converged
                ),
            }
        )
        self._calibrations.flush()

    def close(self) -> None:
        self._calibrations.close()
        self._probes.close()
        self._populations.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--resonator-freq-mhz",
        type=float,
        default=7100.0,
        help="bare resonator frequency in MHz; must stay at least ten "
        "linewidths from every transmon transition at N_g = 0 "
        "(default: 7100.0)",
    )
    parser.add_argument(
        "--f01-mhz",
        type=float,
        default=3000.0,
        help="transmon ground-to-first-excited frequency in MHz, inverted "
        "at N_g = 0 (default: 3000.0)",
    )
    parser.add_argument(
        "--f12-mhz",
        type=float,
        default=2850.0,
        help="transmon first-to-second-excited frequency in MHz, inverted "
        "at N_g = 0 (default: 2850.0)",
    )
    parser.add_argument(
        "--kappa-mhz",
        type=float,
        default=1.0,
        help="resonator linewidth kappa/(2*pi) in MHz (default: 1.0)",
    )
    parser.add_argument(
        "--dispersive-shift-mhz",
        type=float,
        default=1.0,
        help="magnitude of the total dispersive shift 2*chi/(2*pi) in MHz; "
        "g/(2*pi) is derived from it at N_g = 0 (default: 1.0)",
    )
    parser.add_argument(
        "--active-us",
        type=float,
        default=10.0,
        help="drive duration (default: 10.0)",
    )
    parser.add_argument(
        "--idle-us",
        type=float,
        default=10.0,
        help="ring-down duration (default: 10.0)",
    )
    parser.add_argument(
        "--dt-ns",
        type=float,
        default=0.02,
        help="fixed step in ns (default: 0.02)",
    )
    parser.add_argument(
        "--n-cut",
        type=int,
        default=50,
        help="charge cutoff (default: 50)",
    )
    parser.add_argument(
        "--target-population",
        type=float,
        default=0.99,
        help="target final population of the initial level (default: 0.99)",
    )
    parser.add_argument(
        "--amplitude-tol-mhz",
        type=float,
        default=1e-3,
        help="bisection amplitude tolerance in MHz (default: 1e-3)",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=60,
        help="safety cap on bisection probes per calibration (default: 60)",
    )
    parser.add_argument(
        "--amplitude-start-mhz",
        type=float,
        default=0.1,
        help="starting amplitude of the bracket search (default: 0.1)",
    )
    parser.add_argument(
        "--amplitude-growth-factor",
        type=float,
        default=2.0,
        help="multiplicative bracket-search step (default: 2.0)",
    )
    parser.add_argument(
        "--max-search-points",
        type=int,
        default=40,
        help="safety cap on bracket-search doublings (default: 40)",
    )
    parser.add_argument(
        "--check-step",
        action="store_true",
        help="enable the optional half-step population check",
    )
    parser.add_argument(
        "--step-population-tol",
        type=float,
        default=1e-3,
        help="maximum population change for the half-step check "
        "(default: 1e-3)",
    )
    return parser.parse_args()


def _require_finite_positive(value: float, name: str) -> None:
    if not math.isfinite(value) or value <= 0.0:
        raise SystemExit(f"{name} must be a finite positive number")


def validate_args(args: argparse.Namespace) -> None:
    _require_finite_positive(args.resonator_freq_mhz, "--resonator-freq-mhz")
    _require_finite_positive(args.f01_mhz, "--f01-mhz")
    _require_finite_positive(args.f12_mhz, "--f12-mhz")
    if args.f12_mhz >= args.f01_mhz:
        raise SystemExit("--f12-mhz must be below --f01-mhz for a transmon")
    _require_finite_positive(args.kappa_mhz, "--kappa-mhz")
    _require_finite_positive(
        args.dispersive_shift_mhz, "--dispersive-shift-mhz"
    )
    _require_finite_positive(args.active_us, "--active-us")
    _require_finite_positive(args.idle_us, "--idle-us")
    _require_finite_positive(args.dt_ns, "--dt-ns")
    if args.n_cut <= 0:
        raise SystemExit("--n-cut must be a positive integer")
    if (
        not math.isfinite(args.target_population)
        or not 0.0 < args.target_population < 1.0
    ):
        raise SystemExit("--target-population must be between 0 and 1")
    _require_finite_positive(args.amplitude_tol_mhz, "--amplitude-tol-mhz")
    if args.max_iterations <= 0:
        raise SystemExit("--max-iterations must be a positive integer")
    _require_finite_positive(
        args.amplitude_start_mhz, "--amplitude-start-mhz"
    )
    if (
        not math.isfinite(args.amplitude_growth_factor)
        or args.amplitude_growth_factor <= 1.0
    ):
        raise SystemExit(
            "--amplitude-growth-factor must be finite and greater than 1"
        )
    if args.max_search_points <= 0:
        raise SystemExit("--max-search-points must be a positive integer")
    _require_finite_positive(
        args.step_population_tol, "--step-population-tol"
    )


def _load_pyplot():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "plotting requires matplotlib; install it with "
            '`python -m pip install ".[examples]"`'
        ) from exc
    return plt


def _output_directory(base: Path) -> Path:
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    stem = f"{stamp}-gate-charge-dependence"
    path = base / stem
    suffix = 1
    while path.exists():
        path = base / f"{stem}-{suffix}"
        suffix += 1
    path.mkdir(parents=True)
    return path


def _command_string(output_dir: Path) -> str:
    python = shlex.quote(sys.executable)
    original = shlex.quote(str(Path(sys.argv[0]).resolve()))
    copied = shlex.quote(str(output_dir / Path(sys.argv[0]).name))
    arguments = shlex.join(sys.argv[1:])
    suffix = f" {arguments}" if arguments else ""

    exact = (
        f"cd {shlex.quote(str(Path.cwd()))}\n"
        f"{python} {original}{suffix}"
    )
    reproduction = (
        f"cd {shlex.quote(str(output_dir))}\n"
        f"{python} {copied}{suffix}"
    )
    return (
        "# exact command\n"
        f"{exact}\n\n"
        "# reproduction from this output folder\n"
        f"{reproduction}"
    )


def _fmt(value) -> str:
    if value is None:
        return ""
    if isinstance(value, (bool, np.bool_)):
        return str(bool(value))
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    return f"{float(value):.17g}"


def _segments(args: argparse.Namespace, amplitude_mhz: float):
    return [
        PulseSegment(
            amplitude_mhz=amplitude_mhz,
            phase_rad=0.0,
            duration_ns=args.active_us * 1000.0,
        ),
        PulseSegment(
            amplitude_mhz=0.0,
            phase_rad=0.0,
            duration_ns=args.idle_us * 1000.0,
        ),
    ]


def _append_probe(
    probes: list[ProbeRecord],
    writer: _DataWriter,
    record: ProbeRecord,
) -> None:
    """Keep the record in memory for plotting and write it out at once."""

    probes.append(record)
    writer.add_probe(record)


def _probe(
    circuit: Circuit,
    args: argparse.Namespace,
    initial: int,
    amplitude_mhz: float,
    source: str,
    probes: list[ProbeRecord],
    writer: _DataWriter,
) -> float:
    result = simulate(
        circuit,
        _segments(args, amplitude_mhz),
        FixedStep(dt_ns=args.dt_ns),
        initial=initial,
        collect_trace=False,
        backend=BACKEND,
    )
    _append_probe(
        probes,
        writer,
        ProbeRecord(
            n_g=float(circuit.N_g),
            initial=initial,
            source=source,
            amplitude_mhz=float(amplitude_mhz),
            populations=np.array(result.populations, dtype=float),
            peak_photons=float(result.peak_photons),
            step_ns=float(result.final_step_cap_ns),
        ),
    )
    return float(result.populations[initial])


def _check_resonator_detuning(
    circuit: Circuit, kappa_mhz: float
) -> None:
    basis = build_basis(circuit)
    detuning_mhz = np.abs(
        basis.energies[:, None] - basis.energies[None, :] - circuit.omega_r
    ) / (2.0 * math.pi * 1e-3)
    np.fill_diagonal(detuning_mhz, np.inf)
    closest_mhz = float(detuning_mhz.min())
    if closest_mhz < 10.0 * kappa_mhz:
        raise RuntimeError(
            f"resonator is {closest_mhz:.6g} MHz from a transmon transition "
            f"at N_g = {circuit.N_g:g}; the second-order dispersive estimate "
            "needs at least ten linewidths of detuning"
        )


def _setup(args: argparse.Namespace):
    energies = ej_ec_from_frequencies(
        args.f01_mhz, args.f12_mhz, n_cut=args.n_cut
    )

    # Derive the fixed coupling at N_g = 0.  The drive frequency is a
    # placeholder; the estimates do not depend on it.
    probe = Circuit(
        E_C_h_mhz=energies.E_C_h_mhz,
        E_J_h_mhz=energies.E_J_h_mhz,
        resonator_freq_mhz=args.resonator_freq_mhz,
        drive_freq_mhz=args.resonator_freq_mhz,
        coupling_mhz=1.0,
        kappa_mhz=args.kappa_mhz,
        N_g=0.0,
        n_cut=args.n_cut,
    )
    _check_resonator_detuning(probe, args.kappa_mhz)
    probe_estimate = midpoint_drive_freq_estimate(probe)
    shift_gap = (
        probe_estimate.shift_level1_mhz - probe_estimate.shift_level0_mhz
    )
    if shift_gap == 0.0:
        raise RuntimeError(
            "the circuit has no state-dependent dispersive shift; "
            "check --resonator-freq-mhz"
        )
    chi_mhz = 0.5 * math.copysign(args.dispersive_shift_mhz, shift_gap)
    coupling_mhz = coupling_from_chi_estimate(probe, chi_mhz)
    return energies, coupling_mhz


def _circuit_for_gate_charge(
    args: argparse.Namespace,
    energies,
    coupling_mhz: float,
    n_g: float,
    log: _Logger,
):
    circuit = Circuit(
        E_C_h_mhz=energies.E_C_h_mhz,
        E_J_h_mhz=energies.E_J_h_mhz,
        resonator_freq_mhz=args.resonator_freq_mhz,
        drive_freq_mhz=args.resonator_freq_mhz,
        coupling_mhz=coupling_mhz,
        kappa_mhz=args.kappa_mhz,
        N_g=n_g,
        n_cut=args.n_cut,
    )
    try:
        _check_resonator_detuning(circuit, args.kappa_mhz)
    except RuntimeError as exc:
        log(f"  warning: {exc}")
    estimate = midpoint_drive_freq_estimate(circuit)
    return replace(circuit, drive_freq_mhz=estimate.midpoint_freq_mhz), estimate


def _search_bracket(
    circuit: Circuit,
    args: argparse.Namespace,
    initial: int,
    probes: list[ProbeRecord],
    writer: _DataWriter,
) -> tuple[float, float]:
    lower = args.amplitude_start_mhz
    p_lower = _probe(
        circuit, args, initial, lower, "search", probes, writer
    )
    if p_lower < args.target_population:
        raise RuntimeError(
            f"population at --amplitude-start-mhz={lower:g} is "
            f"{p_lower:g}, below the target {args.target_population:g}; "
            "start from a smaller amplitude"
        )

    upper = lower * args.amplitude_growth_factor
    for _ in range(args.max_search_points):
        p_upper = _probe(
            circuit, args, initial, upper, "search", probes, writer
        )
        if p_upper < args.target_population:
            return lower, upper
        lower = upper
        p_lower = p_upper
        upper *= args.amplitude_growth_factor

    raise RuntimeError(
        "bracket search reached --max-search-points="
        f"{args.max_search_points} without P falling below "
        f"{args.target_population:g}"
    )


def _run_calibrations(
    args: argparse.Namespace,
    energies,
    coupling_mhz: float,
    probes: list[ProbeRecord],
    calibrations: list[CalibrationRecord],
    writer: _DataWriter,
    log: _Logger,
    save_progress: Callable[[int], None],
) -> None:
    for n_g in N_G_VALUES:
        log("")
        log(f"N_g = {n_g:.8g}")
        circuit, estimate = _circuit_for_gate_charge(
            args, energies, coupling_mhz, float(n_g), log
        )
        log(
            f"  drive freq = {estimate.midpoint_freq_mhz:.12g} MHz, "
            f"shifts = {estimate.shift_level0_mhz:+.12g} / "
            f"{estimate.shift_level1_mhz:+.12g} MHz"
        )
        for initial in (0, 1):
            log(f"  initial |{initial}>")
            lower, upper = _search_bracket(
                circuit, args, initial, probes, writer
            )
            log(
                f"    bracket: {lower:.8g} MHz (P >= target) to "
                f"{upper:.8g} MHz (P < target)"
            )

            try:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    result = find_ringdown_amplitude(
                        circuit,
                        lower_mhz=lower,
                        upper_mhz=upper,
                        active_ns=args.active_us * 1000.0,
                        idle_ns=args.idle_us * 1000.0,
                        initial=initial,
                        target_population=args.target_population,
                        dt_ns=args.dt_ns,
                        amplitude_tol_mhz=args.amplitude_tol_mhz,
                        max_iterations=args.max_iterations,
                        check_step=args.check_step,
                        step_population_tol=args.step_population_tol,
                        backend=BACKEND,
                    )
            except (ValueError, TypeError, RuntimeError) as exc:
                raise RuntimeError(
                    f"calibration failed at N_g={n_g:g}, "
                    f"initial={initial}: {exc}"
                ) from exc

            for warning in caught:
                log(f"    warning: {warning.message}")

            for evaluation in result.evaluations:
                _append_probe(
                    probes,
                    writer,
                    ProbeRecord(
                        n_g=float(n_g),
                        initial=initial,
                        source="bisection",
                        amplitude_mhz=float(evaluation.amplitude_mhz),
                        populations=np.array(
                            evaluation.populations, dtype=float
                        ),
                        peak_photons=float(evaluation.peak_photons),
                        step_ns=float(evaluation.step_ns),
                    ),
                )
            if result.step_check_evaluation is not None:
                evaluation = result.step_check_evaluation
                _append_probe(
                    probes,
                    writer,
                    ProbeRecord(
                        n_g=float(n_g),
                        initial=initial,
                        source="step_check",
                        amplitude_mhz=float(evaluation.amplitude_mhz),
                        populations=np.array(
                            evaluation.populations, dtype=float
                        ),
                        peak_photons=float(evaluation.peak_photons),
                        step_ns=float(evaluation.step_ns),
                    ),
                )

            calibration = CalibrationRecord(
                n_g=float(n_g),
                initial=initial,
                amplitude_mhz=float(result.amplitude_mhz),
                final_population=float(result.final_population),
                peak_photons=float(result.peak_photons),
                converged=bool(result.converged),
                iterations=int(result.iterations),
                bracket_low_mhz=float(result.bracket_mhz[0]),
                bracket_high_mhz=float(result.bracket_mhz[1]),
                drive_freq_mhz=float(estimate.midpoint_freq_mhz),
                coupling_mhz=float(coupling_mhz),
                shift_level0_mhz=float(estimate.shift_level0_mhz),
                shift_level1_mhz=float(estimate.shift_level1_mhz),
                step_check_population_change=result.step_check_population_change,
                step_check_converged=result.step_check_converged,
            )
            calibrations.append(calibration)
            writer.add_calibration(calibration)

            if not result.converged:
                raise RuntimeError(
                    f"calibration did not converge at N_g={n_g:g}, "
                    f"initial={initial}"
                )

            log(
                f"    amplitude = {result.amplitude_mhz:.12g} MHz, "
                f"P = {result.final_population:.9g}, "
                f"iterations = {result.iterations}, "
                f"bracket width = "
                f"{result.bracket_mhz[1] - result.bracket_mhz[0]:.3g} MHz"
            )
            if result.step_check_population_change is not None:
                log(
                    "    step check: change = "
                    f"{result.step_check_population_change:.6g}, "
                    f"converged = {result.step_check_converged}"
                )

            save_progress(initial)


def _write_metadata(
    path: Path,
    args: argparse.Namespace,
    energies,
    coupling_mhz: float | None,
    command: str,
    status: str,
    error: str | None,
) -> None:
    candidates = [
        "calibration.csv",
        "probe_summary.csv",
        "populations.csv",
        "amplitude_vs_gate_charge.png",
        "populations_initial_0.png",
        "populations_initial_1.png",
        "command.txt",
        "run.log",
        Path(sys.argv[0]).name,
    ]
    files = [
        name for name in candidates if (path.parent / name).exists()
    ]
    if "metadata.json" not in files:
        files.append("metadata.json")

    payload = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "status": status,
        "error": error,
        "command": command,
        "argv": [sys.executable, *sys.argv],
        "cwd": str(Path.cwd()),
        "script": str(Path(sys.argv[0]).resolve()),
        "arguments": vars(args),
        "n_g_values": [float(value) for value in N_G_VALUES],
        "energies": (
            None
            if energies is None
            else {
                "E_C_h_mhz": energies.E_C_h_mhz,
                "E_J_h_mhz": energies.E_J_h_mhz,
                "f01_mhz": energies.f01_mhz,
                "f12_mhz": energies.f12_mhz,
                "anharmonicity_mhz": energies.anharmonicity_mhz,
            }
        ),
        "coupling_mhz": coupling_mhz,
        "files": files,
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _save_amplitude_plot(
    path: Path,
    calibrations: list[CalibrationRecord],
    target_population: float,
    plt,
) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for initial in (0, 1):
        subset = sorted(
            (
                record
                for record in calibrations
                if record.initial == initial
            ),
            key=lambda record: record.n_g,
        )
        x = np.array([record.n_g for record in subset])
        y = np.array([record.amplitude_mhz for record in subset])
        ax.plot(x, y, marker="o", linewidth=1.5, label=f"initial |{initial}>")

    ax.set_xlabel("gate charge N_g")
    ax.set_ylabel(
        f"amplitude for final P = {target_population:g} (MHz)"
    )
    ax.set_title(
        "Calibrated ring-down amplitude versus gate charge "
        f"(target P = {target_population:g})"
    )
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _save_population_plot(
    path: Path,
    probes: list[ProbeRecord],
    calibrations: list[CalibrationRecord],
    initial: int,
    plt,
) -> None:
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    panels = []
    all_levels: set[int] = set()
    for n_g in N_G_VALUES:
        ordered = sorted(
            (
                probe
                for probe in probes
                if probe.initial == initial and probe.n_g == float(n_g)
            ),
            key=lambda probe: probe.amplitude_mhz,
        )
        if not ordered:
            continue
        amplitudes = np.array([p.amplitude_mhz for p in ordered])
        populations = np.array([p.populations for p in ordered])
        regular = np.array([p.source != "step_check" for p in ordered])
        levels = np.flatnonzero(
            populations.max(axis=0) > PLOT_SIGNIFICANT_POPULATION
        )
        all_levels.update(int(level) for level in levels)
        panels.append(
            (float(n_g), amplitudes, populations, levels, regular)
        )

    fig, axes = plt.subplots(4, 3, figsize=(14.0, 12.0), sharex=True, sharey=True)
    axes = axes.ravel()

    levels_sorted = sorted(all_levels)
    if levels_sorted:
        color_min = min(levels_sorted)
        color_max = max(levels_sorted)
        norm = Normalize(
            vmin=color_min,
            vmax=color_max if color_max > color_min else color_min + 1,
        )
        cmap = plt.get_cmap("viridis")
    else:
        norm = None
        cmap = None

    for index, ax in enumerate(axes):
        if index >= len(panels):
            ax.axis("off")
            continue
        n_g, amplitudes, populations, levels, regular = panels[index]
        for level in levels:
            values = populations[:, level]
            values = np.where(values > 0.0, values, np.nan)
            ax.plot(
                amplitudes[regular],
                values[regular],
                marker="o",
                markersize=2.5,
                linewidth=1.0,
                color=cmap(norm(level)),
            )
            if np.any(~regular):
                ax.plot(
                    amplitudes[~regular],
                    values[~regular],
                    linestyle="none",
                    marker="s",
                    markersize=7.0,
                    markerfacecolor="none",
                    markeredgecolor=cmap(norm(level)),
                    markeredgewidth=1.0,
                )
        calibrated = next(
            (
                record.amplitude_mhz
                for record in calibrations
                if record.initial == initial and record.n_g == n_g
            ),
            None,
        )
        if calibrated is not None:
            ax.axvline(
                calibrated,
                color="C3",
                linestyle="--",
                linewidth=1.0,
            )
        ax.set_title(f"N_g = {n_g:.4g}")
        ax.set_yscale("log")
        ax.set_ylim(bottom=PLOT_POPULATION_FLOOR)
        ax.grid(True, which="both", alpha=0.25)

    for ax in axes[-3:]:
        ax.set_xlabel("drive amplitude (MHz)")
    for ax in axes[::3]:
        ax.set_ylabel("final population")

    fig.suptitle(
        f"Final populations versus drive amplitude, initial state |{initial}>"
    )
    fig.tight_layout()
    if levels_sorted:
        sm = ScalarMappable(norm=norm, cmap=cmap)
        sm.set_array([])
        fig.colorbar(
            sm,
            ax=axes.tolist(),
            label="transmon level",
            fraction=0.02,
            pad=0.02,
        )
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    validate_args(args)

    output_dir = _output_directory(Path(__file__).resolve().parent)
    log = _Logger(output_dir / "run.log")
    command = _command_string(output_dir)
    (output_dir / "command.txt").write_text(command + "\n", encoding="utf-8")
    shutil.copy2(Path(__file__).resolve(), output_dir / Path(__file__).name)

    probes: list[ProbeRecord] = []
    calibrations: list[CalibrationRecord] = []
    energies = None
    coupling_mhz = None
    status = "failed"
    error = None
    plt = None
    writer = None

    def warn(message: str) -> None:
        try:
            log(message)
        except Exception:
            pass

    def write_metadata(current_status: str, current_error: str | None) -> None:
        _write_metadata(
            output_dir / "metadata.json",
            args,
            energies,
            coupling_mhz,
            command,
            current_status,
            current_error,
        )

    def save_figures(initial: int | None = None) -> None:
        if plt is None:
            return
        if calibrations:
            _save_amplitude_plot(
                output_dir / "amplitude_vs_gate_charge.png",
                calibrations,
                args.target_population,
                plt,
            )
        if probes:
            states = (0, 1) if initial is None else (initial,)
            for state in states:
                _save_population_plot(
                    output_dir / f"populations_initial_{state}.png",
                    probes,
                    calibrations,
                    state,
                    plt,
                )

    def save_progress(initial: int) -> None:
        save_figures(initial)
        write_metadata("running", None)

    log(f"output directory: {output_dir}")
    write_metadata("running", None)
    try:
        writer = _DataWriter(output_dir)
        plt = _load_pyplot()
        energies, coupling_mhz = _setup(args)
        log("")
        log(f"pulse duration:       {args.active_us + args.idle_us:g} us")
        log(f"qubit f01 (input):    {args.f01_mhz:.12g} MHz")
        log(f"qubit f12 (input):    {args.f12_mhz:.12g} MHz")
        log(f"  E_C/h:              {energies.E_C_h_mhz:.12g} MHz")
        log(f"  E_J/h:              {energies.E_J_h_mhz:.12g} MHz")
        log(f"kappa / (2*pi):       {args.kappa_mhz:.12g} MHz")
        log(
            f"2*chi / (2*pi):       {args.dispersive_shift_mhz:.12g} MHz "
            "(fixed at N_g = 0)"
        )
        log(f"g / (2*pi):           {coupling_mhz:.12g} MHz")
        log(f"target population:    {args.target_population:g}")
        log(f"gate charges:         {len(N_G_VALUES)} values from 0 to 0.5")
        log(
            f"requested max step:   {args.dt_ns:g} ns "
            "(fixed-step, not convergence-checked)"
        )
        write_metadata("running", None)

        _run_calibrations(
            args,
            energies,
            coupling_mhz,
            probes,
            calibrations,
            writer,
            log,
            save_progress,
        )
        log("")
        log("done")
        status = "completed"
    except BaseException as exc:
        if isinstance(exc, KeyboardInterrupt):
            status = "interrupted"
        detail = str(exc)
        error = (
            f"{type(exc).__name__}: {detail}"
            if detail
            else type(exc).__name__
        )
        warn("")
        warn(f"error: {error}")
        raise
    finally:
        # A successful run already saved every figure at its last checkpoint.
        if status != "completed":
            try:
                save_figures()
            except BaseException as plot_exc:
                warn(
                    "warning: could not refresh figures: "
                    f"{type(plot_exc).__name__}: {plot_exc}"
                )
        if writer is not None:
            try:
                writer.close()
            except BaseException as close_exc:
                warn(
                    "warning: could not close the CSV files: "
                    f"{type(close_exc).__name__}: {close_exc}"
                )
        try:
            write_metadata(status, error)
        except BaseException as metadata_exc:
            if error is None:
                raise
            warn(
                "warning: could not update metadata.json: "
                f"{type(metadata_exc).__name__}: {metadata_exc}"
            )
        try:
            log.close()
        except BaseException:
            pass


if __name__ == "__main__":
    main()
