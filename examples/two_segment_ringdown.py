#!/usr/bin/env python3
"""Amplitude sweep of the two-segment readout simulation.

The pulse is a 10 us drive followed by a 10 us ring-down, always applied at the
midpoint frequency estimated from the state-dependent dispersive shifts of
transmon levels 0 and 1 (see midpoint-estimation.txt).

The transmon is specified by its transition frequencies f01 and f12 in MHz
(inverted at zero gate charge to E_J/h and E_C/h).  The resonator linewidth
kappa/(2*pi) and the magnitude of the total dispersive shift 2*chi/(2*pi)
default to 1 MHz each; the coupling g/(2*pi) is obtained from 2*chi with the
library's second-order conversion.  The sign of 2*chi follows from the
circuit's second-order estimate and flips as the resonator crosses a transmon
transition.  The bare resonator frequency must stay well clear of the
transmon transitions; a separation below ten linewidths is rejected.

For each initial transmon state (level 0, then level 1) the drive amplitude is
swept geometrically.  The sweep starts at 1 MHz and multiplies the amplitude by
1.1 per point, stopping at the first sampled amplitude where the final
population in the initial state has dropped below 0.9.  The crossing point is
included.  The final population is not monotonic in amplitude, so "first below"
means the first sampled point below threshold, not a permanent loss of the
state.

After the sweeps the example opens a figure with one panel per initial state,
showing the final level populations against the drive amplitude.  Only levels
whose population exceeds 1e-3 somewhere in that sweep are plotted.  Plotting
requires matplotlib; use --no-plot for a headless run.

The runs use fixed-step accuracy, which makes no convergence claim.  At the
photon numbers reached near the crossing the default --dt-ns 0.02 is not
step-converged, so the crossing amplitude and populations shift when the step
is refined; reduce --dt-ns to check convergence.

Example
-------
    python examples/two_segment_ringdown.py
    python examples/two_segment_ringdown.py --f01-mhz 5449 --f12-mhz 5229
    python examples/two_segment_ringdown.py --kappa-mhz 1 --dispersive-shift-mhz 1
    python examples/two_segment_ringdown.py --amplitude-mhz 1 --amplitude-factor 1.1
    python examples/two_segment_ringdown.py --active-us 0.1 --idle-us 0.1 --no-plot

The full 20 us pulse is a long fixed-step run, and the full sweep runs it
roughly 25-40 times per initial state, so expect several minutes per state.
Use the duration and point options for a quick smoke test.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import dataclass, replace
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
        midpoint_drive_freq_estimate,
        simulate,
    )
except ModuleNotFoundError:
    # Allow running directly from a checkout without installing the package.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from readout_solver_tools import (
        Circuit,
        FixedStep,
        PulseSegment,
        build_basis,
        coupling_from_chi_estimate,
        ej_ec_from_frequencies,
        midpoint_drive_freq_estimate,
        simulate,
    )


PLOT_POPULATION_FLOOR = 1e-6


@dataclass(frozen=True)
class SweepPoint:
    """One completed amplitude point of a sweep."""

    amplitude_mhz: float
    populations: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--amplitude-mhz",
        type=float,
        default=1.0,
        help="starting drive amplitude of the sweep (default: 1.0)",
    )
    parser.add_argument(
        "--amplitude-factor",
        type=float,
        default=1.1,
        help="multiplicative amplitude step per point (default: 1.1)",
    )
    parser.add_argument(
        "--population-threshold",
        type=float,
        default=0.9,
        help="stop once the initial-state population falls below this "
        "(default: 0.9)",
    )
    parser.add_argument(
        "--max-points",
        type=int,
        default=200,
        help="safety cap on points per initial state (default: 200)",
    )
    parser.add_argument(
        "--resonator-freq-mhz",
        type=float,
        default=7100.0,
        help="bare resonator frequency in MHz; must stay at least ten "
        "linewidths from every transmon transition (default: 7000.0)",
    )
    parser.add_argument(
        "--f01-mhz",
        type=float,
        default=3000,
        help="transmon ground-to-first-excited frequency in MHz, inverted "
        "at N_g = 0 (default: 5449.0)",
    )
    parser.add_argument(
        "--f12-mhz",
        type=float,
        default=2850,
        help="transmon first-to-second-excited frequency in MHz, inverted "
        "at N_g = 0 (default: 5229.0)",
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
        "g/(2*pi) is derived from it (default: 1.0)",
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
        "--n-g",
        type=float,
        default=0.0,
        help="gate offset charge used by the simulation; f01 and f12 are "
        "inverted at N_g = 0 (default: 0.0)",
    )
    parser.add_argument("--no-plot", action="store_true", help="skip the plot")
    return parser.parse_args()


def _require_finite_positive(value: float, name: str) -> None:
    if not math.isfinite(value) or value <= 0.0:
        raise SystemExit(f"{name} must be a finite positive number")


def validate_args(args: argparse.Namespace) -> None:
    _require_finite_positive(args.amplitude_mhz, "--amplitude-mhz")
    if not math.isfinite(args.amplitude_factor) or args.amplitude_factor <= 1.0:
        raise SystemExit("--amplitude-factor must be finite and greater than 1")
    if (
        not math.isfinite(args.population_threshold)
        or not 0.0 < args.population_threshold < 1.0
    ):
        raise SystemExit("--population-threshold must be between 0 and 1")
    if args.max_points <= 0:
        raise SystemExit("--max-points must be a positive integer")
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
    if not math.isfinite(args.n_g) or not -0.5 <= args.n_g <= 0.5:
        raise SystemExit("--n-g must be between -0.5 and 0.5")


def _load_pyplot():
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "plotting requires matplotlib; install it with "
            '`python -m pip install ".[examples]"` or rerun with --no-plot'
        ) from exc
    return plt


def run_sweep(
    circuit: Circuit,
    args: argparse.Namespace,
    initial: int,
) -> list[SweepPoint]:
    """Sweep the amplitude for one initial level, stopping at the threshold."""
    points: list[SweepPoint] = []
    amplitude_mhz = args.amplitude_mhz

    print()
    print(f"initial state |{initial}>")
    print(
        f"{'amplitude (MHz)':>15} {'P_initial':>12} "
        f"{'peak photons':>14} {'wall (s)':>9}"
    )

    for _ in range(args.max_points):
        segments = [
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

        start = time.perf_counter()
        result = simulate(
            circuit,
            segments,
            FixedStep(dt_ns=args.dt_ns),
            initial=initial,
            collect_trace=False,
        )
        elapsed = time.perf_counter() - start

        populations = np.array(result.populations, dtype=float)
        points.append(
            SweepPoint(
                amplitude_mhz=amplitude_mhz,
                populations=populations,
            )
        )

        p_initial = float(populations[initial])
        print(
            f"{amplitude_mhz:15.8g} {p_initial:12.6g} "
            f"{result.peak_photons:14.6g} {elapsed:9.3f}",
            flush=True,
        )

        if p_initial < args.population_threshold:
            break
        amplitude_mhz *= args.amplitude_factor
    else:
        print(
            f"warning: reached --max-points={args.max_points} without the "
            f"initial-state population dropping below "
            f"{args.population_threshold:g}"
        )

    return points


def print_sweep_summary(
    initial: int,
    points: list[SweepPoint],
    threshold: float,
) -> None:
    last_above = None
    first_below = None
    for point in points:
        population = float(point.populations[initial])
        if population >= threshold:
            last_above = point
        elif first_below is None:
            first_below = point

    if first_below is None:
        print(f"  no sampled point below P = {threshold:g} within the sweep")
        return

    message = (
        f"  first P[{initial}] < {threshold:g} at "
        f"{first_below.amplitude_mhz:.8g} MHz "
        f"(P = {first_below.populations[initial]:.6g})"
    )
    if last_above is not None:
        message += (
            f"; last above at {last_above.amplitude_mhz:.8g} MHz "
            f"(P = {last_above.populations[initial]:.6g})"
        )
    print(message)


def plot_populations(
    sweeps: dict[int, list[SweepPoint]],
    threshold: float,
) -> None:
    """Plot final populations against amplitude, one panel per initial state."""
    plt = _load_pyplot()
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.5), sharey=True)

    for ax, initial in zip(axes, (0, 1)):
        points = sweeps[initial]
        amplitudes = np.array([point.amplitude_mhz for point in points])
        populations = np.array([point.populations for point in points])
        maxima = populations.max(axis=0)
        levels = np.flatnonzero(maxima > 1e-3)

        for level in levels:
            values = populations[:, level]
            # A log axis cannot show exact zeros; leave gaps instead.
            values = np.where(values > 0.0, values, np.nan)
            ax.plot(
                amplitudes,
                values,
                marker="o",
                markersize=3.0,
                linewidth=1.3,
                label=f"P[{level}]",
            )

        ax.axhline(
            threshold,
            color="0.4",
            linestyle=":",
            linewidth=1.0,
            label=f"P = {threshold:g}",
        )

        crossing = next(
            (
                point.amplitude_mhz
                for point in points
                if point.populations[initial] < threshold
            ),
            None,
        )
        if crossing is not None:
            ax.axvline(
                crossing,
                color="C3",
                linestyle="--",
                linewidth=1.0,
                label=f"first below {threshold:g} at {crossing:.4g} MHz",
            )

        ax.set_title(f"initial state |{initial}>")
        ax.set_xlabel("drive amplitude (MHz)")
        ax.set_yscale("log")
        ax.set_ylim(bottom=min(PLOT_POPULATION_FLOOR, 0.5 * threshold))
        ax.grid(True, which="both", alpha=0.25)
        ax.legend(fontsize=8, ncol=2)

    axes[0].set_ylabel("final population")
    fig.suptitle("Final transmon populations after drive and ring-down")
    fig.tight_layout()
    plt.show()


def main() -> None:
    args = parse_args()
    validate_args(args)

    if not args.no_plot:
        # Fail before the long sweep if matplotlib is unavailable.
        _load_pyplot()

    # Qubit energies from the requested transition frequencies.  The inversion
    # is defined at N_g = 0; N_g enters the estimates and the simulation, but
    # not the inversion.
    try:
        energies = ej_ec_from_frequencies(
            args.f01_mhz, args.f12_mhz, n_cut=args.n_cut
        )
    except (ValueError, RuntimeError) as exc:
        raise SystemExit(f"cannot invert f01/f12: {exc}") from exc

    # The drive frequency is a placeholder here; the estimates below do not
    # depend on it.
    probe = Circuit(
        E_C_h_mhz=energies.E_C_h_mhz,
        E_J_h_mhz=energies.E_J_h_mhz,
        resonator_freq_mhz=args.resonator_freq_mhz,
        drive_freq_mhz=args.resonator_freq_mhz,
        coupling_mhz=1.0,
        kappa_mhz=args.kappa_mhz,
        N_g=args.n_g,
        n_cut=args.n_cut,
    )

    # The second-order dispersive estimate diverges near a transmon transition,
    # and the library's exact-equality guard cannot see a near miss.  Reject a
    # bare resonator that is too close to any retained transition.
    basis = build_basis(probe)
    detuning_mhz = np.abs(
        basis.energies[:, None] - basis.energies[None, :] - probe.omega_r
    ) / (2.0 * math.pi * 1e-3)
    np.fill_diagonal(detuning_mhz, np.inf)
    closest_mhz = float(detuning_mhz.min())
    if closest_mhz < 10.0 * args.kappa_mhz:
        raise SystemExit(
            f"--resonator-freq-mhz is {closest_mhz:.6g} MHz from a transmon "
            "transition; the second-order dispersive estimate needs at least "
            "ten linewidths of detuning"
        )

    # A unit coupling makes the sign of the second-order shift difference
    # visible, so the requested magnitude of 2*chi can be given its physical
    # sign before it is converted to |g|.
    try:
        probe_estimate = midpoint_drive_freq_estimate(probe)
    except ValueError as exc:
        raise SystemExit(
            f"cannot estimate the dispersive shift: {exc}"
        ) from exc
    shift_gap = (
        probe_estimate.shift_level1_mhz - probe_estimate.shift_level0_mhz
    )
    if shift_gap == 0.0:
        raise SystemExit(
            "the circuit has no state-dependent dispersive shift; "
            "check --resonator-freq-mhz"
        )
    chi_mhz = 0.5 * math.copysign(args.dispersive_shift_mhz, shift_gap)
    try:
        coupling_mhz = coupling_from_chi_estimate(probe, chi_mhz)
    except ValueError as exc:
        raise SystemExit(
            f"cannot convert 2*chi to g: {exc}"
        ) from exc

    circuit = replace(probe, coupling_mhz=coupling_mhz)
    try:
        estimate = midpoint_drive_freq_estimate(circuit)
    except ValueError as exc:
        raise SystemExit(
            f"cannot estimate the drive frequency: {exc}"
        ) from exc
    circuit = replace(circuit, drive_freq_mhz=estimate.midpoint_freq_mhz)

    total_us = args.active_us + args.idle_us
    estimated_shift_mhz = (
        estimate.shift_level1_mhz - estimate.shift_level0_mhz
    )
    print(f"pulse duration:       {total_us:g} us")
    print(f"qubit f01 (input):    {args.f01_mhz:.12g} MHz")
    print(f"qubit f12 (input):    {args.f12_mhz:.12g} MHz")
    print(f"  E_C/h:              {energies.E_C_h_mhz:.12g} MHz")
    print(f"  E_J/h:              {energies.E_J_h_mhz:.12g} MHz")
    print(f"  achieved f01 (N_g=0): {energies.f01_mhz:.12g} MHz")
    print(f"  achieved f12 (N_g=0): {energies.f12_mhz:.12g} MHz")
    print(f"kappa / (2*pi):       {args.kappa_mhz:.12g} MHz")
    print(
        f"2*chi / (2*pi):       {args.dispersive_shift_mhz:.12g} MHz"
        "  (requested magnitude)"
    )
    print(f"g / (2*pi):           {coupling_mhz:.12g} MHz")
    print(f"resonator freq:       {estimate.resonator_freq_mhz:.12g} MHz")
    print(f"  shift level 0:      {estimate.shift_level0_mhz:+.12g} MHz")
    print(f"  shift level 1:      {estimate.shift_level1_mhz:+.12g} MHz")
    print(
        f"  dispersive shift:   {estimated_shift_mhz:+.12g} MHz"
        "  (f_e - f_g = 2*chi)"
    )
    if args.n_g != 0.0:
        print(
            f"note: f01/f12 were inverted at N_g = 0; the simulation uses "
            f"N_g = {args.n_g:g}"
        )
    print(f"drive freq (f_mid):   {estimate.midpoint_freq_mhz:.12g} MHz")
    print(
        f"requested max step:   {args.dt_ns:g} ns "
        f"(fixed-step, not convergence-checked)"
    )
    print(
        f"amplitude sweep:      start {args.amplitude_mhz:g} MHz, "
        f"factor {args.amplitude_factor:g}, "
        f"stop below P = {args.population_threshold:g}"
    )

    sweeps = {}
    for initial in (0, 1):
        points = run_sweep(circuit, args, initial)
        sweeps[initial] = points
        print_sweep_summary(initial, points, args.population_threshold)

    if not args.no_plot:
        plot_populations(sweeps, threshold=args.population_threshold)


if __name__ == "__main__":
    main()
