#!/usr/bin/env python3
"""Two-segment readout simulation: 10 us drive followed by 10 us ring-down.

The pulse amplitude was not specified in the request, so it is a command-line
option with a default of 50 MHz.  The drive frequency defaults to the bare
resonator frequency (7 GHz), and the initial transmon state defaults to level 0.

Example
-------
    python examples/two_segment_ringdown.py
    python examples/two_segment_ringdown.py --amplitude-mhz 25 --dt-ns 0.05
    python examples/two_segment_ringdown.py --active-us 0.001 --idle-us 0.001

The full 20 us pulse is a long fixed-step run.  Use the duration options for a
quick smoke test.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

try:
    from readout_solver_tools import Circuit, FixedStep, PulseSegment, simulate
except ModuleNotFoundError:
    # Allow running directly from a checkout without installing the package.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from readout_solver_tools import Circuit, FixedStep, PulseSegment, simulate


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--amplitude-mhz", type=float, default=50.0)
    parser.add_argument("--drive-freq-mhz", type=float, default=7000.0)
    parser.add_argument("--resonator-freq-mhz", type=float, default=7000.0)
    parser.add_argument("--active-us", type=float, default=10.0)
    parser.add_argument("--idle-us", type=float, default=10.0)
    parser.add_argument("--dt-ns", type=float, default=0.02)
    parser.add_argument("--n-cut", type=int, default=50)
    parser.add_argument("--n-g", type=float, default=0.0)
    parser.add_argument("--initial-level", type=int, default=0)
    parser.add_argument("--trace", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    circuit = Circuit(
        E_C_h_mhz=200.0,
        E_J_h_mhz=20000.0,
        resonator_freq_mhz=args.resonator_freq_mhz,
        drive_freq_mhz=args.drive_freq_mhz,
        coupling_mhz=50.0,
        kappa_mhz=0.1,  # kappa / (2*pi) = 100 kHz
        N_g=args.n_g,
        n_cut=args.n_cut,
    )

    segments = [
        PulseSegment(
            amplitude_mhz=args.amplitude_mhz,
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
        initial=args.initial_level,
        collect_trace=args.trace,
    )
    elapsed = time.perf_counter() - start

    total_us = args.active_us + args.idle_us
    print(f"pulse duration:       {total_us:g} us")
    print(f"wall time:            {elapsed:.3f} s")
    print(f"step size:            {result.final_step_cap_ns:g} ns")
    print(f"peak photons:         {result.peak_photons:.12g}")
    print(f"peak |alpha|:         {result.peak_abs_alpha:.12g}")
    print(f"final alpha:          {result.final_alpha:.12g}")
    print(f"edge populations:     {result.edge_populations}")

    populations = result.populations
    print("populations (first 30 levels):")
    for level, population in enumerate(populations[:30]):
        if population > 1e-4:
            print(f"  P[{level}] = {population:.12g}")
    print(f"  sum(P) = {np.sum(populations):.12g}")

    if result.times_ns is not None and result.alpha is not None:
        print(f"trace points:         {result.times_ns.size}")
        print(f"trace end:            t = {result.times_ns[-1]:g} ns, "
              f"alpha = {result.alpha[-1]:.12g}")


if __name__ == "__main__":
    main()
