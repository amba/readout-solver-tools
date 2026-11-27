# readout-solver-tools

A pip-installable NumPy/SciPy reference solver for the non-RWA semiclassical
transmon--resonator equations in `plan-numerics-v1.txt`. Maximum photon number
follows the sampled-peak simplification in `plan-photon-number.txt`, which
supersedes the intrastep peak refinement described in the numerical plan.

The propagator uses the full static transmon charge basis, a precomputed dense
static transmon propagator, the closed-form drive-only resonator response
(including the counter-rotating term), and a second-order Strang composition.
The Strang step size is uniform over the whole pulse, so the transmon
propagator is built once per propagation pass (and rebuilt when convergence
mode refines the step). The time-stepping loop is compiled with
Numba, which is a required dependency; there is no custom compiled extension.

## Install

```bash
python -m pip install .
```

For tests:

```bash
python -m pip install ".[test]"
python -m pytest
```

The Strang time-stepping loop runs as a Numba-compiled kernel in the solver
module. Peak photon number is tracked at the midpoint and endpoint of every
Strang step as the pulse propagates; there is no separate peak scan. The first
call after a cache miss pays a one-time JIT compilation cost; later calls reuse
the compiled kernels and the on-disk Numba cache. If the installed package
directory is read-only, the disk cache cannot be written, so each new process
may recompile.

A ready-to-run example is provided in
[`examples/two_segment_ringdown.py`](examples/two_segment_ringdown.py).

## Units and conventions

* All times are nanoseconds.
* `E_C_h_mhz` and `E_J_h_mhz` are `E_C/h` and `E_J/h` in MHz.
* Resonator and drive frequencies, `g/(2*pi)`, `kappa/(2*pi)`, and each
  segment's `epsilon/(2*pi)` are in MHz.
* Frequency inputs are converted once to angular rates in rad/ns by
  multiplying by `2*pi*1e-3`.
* `Delta = omega_r - omega_d`; the resonator damping term is `-kappa*alpha/2`.
* `N_g` is a fixed offset charge in units of `2e` and must lie in
  `[-0.5, 0.5]`.
* `n_cut` is positive. The charge window is `-n_cut, ..., +n_cut`, so there
  are `2*n_cut + 1` charge states with open ends.
* Segments are `(amplitude_mhz, phase_rad, duration_ns)` and have positive
  duration. In the physical frame the forcing is
  `epsilon_j cos(omega_d*t + phi_j)`, with `t` measured from pulse start.
* The resonator starts at `alpha = 0`.
* `initial` is either a zero-based level index or a normalized complex vector
  in the undriven eigenbasis at the supplied `N_g`.

The returned `Basis` contains the charge grid, energies, and real eigenvector
matrix. Eigenvectors are sign-fixed so that the largest-magnitude charge
component is positive, with the first index winning a tie. This makes coherent
inputs reproducible.

## Example

```python
from readout_solver_tools import (
    Circuit, PulseSegment, Convergence, simulate,
)

circuit = Circuit(
    E_C_h_mhz=300.0,
    E_J_h_mhz=8000.0,
    resonator_freq_mhz=6500.0,
    drive_freq_mhz=6500.0,
    coupling_mhz=80.0,
    kappa_mhz=2.0,
    N_g=0.05,
    n_cut=12,
)

segments = [
    PulseSegment(amplitude_mhz=70.0, phase_rad=0.0, duration_ns=0.8),
    PulseSegment(amplitude_mhz=45.0, phase_rad=0.6, duration_ns=0.6),
]

result = simulate(
    circuit,
    segments,
    Convergence(
        initial_dt_ns=0.02,
        population_tol=1e-5,
        photon_tol=1e-7,
        max_refinements=6,
    ),
    initial=0,
    collect_trace=True,
)

print(result.populations)
print(result.peak_photons, result.peak_abs_alpha)
print(result.final_step_cap_ns, result.refinement_count, result.converged)
print(result.times_ns, result.alpha)
```

For a fixed maximum step use `FixedStep(dt_ns=0.005)`. Fixed-step results do
not make a convergence claim.

## Outputs

`SimulationResult` provides:

* `populations[k] = |<k|psi(T)>|^2` in the same undriven basis used for input.
* `peak_photons = max |alpha(t)|^2` sampled at the midpoint and end of every
  Strang step over the whole pulse, and `peak_abs_alpha = sqrt(peak_photons)`.
  The maximum can fall between sample times, so this is an estimate.
* `final_alpha`, the final rotating-frame field.
* `times_ns` and `alpha` when `collect_trace=True`. These are the accepted
  run's uniform step endpoints, starting at `t=0` and ending at `T`; segment
  boundaries generally fall inside a step. `alpha` is in the rotating frame of
  the numerical plan.
* Convergence metadata: `final_step_cap_ns`, `refinement_count`,
  `population_change`, `photon_change`, and `converged`.
  `final_step_cap_ns` and `initial_step_cap_ns` report the uniform step size
  actually used, which is no larger than the requested maximum.
* The transmon `basis`, initial/final eigenbasis amplitudes, final charge
  state, and edge populations.

Trace collection is independent of propagation: it only records the already
computed endpoint fields and cannot change the peak estimate or the
convergence decision.

## Accuracy modes

`FixedStep(dt_ns)` uses the requested value as a maximum step. The whole pulse
is covered by N = ceil(T / dt_ns) equal steps of size h = T / N, so one step
size is used everywhere. Segment boundaries generally fall inside a step; the
closed-form drive response still resolves them exactly. A requested step
comparable to or larger than T therefore yields very few steps, so choose
dt small enough to resolve the segments that matter.

`Convergence(initial_dt_ns, population_tol, photon_tol, max_refinements)`
reruns the entire pulse from the same initial state, holding `n_cut` fixed.
Each refinement doubles N, which halves the single uniform step exactly. For
each coarse/fine pair it computes

```text
population change = max_k |P_k(fine) - P_k(coarse)|
photon change     = |peak_photons(fine) - peak_photons(coarse)|
```

and accepts the finer run only when both are within tolerance. If the
refinement limit is reached, `converged` is `False`, the last changes are
reported, and a `RuntimeWarning` is issued. The starting step is clipped to a
conservative validated cap that resolves the carrier, cavity, coupling, and
populated transmon transitions; the cap is deliberately not a simple fraction
of the carrier period. A warning is issued if `initial_dt_ns` exceeds this cap.
The optional `start_dt_cap_ns` override is clipped to the same validated cap,
so it cannot bypass the carrier-alias guard.

`peak_photons` is sampled at the midpoint and end of every Strang step while
the pulse propagates; there is no separate peak scan or intrastep extremum
search. Because segment boundaries are not forced onto the grid, a peak at a
boundary is not sampled specially: it is seen only if the boundary happens to
coincide with a sample, otherwise through the adjacent step samples. This
estimate can
miss a maximum between sample times. In convergence
mode the sampled peak is compared directly between the coarse and halved runs.
That comparison is a heuristic: both grids can miss the same maximum, so it
does not replace the carrier-alias guard in `validated_max_step_ns`. If a
tighter peak estimate is needed, use a smaller step.

## Performance

For a 20 us, two-segment pulse with `f_res = 7 GHz`, `E_C/h = 200 MHz`,
`E_J/h = 20 GHz`, `g/(2*pi) = 50 MHz`, `kappa/(2*pi) = 100 kHz`, `n_cut = 50`,
and a fixed step of `0.02 ns`, the warm Numba path runs in about 7 s on the
development machine. The first call after a cache miss includes one-time
compilation.

## Independent checks included in the package

`analytic_drive_only` gives the exact `g = 0` rotating-frame cavity field,
including the counter-rotating drive, for comparison with the propagator.
`simulate_unsplit` integrates the original equations directly with SciPy
DOP853 as a resolved unsplit reference for nonzero coupling.

The test suite covers the `g = 0` phase-change pulse, sampled-peak convergence
when halving the step, both gate-charge endpoints, cutoff refinement, trace
on/off agreement, resonant and dispersive coupled pulses against the unsplit
reference, the `gamma == 0` edge case, and the refinement-limit failure path.

## License

Apache License 2.0. Copyright 2026. See [`LICENSE`](LICENSE).
