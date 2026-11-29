=====================
readout-solver-tools
=====================

A pip-installable NumPy/SciPy reference solver for the non-RWA semiclassical
transmon--resonator equations in ``plan-numerics-v1.txt``. Maximum photon
number follows the sampled-peak simplification in ``plan-photon-number.txt``,
which supersedes the intrastep peak refinement described in the numerical plan.

The propagator uses the full static transmon charge basis, a precomputed dense
static transmon propagator, the closed-form drive-only resonator response
(including the counter-rotating term), and a second-order Strang composition.
The Strang step size is uniform over the whole pulse, so the transmon
propagator is built once per propagation pass (and rebuilt when convergence
mode refines the step). The default time-stepping loop is compiled with Numba.
Pass ``backend="c"`` to ``simulate`` for a compiled FP64 C loop usable in
either accuracy mode, including when collecting a trace.

The C loop uses one banded matrix multiply and never repacks the propagator:
entries up to 12 charge indices from the diagonal are read straight from the
existing dense array, using AVX2/FMA when available. Charges are rotated as a
block with one phase recurrence, and the drive field and its integral are
sampled together. Building the optional extension from source requires a
compiler with C99 complex support and Python development headers.

Banding is an approximation, so ``backend="c"`` checks every propagation pass
before it starts: the largest absolute row sum outside the band must stay at or
below ``1e-12``. Otherwise the pass uses the dense Numba kernel and a
``RuntimeWarning`` explains why. This screens the matrix truncation; it is not
a tolerance guarantee on final observables, so compare against
``backend="numba"`` when validating a new parameter or step regime. For the
gate-charge example (3.000/2.850 GHz transmon, ``n_cut=50``) a 20 us pulse at
``dt_ns=0.02`` passes the screen and agrees with Numba to about ``5e-12`` in
populations, while a 0.05 ns step is rejected and shows ``1e-8``. Because the
screen depends on the circuit, a step that works for one transmon may fall back
to Numba for another.

The extension is optional: if it could not be built, importing it fails and
``backend="c"`` raises ``ImportError`` instead of silently running Numba.

Install
=======

.. code-block:: bash

   python -m pip install .

For tests:

.. code-block:: bash

   python -m pip install ".[test]"
   python -m pytest

Peak photon number is tracked at the midpoint and endpoint of every
Strang step as the pulse propagates; there is no separate peak scan. With Numba, the first
call after a cache miss pays a one-time JIT compilation cost; later calls reuse
the compiled kernels and the on-disk Numba cache. If the installed package
directory is read-only, the disk cache cannot be written, so each new process
may recompile.

A ready-to-run example is provided in
`examples/two_segment_ringdown.py <examples/two_segment_ringdown.py>`_; it
always applies the drive at the estimated midpoint frequency described below,
sweeps the drive amplitude separately for initial levels 0 and 1 until the
initial-state population falls below 0.9, and plots the final populations
against drive amplitude. The qubit is specified by ``--f01-mhz`` and
``--f12-mhz``; ``--kappa-mhz`` and ``--dispersive-shift-mhz`` (the magnitude of
``2*chi/(2*pi)``) default to 1 MHz, and ``g/(2*pi)`` is derived from that
dispersive shift. Plotting needs matplotlib, available with
``python -m pip install ".[examples]"``; use ``--no-plot`` for a headless run.

Units and conventions
=====================

* All times are nanoseconds.
* ``E_C_h_mhz`` and ``E_J_h_mhz`` are ``E_C/h`` and ``E_J/h`` in MHz.
* Resonator and drive frequencies, ``g/(2*pi)``, ``kappa/(2*pi)``, and each
  segment's ``epsilon/(2*pi)`` are in MHz.
* Frequency inputs are converted once to angular rates in rad/ns by
  multiplying by ``2*pi*1e-3``.
* ``Delta = omega_r - omega_d``; the resonator damping term is
  ``-kappa*alpha/2``.
* ``N_g`` is a fixed offset charge in units of ``2e`` and must lie in
  ``[-0.5, 0.5]``.
* ``n_cut`` is positive. The charge window is ``-n_cut, ..., +n_cut``, so there
  are ``2*n_cut + 1`` charge states with open ends.
* Segments are ``(amplitude_mhz, phase_rad, duration_ns)`` and have positive
  duration. In the physical frame the forcing is
  ``epsilon_j cos(omega_d*t + phi_j)``, with ``t`` measured from pulse start.
* The resonator starts at ``alpha = 0``.
* ``initial`` is either a zero-based level index or a normalized complex vector
  in the undriven eigenbasis at the supplied ``N_g``.

The returned ``Basis`` contains the charge grid, energies, and real
eigenvector matrix. Eigenvectors are sign-fixed so that the largest-magnitude
charge component is positive, with the first index winning a tie. This makes
coherent inputs reproducible.

Example
=======

.. code-block:: python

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

For a fixed maximum step use ``FixedStep(dt_ns=0.005)``. Fixed-step results do
not make a convergence claim.

Drive frequency for equal peak photon numbers
=============================================

``midpoint_drive_freq_estimate(circuit)`` returns a ``MidpointEstimate`` with
the bare frequency, both state-dependent shifts, and the midpoint frequency
halfway between the two state-dependent resonator frequencies. It
diagonalizes the undriven transmon at ``N_g`` and forms the second-order
dispersive shifts

.. code-block:: text

   delta f_j = g_f^2 sum_{k != j} |Q_jk|^2 (1/(d_jk + f_r) + 1/(d_jk - f_r))

for the initial levels ``j = 0, 1``, where ``Q_jk = <j|n - N_g|k>``, the signed
transition frequencies are ``d_jk = (E_j - E_k)/h``, ``g_f = g/(2 pi)``, and
all frequencies are in MHz. ``circuit.coupling_mhz`` already stores
``g/(2 pi)`` in MHz. Both rotating and counter-rotating denominators are kept.
The sum is truncated at ``n_cut``, so use enough charge states for converged
shifts, and ``resonator_freq_mhz`` must not coincide with a retained transition
when the coupling is nonzero (a coincident transition raises ``ValueError``).
The returned estimate contains the bare resonator frequency, both shifts, and

.. code-block:: text

   f_mid = f_r + (delta f_0 + delta f_1) / 2.

The inverse is available as ``coupling_from_chi_estimate(circuit, chi_mhz)``.
It takes the conventional dispersive shift

.. code-block:: text

   chi = (f_e - f_g) / 2 = (delta f_1 - delta f_0) / 2

and returns ``|g| / (2 pi)`` in MHz, matching ``Circuit.coupling_mhz``. Because
each ``delta f_j`` is quadratic in ``g_f``, the truncated second-order sum
inverts exactly as

.. code-block:: text

   g_f = sqrt(2 chi / (S_1 - S_0)),

where ``S_j = delta f_j / g_f^2`` is evaluated with the same transmon
parameters, ``N_g``, ``f_r``, and ``n_cut`` that define ``chi``. ``chi`` must
be the full second-order shift difference, including the counter-rotating
terms; an RWA value or a measured chi from a different model biases the result.
``chi`` may be negative and must have the same sign as ``S_1 - S_0``;
``chi = 0`` returns 0 without diagonalizing. Only the coupling magnitude is
recovered, since its sign is not identifiable. The circuit's stored coupling is
ignored. The forward estimate's perturbative condition,
``|d_jk +- f_r| >> |g_f Q_jk|`` for appreciably coupled transitions, applies
here as well. For nonzero ``chi``, a non-finite or too-large value, a sign
mismatch, equal shift coefficients, or a resonator coincident with a retained
transition raises ``ValueError``.

In the weak-drive, steady-state limit this midpoint gives equal photon numbers
for two equal-linewidth resonances. The drive frequency stored in the circuit
is ignored. For a finite pulse, the peak-photon crossing nearest ``f_mid``,

.. code-block:: text

   D(f) = max_t |alpha_0(t; f)|^2 - max_t |alpha_1(t; f)|^2 = 0,

can be located by simulating the same pulse from each initial state, as
described in ``midpoint-estimation.txt``.

.. code-block:: python

   from dataclasses import replace

   from readout_solver_tools import (
       Circuit,
       coupling_from_chi_estimate,
       midpoint_drive_freq_estimate,
   )

   circuit = Circuit(
       E_C_h_mhz=200.0,
       E_J_h_mhz=20000.0,
       resonator_freq_mhz=7000.0,
       drive_freq_mhz=7000.0,  # ignored by the estimate
       coupling_mhz=50.0,
       kappa_mhz=0.1,
       n_cut=50,
   )
   estimate = midpoint_drive_freq_estimate(circuit)
   print(estimate.shift_level0_mhz, estimate.shift_level1_mhz)
   chi = 0.5 * (estimate.shift_level1_mhz - estimate.shift_level0_mhz)
   print(chi, coupling_from_chi_estimate(circuit, chi))
   circuit = replace(circuit, drive_freq_mhz=estimate.midpoint_freq_mhz)

Transmon energies from transition frequencies
=============================================

``ej_ec_from_frequencies(f01_mhz, f12_mhz)`` inverts the qubit transitions

.. code-block:: text

   f01 = (E_1 - E_0) / h,    f12 = (E_2 - E_1) / h

to the ``E_J/h`` and ``E_C/h`` used by ``Circuit``. It diagonalizes the same
undriven charge-basis Hamiltonian at ``N_g = 0`` and solves for the two energies
with a Newton iteration, using the leading-order transmon result

.. code-block:: text

   E_C/h = f01 - f12,
   E_J/h = (f01 + E_C/h)^2 / (8 E_C/h)

only as the starting guess. The returned energies therefore reproduce the
requested transitions for the full charge-basis spectrum at the chosen
``n_cut``, including the higher-order correction that the closed form neglects
(for ``E_J/E_C`` near 100 the leading-order ``E_C/h`` can be roughly 10% high
and ``E_J/h`` roughly 8% low). A transmon requires ``0 < f12 < f01``; the
function raises ``ValueError`` otherwise.

.. code-block:: python

   from readout_solver_tools import ej_ec_from_frequencies

   result = ej_ec_from_frequencies(f01_mhz=5449.0, f12_mhz=5229.0)
   print(result.E_C_h_mhz, result.E_J_h_mhz)
   print(result.f01_mhz, result.f12_mhz, result.anharmonicity_mhz)

The charge cutoff ``n_cut`` (default 50) is a convergence parameter: the
returned values satisfy the requested frequencies for that cutoff, and the
result is converged once levels 0, 1, and 2 no longer change with ``n_cut``.
Because the returned frequencies always match the request, they do not reveal
cutoff error. Use more charge states for very small anharmonicities, where
``E_J/E_C`` and the wavefunction width are larger, and increase ``n_cut`` until
the energies stop changing (for a 1 MHz anharmonicity, ``n_cut = 50`` is not
sufficient). The optional ``tol_mhz`` and ``max_iterations`` control the Newton
solve; a non-finite or non-positive solve, or failure to converge within the
iteration limit, raises an error instead of returning silently inaccurate
values.

Ring-down amplitude calibration
===============================

``find_ringdown_amplitude`` locates the drive amplitude of a two-segment pulse
for which the final population of the initially populated transmon level
reaches a requested value (0.99 by default). The pulse is one driven segment
of ``active_ns`` followed by a zero-amplitude ring-down of ``idle_ns``:

.. code-block:: text

   [PulseSegment(amplitude, phase, active_ns),
    PulseSegment(0, 0, idle_ns)]

Every probe uses fixed-step accuracy with ``dt_ns`` as the maximum step, and
the amplitude is bisected until the bracket is no wider than
``amplitude_tol_mhz``. If the supplied bracket is already within the tolerance,
the lower bound is returned without a midpoint probe. The bounds must bracket
the target in the physical direction: the population at ``lower_mhz`` must be
at least the target and the population at ``upper_mhz`` at most the target;
otherwise ``ValueError`` is raised. The final population is not guaranteed to
be monotonic in amplitude, so the result is a crossing inside the bracket, not
necessarily the first or only one.

.. code-block:: python

   from readout_solver_tools import find_ringdown_amplitude

   result = find_ringdown_amplitude(
       circuit,
       lower_mhz=1.0,
       upper_mhz=5.0,
       active_ns=10000.0,
       idle_ns=10000.0,
       dt_ns=0.02,
       amplitude_tol_mhz=1e-3,
       check_step=True,
   )
   print(result.amplitude_mhz, result.final_population)
   print(result.bracket_mhz, result.converged, result.iterations)
   print(result.step_check_population_change, result.step_check_converged)

With ``check_step=True`` the returned amplitude is rerun with the actual
uniform step halved. If the initial-level population change is not below
``step_population_tol`` (default ``1e-3``), a ``RuntimeWarning`` is issued and
``step_check_converged`` is ``False``. This is a single local halving check,
not a full convergence claim. Reaching ``max_iterations`` before the amplitude
tolerance also issues a ``RuntimeWarning`` and sets ``converged = False``.
``evaluations`` records the initial bound probes and every bisection probe as
``RingdownEvaluation`` objects containing the amplitude, full final population
vector, peak photon number, and actual step. When the step check is enabled,
its full result is available as ``step_check_evaluation``.

Gate-charge dependence example
------------------------------

`examples/gate_charge_dependence.py
<examples/gate_charge_dependence.py>`_ repeats the calibration for 12 equally
spaced gate charges from ``N_g = 0`` to ``N_g = 0.5``, for initial levels 0 and
1. The coupling is derived once at ``N_g = 0`` and held fixed; the midpoint
drive frequency is recomputed at each gate charge. The amplitude bracket is
found automatically by geometrically increasing ``--amplitude-start-mhz``
until the population falls below the target.

.. code-block:: bash

   python examples/gate_charge_dependence.py
   python examples/gate_charge_dependence.py --active-us 0.1 --idle-us 0.1 --n-cut 10

Each run writes a timestamped folder under ``examples/``, for example
``examples/2026-01-31_12-00-00-gate-charge-dependence/``, containing:

* the exact script copy and command line,
* ``metadata.json`` with all arguments and circuit parameters,
* ``calibration.csv``, ``probe_summary.csv``, and long-format
  ``populations.csv`` with every evaluated amplitude and level population,
* ``amplitude_vs_gate_charge.png`` and one populations-versus-amplitude grid
  per initial state,
* ``run.log`` with the printed progress.

The folder is created as soon as the arguments are validated. Bracket-search
rows are flushed as each simulation finishes and bisection rows are written
when the calibration returns. After every completed calibration the amplitude
plot, the grid of the state just calibrated, and the metadata are refreshed, so
an interrupted run keeps the results produced so far. For gate charges other
than ``N_g = 0``, a resonator detuning below ten linewidths is reported as a
warning instead of aborting the run; the ``N_g = 0`` check remains fatal because
it defines the fixed coupling.

The full 20 us pulse is expensive; use shorter durations and a smaller
``--n-cut`` for a smoke test.

Outputs
=======

``SimulationResult`` provides:

* ``populations[k] = |<k|psi(T)>|^2`` in the same undriven basis used for
  input.
* ``peak_photons = max |alpha(t)|^2`` sampled at the midpoint and end of every
  Strang step over the whole pulse, and
  ``peak_abs_alpha = sqrt(peak_photons)``. The maximum can fall between sample
  times, so this is an estimate.
* ``final_alpha``, the final rotating-frame field.
* ``times_ns`` and ``alpha`` when ``collect_trace=True``. These are the accepted
  run's uniform step endpoints, starting at ``t=0`` and ending at ``T``; segment
  boundaries generally fall inside a step. ``alpha`` is in the rotating frame
  of the numerical plan.
* Convergence metadata: ``final_step_cap_ns``, ``refinement_count``,
  ``population_change``, ``photon_change``, and ``converged``.
  ``final_step_cap_ns`` and ``initial_step_cap_ns`` report the uniform step size
  actually used, which is no larger than the requested maximum.
* The transmon ``basis``, initial/final eigenbasis amplitudes, final charge
  state, and edge populations.

Trace collection is independent of propagation: it only records the already
computed endpoint fields and cannot change the peak estimate or the
convergence decision.

Accuracy modes
==============

``FixedStep(dt_ns)`` uses the requested value as a maximum step. The whole pulse
is covered by N = ceil(T / dt_ns) equal steps of size h = T / N, so one step
size is used everywhere. Segment boundaries generally fall inside a step; the
closed-form drive response still resolves them exactly. A requested step
comparable to or larger than T therefore yields very few steps, so choose
dt small enough to resolve the segments that matter.

``Convergence(initial_dt_ns, population_tol, photon_tol, max_refinements)``
reruns the entire pulse from the same initial state, holding ``n_cut`` fixed.
Each refinement doubles N, which halves the single uniform step exactly. For
each coarse/fine pair it computes

.. code-block:: text

   population change = max_k |P_k(fine) - P_k(coarse)|
   photon change     = |peak_photons(fine) - peak_photons(coarse)|

and accepts the finer run only when both are within tolerance. If the
refinement limit is reached, ``converged`` is ``False``, the last changes are
reported, and a ``RuntimeWarning`` is issued. The starting step is clipped to a
conservative validated cap that resolves the carrier, cavity, coupling, and
populated transmon transitions; the cap is deliberately not a simple fraction
of the carrier period. A warning is issued if ``initial_dt_ns`` exceeds this cap.
The optional ``start_dt_cap_ns`` override is clipped to the same validated cap,
so it cannot bypass the carrier-alias guard.

``peak_photons`` is sampled at the midpoint and end of every Strang step while
the pulse propagates; there is no separate peak scan or intrastep extremum
search. Because segment boundaries are not forced onto the grid, a peak at a
boundary is not sampled specially: it is seen only if the boundary happens to
coincide with a sample, otherwise through the adjacent step samples. This
estimate can
miss a maximum between sample times. In convergence
mode the sampled peak is compared directly between the coarse and halved runs.
That comparison is a heuristic: both grids can miss the same maximum, so it
does not replace the carrier-alias guard in ``validated_max_step_ns``. If a
tighter peak estimate is needed, use a smaller step.

Performance
===========

For a 20 us, two-segment pulse with ``f_res = 7 GHz``, ``E_C/h = 200 MHz``,
``E_J/h = 20 GHz``, ``g/(2*pi) = 50 MHz``, ``kappa/(2*pi) = 100 kHz``,
``n_cut = 50``, and a fixed step of ``0.02 ns``, the warm Numba path runs in
about 7 s on the development machine. The first call after a cache miss
includes one-time compilation.

Independent checks included in the package
==========================================

``analytic_drive_only`` gives the exact ``g = 0`` rotating-frame cavity field,
including the counter-rotating drive, for comparison with the propagator.
``simulate_unsplit`` integrates the original equations directly with SciPy
DOP853 as a resolved unsplit reference for nonzero coupling.

The test suite covers the ``g = 0`` phase-change pulse, sampled-peak convergence
when halving the step, both gate-charge endpoints, cutoff refinement, trace
on/off agreement, resonant and dispersive coupled pulses against the unsplit
reference, the ``gamma == 0`` edge case, the refinement-limit failure path, the
midpoint drive-frequency estimate against an explicit second-order sum and a
simulated peak-photon crossing, the coupling inversion round trip, and the
ring-down amplitude bisection including bracket validation, the optional
step-halving check, and its nonconvergence warning. The
transmon energy inversion is checked by round-tripping ``f01`` and ``f12``
through the charge-basis Hamiltonian, including cutoff convergence and
invalid-input handling.

License
=======

Apache License 2.0. Copyright 2026. See `LICENSE <LICENSE>`_.
