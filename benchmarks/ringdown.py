"""Time the C ring-down solve against the checkout's public Numba solver.

From the repo root:
    source venv/bin/activate
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src python benchmarks/ringdown.py
"""
import argparse
import ctypes as ct
from pathlib import Path
from statistics import median
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from readout_solver_tools import Circuit, FixedStep, PulseSegment, simulate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--steps', type=int, default=5000, help='Steps over the 100 ns pulse')
    steps = parser.parse_args().steps
    if steps < 1:
        parser.error('--steps must be positive')
    circuit = Circuit(200, 20000, 7000, 7000, 50, 0.1, 0, 50)
    pulse = [PulseSegment(a, 0, 50) for a in (50, 0)]
    step = FixedStep(100.0 / steps)

    def numba_solve():
        r = simulate(circuit, pulse, step, initial=0, collect_trace=False)
        return r.final_charge_state, r.populations, r.final_alpha, r.peak_photons

    with TemporaryDirectory() as tmp:
        lib = Path(tmp) / 'ringdown.so'
        here = Path(__file__).parent
        subprocess.run(['cc', '-O3', '-std=c99', '-fPIC', '-shared', f'-DRINGDOWN_STEPS={steps}',
                        here/'ringdown.c', here/'fixed_step.c', '-llapack', '-lblas',
                        '-lm', '-o', lib], check=True)
        solve = ct.CDLL(str(lib)).solve
        solve.argtypes = [ct.c_void_p] * 4
        solve.restype = ct.c_int

        def c_solve():
            state, pop = np.empty(101, complex), np.empty(101)
            alpha, peak = np.empty(1, complex), np.empty(1)
            code = solve(*(a.ctypes.data for a in (state, pop, alpha, peak)))
            if code:
                raise RuntimeError(f'C solver failed: {code}')
            return state, pop, alpha[0], peak[0]

        # Warm both implementations, validate outputs, then alternate timing order.
        ref, candidate = numba_solve(), c_solve()
        for label, x, y in zip(('charge state', 'population', 'final alpha', 'peak photons'),
                               ref, candidate):
            np.testing.assert_allclose(x, y, rtol=1e-9, atol=1e-10)
            print(f'{label}: max absolute difference {np.max(np.abs(x-y)):.3g}')
        runs = {name: [] for name in ('Numba', 'C')}
        methods = [('Numba', numba_solve), ('C', c_solve)]
        for repeat in range(10):
            for name, method in (methods if repeat % 2 == 0 else reversed(methods)):
                start = perf_counter()
                method()
                runs[name].append(perf_counter() - start)
        for name, times in runs.items():
            q1, q3 = np.percentile(times, (25, 75))
            print(f'{name}: median {1000*median(times):.2f} ms '
                  f'(IQR {1000*q1:.2f}–{1000*q3:.2f} ms)')
        print(f'Speedup: {median(runs["Numba"])/median(runs["C"]):.2f}x')


if __name__ == '__main__':
    main()
