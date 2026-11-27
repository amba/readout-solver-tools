"""From repo root: source venv/bin/activate; OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src python benchmarks/fixed_step.py"""
import ctypes as ct
from functools import partial
from pathlib import Path
from statistics import median
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import numpy as np
from numba import njit
from readout_solver_tools import core

circuit = core.Circuit(200, 20000, 7000, 7000, 50, 0.1, 0, 50)
pulse = [core.PulseSegment(a, 0, 50) for a in (50, 0)]


@njit
def cached_loop(psi0, matrix, charge, t, te, tm, ae, am, gr, gi, g, phase=None):
    psi = psi0.copy()
    q = 0.0
    for j in range(psi.size):
        q += (psi[j].real**2 + psi[j].imag**2) * charge[j]
    b, peak = 0j, 0.0
    for i in range(tm.size):
        tau = (t[i+1] - t[i]) / 2
        for half in range(2):
            theta = te[i+1] - tm[i] if half else tm[i] - te[i]
            scale = 2*g*(theta + core._theta_b(b, q, tau, g, gr, gi))
            for j in range(psi.size):
                psi[j] *= np.exp(-1j * scale * charge[j])
            b = core._b_update(b, q, tau, g, gr, gi)
            field = b + (ae[i+1] if half else am[i])
            peak = max(peak, field.real**2 + field.imag**2)
            if half == 0:
                if phase is None:
                    psi = matrix @ psi
                else:
                    coeff = matrix.T @ psi
                    coeff *= phase
                    psi = matrix @ coeff
                q = 0.0
                for j in range(psi.size):
                    q += (psi[j].real**2 + psi[j].imag**2) * charge[j]
    return psi, b, peak, np.empty(0, np.complex128)


def numba_cached(psi, v, e, q, t, te, tm, ae, am, gr, gi, g, wd, trace, *, phase_only=False):
    h = t[1] - t[0]
    assert not trace and np.allclose(np.diff(t), h, atol=2e-14, rtol=0)
    phase = np.exp(-1j*e*h)
    if phase_only:
        return cached_loop(psi, v, q, t, te, tm, ae, am, gr, gi, g, phase)
    matrix = (v * phase) @ v.T
    return cached_loop(psi, matrix, q, t, te, tm, ae, am, gr, gi, g)


def wrap_c(run, cached):
    def kernel(psi, v, e, q, t, te, tm, ae, am, gr, gi, g, wd, trace):
        h = t[1] - t[0]
        assert not trace and abs(complex(gr, gi)*h/2) > 1e-4
        assert np.allclose(np.diff(t), h, atol=2e-14, rtol=0)
        matrix = (v * np.exp(-1j*e*h)) @ v.T if cached else v
        psi = psi.copy()
        b, peak = np.empty(1, complex), np.empty(1)
        arrays = [np.ascontiguousarray(a) for a in (matrix, e, psi, q, te, tm, ae, am)]
        assert [a.dtype for a in arrays] == [np.complex128, np.float64, np.complex128,
                                             np.float64, np.float64, np.float64,
                                             np.complex128, np.complex128]
        run(len(q), len(tm), cached, *(a.ctypes.data for a in arrays),
            h, gr, gi, g, b.ctypes.data, peak.ctypes.data)
        return psi, b[0], peak[0], np.empty(0, complex)
    return kernel


with TemporaryDirectory() as tmp:
    so = Path(tmp)/'kernel.so'
    subprocess.run(['cc','-O3','-std=c99','-shared','-fPIC',Path(__file__).with_suffix('.c'),
                    '-lblas','-lm','-o',so], check=True)
    run = ct.CDLL(str(so)).run
    run.restype = None
    run.argtypes = [ct.c_int]*3 + [ct.c_void_p]*8 + [ct.c_double]*4 + [ct.c_void_p]*2
    ref = None
    for name, kernel in [('Numba', core._propagate_numba), ('Numba cached', numba_cached),
                         ('Numba phase only', partial(numba_cached, phase_only=True)),
                         ('C', wrap_c(run, False)),
                         ('C cached', wrap_c(run, True))]:
        inner, total = [], []
        def timed(*args):
            start = perf_counter()
            out = kernel(*args)
            inner.append(perf_counter()-start)
            return out
        with patch.object(core, '_propagate_numba', timed):
            for _ in range(8):
                start = perf_counter()
                result = core.simulate(circuit, pulse, core.FixedStep(0.02))
                total.append(perf_counter()-start)
        observables = np.r_[result.final_charge_state, result.populations,
                            result.final_alpha, result.peak_photons]
        if ref is None:
            ref = observables
        np.testing.assert_allclose(observables, ref, rtol=1e-9, atol=1e-10)
        print(f'{name}: kernel {median(inner[1:])*1000:.2f} ms, solve {median(total[1:])*1000:.2f} ms,'
              f' max abs difference {max(abs(ref-observables)):.3g}')
