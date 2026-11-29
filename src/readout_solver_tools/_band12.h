#ifndef READOUT_SOLVER_TOOLS_BAND12_H
#define READOUT_SOLVER_TOOLS_BAND12_H

#include <Python.h>
#include <complex.h>
#include <string.h>

/* Dense row-major matrix; only columns within BAND12_RADIUS of the row
   contribute. core._BAND_RADIUS must stay equal to this value. */
enum { BAND12_RADIUS = 12, BAND12_FULL_START = 13 };

typedef void (*band12_matvec_fn)(const double complex *, const double complex *,
                                 double complex *, Py_ssize_t);

static void band12_portable(const double complex *matrix, const double complex *psi,
                            double complex *y, Py_ssize_t dim)
{
    for (Py_ssize_t i = 0; i < dim; ++i) {
        const Py_ssize_t lo = i < BAND12_RADIUS ? 0 : i - BAND12_RADIUS;
        const Py_ssize_t hi = i < dim - BAND12_RADIUS ? i + BAND12_FULL_START : dim;
        const double complex *row = matrix + i * dim;
        double re = 0, im = 0;
        for (Py_ssize_t k = lo; k < hi; ++k) {
            double a = creal(row[k]), b = cimag(row[k]);
            double x = creal(psi[k]), z = cimag(psi[k]);
            re += a*x - b*z;
            im += a*z + b*x;
        }
        y[i] = re + I*im;
    }
}

#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define BAND12_TARGET __attribute__((target("avx2,fma")))
#define BAND12_INLINE static inline BAND12_TARGET __attribute__((always_inline))

/* C complex doubles are interleaved real/imaginary doubles. Fixed-size
 * memcpy loads work with any complex-aligned buffer and respect aliasing. */
BAND12_INLINE __m256d band12_load2(const double complex *p)
{
    __m256d v;
    memcpy(&v, p, sizeof v);
    return v;
}

BAND12_INLINE __m128d band12_load1(const double complex *p)
{
    __m128d v;
    memcpy(&v, p, sizeof v);
    return v;
}

/* Delay the lane swap and the alternating signs until after summation. */
BAND12_INLINE void band12_pair(const double complex *m, const double complex *p,
                               __m256d *r, __m256d *s)
{
    __m256d a = band12_load2(m), x = band12_load2(p);
    *r = _mm256_fmadd_pd(a, _mm256_movedup_pd(x), *r);
    *s = _mm256_fmadd_pd(a, _mm256_permute_pd(x, 15), *s);
}

BAND12_INLINE __m128d band12_fold(__m256d r, __m256d s)
{
    __m256d t = _mm256_addsub_pd(r, _mm256_permute_pd(s, 5));
    return _mm_add_pd(_mm256_castpd256_pd128(t), _mm256_extractf128_pd(t, 1));
}

BAND12_INLINE __m128d band12_last(const double complex *m, const double complex *p,
                                  __m128d t)
{
    __m128d a = band12_load1(m), x = band12_load1(p);
    t = _mm_fmadd_pd(a, _mm_movedup_pd(x), t);
    return _mm_addsub_pd(t, _mm_mul_pd(_mm_permute_pd(a, 1), _mm_permute_pd(x, 3)));
}

/* Interior rows always span the full 2*RADIUS+1 window. The three-accumulator
   unroll assumes the window divides into groups of six, so changing the radius
   must revisit this kernel; the assert makes that a build error. */
_Static_assert(BAND12_RADIUS == 12, "band12_full is specialized for radius 12");

BAND12_INLINE __m128d band12_full(const double complex *m, const double complex *p)
{
    __m256d r0 = _mm256_setzero_pd(), s0 = r0, r1 = r0, s1 = r0, r2 = r0, s2 = r0;
    for (int k = 0; k < 2*BAND12_RADIUS; k += 6) {
        band12_pair(m+k, p+k, &r0, &s0);
        band12_pair(m+k+2, p+k+2, &r1, &s1);
        band12_pair(m+k+4, p+k+4, &r2, &s2);
    }
    return band12_last(m+2*BAND12_RADIUS, p+2*BAND12_RADIUS,
        band12_fold(_mm256_add_pd(_mm256_add_pd(r0,r1),r2),
                    _mm256_add_pd(_mm256_add_pd(s0,s1),s2)));
}

BAND12_INLINE void band12_edge(const double complex *m, const double complex *p,
                               double complex *y, int n)
{
    __m256d r = _mm256_setzero_pd(), s = r;
    int k = 0;
    for (; k+1 < n; k += 2)
        band12_pair(m+k, p+k, &r, &s);
    __m128d t = band12_fold(r,s);
    if (k < n) t = band12_last(m+k, p+k, t);
    memcpy(y, &t, sizeof t);
}

static BAND12_TARGET void band12_avx2(const double complex *matrix, const double complex *psi,
                                      double complex *y, Py_ssize_t dim)
{
    Py_ssize_t i = 0;
    for (; i < BAND12_RADIUS && i < dim; ++i) {
        int n = (int)(i+BAND12_FULL_START < dim ? i+BAND12_FULL_START : dim);
        band12_edge(matrix+i*dim, psi, y+i, n);
    }
    for (; i < dim-BAND12_RADIUS; ++i) {
        Py_ssize_t k = i-BAND12_RADIUS;
        __m128d t = band12_full(matrix+i*dim+k, psi+k);
        memcpy(y+i, &t, sizeof t);
    }
    for (; i < dim; ++i) {
        Py_ssize_t k = i-BAND12_RADIUS;
        band12_edge(matrix+i*dim+k, psi+k, y+i, (int)(dim-k));
    }
}
#undef BAND12_INLINE
#undef BAND12_TARGET
#endif

static inline band12_matvec_fn band12_select(void)
{
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"))
        return band12_avx2;
#endif
    return band12_portable;
}

#endif
