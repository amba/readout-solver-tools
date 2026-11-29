#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <complex.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

/* FP64 Strang kernel with an unpacked radius-12 banded matvec. Dense
   propagation is not implemented here; core falls back to Numba when the
   band would be too inaccurate. */
typedef double complex c128;

#include "_band12.h"

/* All coefficients are fixed over a run; only b and q change. */
typedef struct {
    double tau, g;
    c128 gamma, decay, one_minus, integral, second;
    int zero_gamma, small_z;
} HalfStep;

static HalfStep half_step(double tau, double gr, double gi, double g)
{
    HalfStep s = {0};
    s.tau = tau;
    s.g = g;
    s.gamma = gr + I * gi;
    s.zero_gamma = cabs(s.gamma) < 1e-14;
    if (!s.zero_gamma) {
        c128 z = s.gamma * tau;
        s.decay = cexp(-z);
        s.small_z = cabs(z) < 1e-4;
        if (s.small_z) {
            c128 p = 1 + z * (-0.5 + z * (1./6 + z * (-1./24)));
            s.one_minus = z * p;
            s.integral = tau * p;
            s.second = 0.5 + z * (-1./6 + z * (1./24 + z * (-1./120)));
        } else {
            /* -expm1(-z), retaining the real part near zero. */
            double x = -creal(z), y = -cimag(z), t = sin(0.5 * y);
            s.one_minus = (-expm1(x) * cos(y) + 2*t*t) - I * cimag(s.decay);
            s.integral = s.one_minus / s.gamma;
        }
    }
    return s;
}

/* Return the integral's imaginary part and advance b from the same old value. */
static double advance(const HalfStep *s, c128 *b, double q)
{
    double f = s->g * q, tau = s->tau;
    c128 old = *b, value;
    if (s->zero_gamma) {
        *b = old + f * tau;
        return cimag(old * tau + 0.5 * f * tau * tau);
    }
    c128 steady = f / s->gamma;
    *b = s->decay * old + steady * s->one_minus;
    if (s->small_z)
        value = old * s->integral + f * tau * tau * s->second;
    else
        value = old * s->one_minus / s->gamma + steady * (tau - s->integral);
    return cimag(value);
}

static inline double norm2(c128 z)
{
    return creal(z)*creal(z) + cimag(z)*cimag(z);
}

static inline c128 phase(double angle)
{
    return cos(angle) + I*sin(angle);
}

/* Adjacent charges differ by one, so one phase and the increment between
   neighbors give the whole rotation. The recurrence is renormalized every 16
   charges, which keeps its drift near one ulp without another sin/cos. */
static void rotate(c128 *x, const double *charge, Py_ssize_t n, double angle)
{
    double c = cos(angle), s = -sin(angle);
    double a = -angle * charge[0], pr = cos(a), pi = sin(a);
    for (Py_ssize_t j = 0; j < n; ++j) {
        double r = creal(x[j]), i = cimag(x[j]);
        x[j] = (pr*r-pi*i) + I*(pr*i+pi*r);
        double next = pr*c - pi*s;
        pi = pr*s + pi*c;
        pr = next;
        if ((j & 15) == 15) {
            double inv = 1.0/hypot(pr, pi);
            pr *= inv;
            pi *= inv;
        }
    }
}

/* Radius-12 banded Strang loop. The caller guarantees the truncation budget
   and a unit-spaced charge grid; see core._banded_ok. */
static void run(c128 *psi, const c128 *u, const double *charge,
                const double *te, const double *tm, const c128 *ae,
                const c128 *am, c128 *trace, c128 *tmp, Py_ssize_t dim,
                Py_ssize_t n, double h, double duration, double gr, double gi,
                double g, double omega, c128 *b_final, double *peak_final)
{
    band12_matvec_fn mv = band12_select();
    HalfStep s = half_step(h * 0.5, gr, gi, g);
    double q = 0, peak = 0, pending = 0;
    c128 *output = psi, b = 0;
    for (Py_ssize_t j = 0; j < dim; j++) q += norm2(psi[j])*charge[j];
    if (trace) trace[0] = 0;
    for (Py_ssize_t i = 0; i < n; i++) {
        double angle = 2*g*((tm[i]-te[i]) + advance(&s, &b, q));
        rotate(psi, charge, dim, pending + angle);
        peak = fmax(peak, norm2(am[i]+b));
        mv(u, psi, tmp, dim);
        c128 *swap = tmp; tmp = psi; psi = swap;
        q = 0;
        for (Py_ssize_t j = 0; j < dim; j++) q += norm2(psi[j])*charge[j];
        /* This rotation leaves q unchanged. Apply it together with the next
           first half-step, but advance and sample the field now. */
        pending = 2*g*((te[i+1]-tm[i]) + advance(&s, &b, q));
        c128 field = ae[i+1]+b;
        peak = fmax(peak, norm2(field));
        if (trace) trace[i+1] = field * phase(omega*(i+1 == n ? duration : (i+1)*h));
    }
    rotate(psi, charge, dim, pending);
    if (psi != output) memcpy(output, psi, dim*sizeof(*psi));
    *b_final = b;
    *peak_final = peak;
}

enum { PSI, U, Q, TE, TM, AE, AM, TRACE, COUNT };
static const char *const names[] = {
    "psi", "U", "q", "theta_end", "theta_mid", "a_end", "a_mid", "trace"
};

static int get_view(PyObject *obj, Py_buffer *v, int id)
{
    int output = id == PSI || id == TRACE;
    int real = id == Q || id == TE || id == TM;
    if (PyObject_GetBuffer(obj, v, PyBUF_C_CONTIGUOUS | PyBUF_FORMAT |
                                   (output ? PyBUF_WRITABLE : 0)) < 0)
        return -1;
    const char *fmt = v->format;
    if (fmt && (*fmt == '=' || *fmt == '@' ||
                *fmt == (PY_BIG_ENDIAN ? '>' : '<'))) ++fmt;
    if (!fmt || strcmp(fmt, real ? "d" : "Zd") ||
        v->itemsize != (real ? 8 : 16)) {
        PyErr_Format(PyExc_TypeError, "%s requires native %s", names[id],
                     real ? "float64" : "complex128");
        return -1;
    }
    if (!v->shape || v->ndim != (id == U ? 2 : 1) || v->suboffsets ||
        !PyBuffer_IsContiguous(v, 'C')) goto invalid;
    Py_ssize_t size = v->itemsize;
    for (int d = 0; d < v->ndim; ++d) {
        Py_ssize_t count = v->shape[d];
        if (count < 0 || (count && size > PY_SSIZE_T_MAX / count)) goto invalid;
        size *= count;
    }
    if (v->len != size || (size && (!v->buf || (uintptr_t)v->buf %
                           (real ? _Alignof(double) : _Alignof(c128))))) goto invalid;
    return 0;
invalid:
    PyErr_Format(PyExc_ValueError, "%s requires an aligned C-contiguous %dD buffer",
                 names[id], id == U ? 2 : 1);
    return -1;
}

static int overlap(const Py_buffer *a, const Py_buffer *b)
{
    uintptr_t x = (uintptr_t)a->buf, y = (uintptr_t)b->buf;
    return a->len && b->len && (x <= y ? y-x < (uintptr_t)a->len
                                        : x-y < (uintptr_t)b->len);
}

static PyObject *propagate(PyObject *self, PyObject *args)
{
    (void)self;
    PyObject *objs[COUNT], *result = NULL;
    Py_buffer v[COUNT] = {{0}};
    double h, duration, gr, gi, g, omega, peak;
    c128 b, *tmp = NULL;
    if (!PyArg_ParseTuple(args, "OOOOOOOOdddddd:propagate", &objs[PSI], &objs[U],
                          &objs[Q], &objs[TE], &objs[TM], &objs[AE], &objs[AM],
                          &objs[TRACE], &h, &duration, &gr, &gi, &g, &omega))
        return NULL;
    for (int i = 0; i < COUNT; ++i)
        if (get_view(objs[i], &v[i], i) < 0) goto done;
    Py_ssize_t dim = v[PSI].shape[0], n = v[TM].shape[0];
    if (v[U].shape[0] != dim || v[U].shape[1] != dim || v[Q].shape[0] != dim ||
        v[TE].shape[0] != n+1 || v[AE].shape[0] != n+1 || v[AM].shape[0] != n ||
        (v[TRACE].len && v[TRACE].shape[0] != n+1)) {
        PyErr_SetString(PyExc_ValueError, "incompatible propagation buffer shapes");
        goto done;
    }
    for (int i = 0; i < COUNT; ++i) {
        if ((i != PSI && overlap(&v[i], &v[PSI])) ||
            (i != TRACE && overlap(&v[i], &v[TRACE]))) {
            PyErr_SetString(PyExc_ValueError, "output buffers must not overlap other arguments");
            goto done;
        }
    }
    /* The rotation reuses one phase increment per neighboring charge. */
    const double *q = v[Q].buf;
    for (Py_ssize_t j = 1; j < dim; ++j) {
        if (!(fabs((q[j] - q[0]) - (double)j) <= 1e-12)) {
            PyErr_SetString(PyExc_ValueError, "q must be a unit-spaced charge grid");
            goto done;
        }
    }
    tmp = PyMem_Malloc((size_t)v[PSI].len);
    if (!tmp) { PyErr_NoMemory(); goto done; }
    Py_BEGIN_ALLOW_THREADS
    run(v[PSI].buf, v[U].buf, v[Q].buf, v[TE].buf, v[TM].buf, v[AE].buf,
        v[AM].buf, v[TRACE].len ? v[TRACE].buf : NULL, tmp, dim, n, h, duration,
        gr, gi, g, omega, &b, &peak);
    Py_END_ALLOW_THREADS
    Py_complex ret = {creal(b), cimag(b)};
    result = Py_BuildValue("(Dd)", &ret, peak);
done:
    PyMem_Free(tmp);
    for (int i = 0; i < COUNT; ++i) PyBuffer_Release(&v[i]);
    return result;
}

static PyObject *radius(PyObject *self, PyObject *ignored)
{
    (void)self;
    (void)ignored;
    return PyLong_FromLong(BAND12_RADIUS);
}

static PyMethodDef methods[] = {
    {"propagate", propagate, METH_VARARGS,
     "Advance psi in place with the banded kernel and return\n"
     "(b, peak_photons). q must be a unit-spaced charge grid."},
    {"radius", radius, METH_NOARGS, "Band radius of the native matvec."},
    {NULL, NULL, 0, NULL}
};
static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_native", NULL, -1, methods, NULL, NULL, NULL, NULL
};
PyMODINIT_FUNC PyInit__native(void) { return PyModule_Create(&module); }
