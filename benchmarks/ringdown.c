/* Full fixed-step benchmark. Link with fixed_step.c, -llapack -lblas -lm. */
#include <complex.h>
#include <math.h>
#include <stdlib.h>

typedef double complex Z;
#ifndef RINGDOWN_STEPS
#define RINGDOWN_STEPS 5000
#endif
enum { N = 101, steps = RINGDOWN_STEPS, lwork = 1 + 6*N + 2*N*N, liwork = 3 + 5*N };

extern void dsyevd_(const char *, const char *, const int *, double *, const int *,
                    double *, double *, const int *, int *, const int *, int *);
extern void run(int, int, int, const Z *, const double *, Z *, const double *,
                const double *, const double *, const Z *, const Z *, double,
                double, double, double, Z *, double *);

struct workspace {
    double v[N][N], work[lwork]; /* LAPACK columns: v[level][charge index] */
    Z propagator[N][N], ae[steps+1], am[steps];
    double te[steps+1], tm[steps];
};

/* Resonant cosine pulse: keep both Fourier components. For the resonant
   term, expm1 avoids subtracting two nearly equal rotating amplitudes. */
static Z driven(double t, double w, double gr, double amp) {
    Z carrier = cexp(I*w*t), counter = conj(carrier);
    Z decay = exp(-gr*t)*counter;
    return 0.5*amp*((carrier-decay)/(gr+2*I*w)
                    - counter*expm1(-gr*t)/gr);
}

static void sample(double t, double w, double gr, double amp, Z at_switch,
                   Z *a, double *theta) {
    Z gamma = gr+I*w;
    *a = t < 50 ? driven(t,w,gr,amp) : at_switch*cexp(-gamma*(t-50));
    /* Integrate a' + gamma*a = forcing, with a(0) = 0. */
    double integrated_force = amp*sin(w*fmin(t,50.0))/w;
    *theta = cimag((integrated_force-*a)/gamma);
}

int solve(double complex *final_charge_state, double *populations,
          double complex *final_alpha, double *peak) {
    const int n = N, lw = lwork, liw = liwork;
    const double unit = 2*acos(-1.0)*1e-3, h = 100.0/steps;
    const double w = 7000*unit, gr = 0.5*(0.1*unit), g = 50*unit, amp = 50*unit;
    double charge[N], energy[N];
    int iwork[liwork], info;
    if (!final_charge_state || !populations || !final_alpha || !peak) return -1;
    struct workspace *s = calloc(1,sizeof *s);
    if (!s) return -1;

    for (int j=0; j<N; ++j) {
        charge[j] = j-N/2;
        s->v[j][j] = 4*(200*unit)*(charge[j]*charge[j]);
        if (j+1<N) s->v[j][j+1] = -0.5*(20000*unit); /* lower triangle */
    }
    dsyevd_("V","L",&n,&s->v[0][0],&n,energy,s->work,&lw,iwork,&liw,&info);
    if (info) { free(s); return info; }

    for (int k=0; k<N; ++k) {
        double *v = s->v[k], largest = 0;
        for (int j=0; j<N; ++j) largest = fmax(largest,fabs(v[j]));
        int pivot = 0;
        while (fabs(v[pivot]) < largest*(1-1e-12)) ++pivot;
        if (v[pivot]<0) for (int j=0; j<N; ++j) v[j] = -v[j];

        Z phase = cexp(-I*h*energy[k]);
        for (int i=0; i<N; ++i) {
            Z factor = v[i]*phase;
            for (int j=0; j<N; ++j) s->propagator[i][j] += factor*v[j];
        }
    }
    for (int j=0; j<N; ++j) final_charge_state[j] = s->v[0][j];

    Z at_switch = driven(50,w,gr,amp), b;
    for (int i=0; i<=steps; ++i) {
        sample(i*h,w,gr,amp,at_switch,&s->ae[i],&s->te[i]);
        if (i<steps) sample(0.5*(i*h+(i+1)*h),w,gr,amp,at_switch,&s->am[i],&s->tm[i]);
    }
    run(N,steps,1,&s->propagator[0][0],energy,final_charge_state,charge,
        s->te,s->tm,s->ae,s->am,h,gr,w,g,&b,peak);
    *final_alpha = (s->ae[steps]+b)*cexp(I*w*100.0);
    for (int k=0; k<N; ++k) {
        Z c = 0;
        for (int j=0; j<N; ++j) c += s->v[k][j]*final_charge_state[j];
        populations[k] = creal(c)*creal(c)+cimag(c)*cimag(c);
    }
    free(s);
    return 0;
}
