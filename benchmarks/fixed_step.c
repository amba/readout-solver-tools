/* Fixed uniform step, no trace, non-small gamma*h: benchmark only. */
#include <complex.h>
#include <math.h>
#include <cblas.h>

typedef double complex Z;
static double norm2(Z x) { return creal(x)*creal(x) + cimag(x)*cimag(x); }

void run(int n, int steps, int cached, const Z *matrix, const double *energy,
         Z *psi, const double *charge, const double *end, const double *mid,
         const Z *ae, const Z *am, double h, double gr, double gi, double g,
         Z *last_b, double *peak) {
    Z gamma = gr + I*gi, decay = cexp(-gamma*h/2), k = (1-decay)/gamma;
    Z tmp[n], one = 1, zero = 0, b = 0;
    double q = 0;
    for (int j=0; j<n; ++j) q += norm2(psi[j])*charge[j];
    *peak = 0;
    for (int i=0; i<steps; ++i) {
        for (int half=0; half<2; ++half) {
            double theta = half ? end[i+1]-mid[i] : mid[i]-end[i];
            theta += cimag(b*k + (g*q/gamma)*(h/2-k));
            for (int j=0; j<n; ++j) psi[j] *= cexp(-I*2*g*theta*charge[j]);
            b = decay*b + g*q*k;
            *peak = fmax(*peak, norm2(b + (half ? ae[i+1] : am[i])));
            if (half) break;
            cblas_zgemv(CblasRowMajor, cached ? CblasNoTrans : CblasTrans,
                        n,n,&one,matrix,n,psi,1,&zero,tmp,1);
            if (cached) {
                for (int j=0; j<n; ++j) psi[j] = tmp[j];
            } else {
                for (int j=0; j<n; ++j) tmp[j] *= cexp(-I*h*energy[j]);
                cblas_zgemv(CblasRowMajor,CblasNoTrans,n,n,&one,matrix,n,tmp,1,&zero,psi,1);
            }
            q = 0;
            for (int j=0; j<n; ++j) q += norm2(psi[j])*charge[j];
        }
    }
    *last_b = b;
}
