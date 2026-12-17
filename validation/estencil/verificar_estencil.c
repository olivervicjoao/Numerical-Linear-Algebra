/* Verificação independente dos 256 coeficientes de cada matriz N=4. */
#include "problems.h"
#include <stdio.h>
#include <math.h>
int main(void) {
    const int N=4,m=16; const double h=0.2;
    for(int mode=0; mode<2; ++mode) {
        double gamma=mode?20:0, maxerr=0;
        CSR *A=mode?convectionDiffusion2D(N,gamma):poisson2D(N);
        if(!A || csr_check(A) || A->nnz!=64) return 1;
        for(int i=0;i<m;++i) for(int j=0;j<m;++j) {
            int dx=j%N-i%N, dy=j/N-i/N;
            double ref=0, actual=0;
            if(dx==0&&dy==0)ref=4/(h*h);
            else if(abs(dx)+abs(dy)==1)ref=-1/(h*h)+gamma*(dx+dy)/(2*h);
            for(int k=A->rowptr[i];k<A->rowptr[i+1];++k)if(A->colind[k]==j)actual=A->val[k];
            maxerr=fmax(maxerr,fabs(ref-actual));
        }
        printf("N=4 gamma=%.0f nnz=%d max_abs_error=%.17g %s\n",gamma,A->nnz,maxerr,maxerr<1e-12?"PASS":"FAIL");
        csr_free(A); if(maxerr>=1e-12)return 2;
    }
    return 0;
}
