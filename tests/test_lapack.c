#include "lapack_wrapper.h"
#include "vector.h"
#include "eigenvalues.h"
#include "problems.h"
#include <time.h>

static int compare_real(const void *a, const void *b)
{
    real x=*(const real *)a, y=*(const real *)b;
    return (x>y)-(x<y);
}

static int tridiagonal_test(void)
{
    real alpha[] = {2,2,2}, beta[] = {-1,-1};
    real values[3], V[9];
    int status=lapack_tridiagonal_eigen(3,alpha,beta,values,V);
    real max_error=0, max_residual=0, max_orth=0;
    if (status!=0) return 0;
    for (int j=0;j<3;++j)
    {
        real exact=2-2*cos((j+1)*acos(-1.0)/4);
        max_error=fmax(max_error,fabs(values[j]-exact));
        real *v=V+3*j, r[3];
        for (int i=0;i<3;++i)
            r[i]=(2-values[j])*v[i]-(i>0?v[i-1]:0)-(i<2?v[i+1]:0);
        max_residual=fmax(max_residual,vector_norm2(3,r));
        for (int i=0;i<=j;++i)
            max_orth=fmax(max_orth,fabs(vector_dot(3,v,V+3*i)-(i==j?1.0:0.0)));
    }
    int passed=max_error<1e-12 && max_residual<1e-12 && max_orth<1e-12 &&
               alpha[0]==2 && beta[0]==-1;
    printf("dstev: %s | error=%.12e | residual=%.12e | orthogonality=%.12e\n",
           passed?"OK":"FAIL",max_error,max_residual,max_orth);
    return passed;
}

static int dense_test(int N)
{
    CSR *A=poisson2D(N);
    if (A==NULL) return 0;
    size_t n=(size_t)A->n;
    real *V=calloc(n*n,sizeof(real)), *values=calloc(n,sizeof(real));
    real *exact=calloc(n,sizeof(real)), *r=calloc(n,sizeof(real));
    int passed=0;
    if (V==NULL || values==NULL || exact==NULL || r==NULL) goto cleanup;
    real h=1.0/(N+1), pi=acos(-1.0);
    for (int j=1;j<=N;++j)
        for (int k=1;k<=N;++k)
        {
            real a=sin(j*pi*h/2), b=sin(k*pi*h/2);
            exact[(j-1)*N+k-1]=4*(a*a+b*b)/(h*h);
        }
    qsort(exact,n,sizeof(real),compare_real);
    struct timespec start,end;
    if (clock_gettime(CLOCK_MONOTONIC,&start)!=0) goto cleanup;
    int status=lapack_symmetric_eigen(A,values,V);
    if (clock_gettime(CLOCK_MONOTONIC,&end)!=0 || status!=0) goto cleanup;
    real seconds=(real)(end.tv_sec-start.tv_sec)+1e-9*(end.tv_nsec-start.tv_nsec);
    real max_error=0,max_residual=0,max_norm=0,max_orth=0;
    for (size_t j=0;j<n;++j)
    {
        const real *v=V+j*n;
        csr_matvec(A,v,r);
        vector_axpy(n,v,r,-values[j]);
        real error=fabs(values[j]-exact[j])/exact[j];
        real res=vector_norm2(n,r)/fabs(values[j]);
        real norm_error=fabs(vector_norm2(n,v)-1.0);
        if (!isfinite(error)||!isfinite(res)||!isfinite(norm_error)) goto cleanup;
        max_error=fmax(max_error,error);
        max_residual=fmax(max_residual,res);
        max_norm=fmax(max_norm,norm_error);
        // Conferindo a ortogonalidade de todos os vetores em relacao a amostras.
        for (size_t i=0;i<n;i+=n>32?n/32:1)
            max_orth=fmax(max_orth,fabs(vector_dot(n,v,V+i*n)-(i==j?1.0:0.0)));
    }
    passed=max_error<1e-8 && max_residual<1e-8 && max_norm<1e-10 && max_orth<1e-10;
    printf("dsyevd N=%d: %s | lambda_min=%.12e | lambda_max=%.12e | max_error=%.12e | max_residual=%.12e | orthogonality=%.12e | seconds=%.9f\n",
           N,passed?"OK":"FAIL",values[0],values[n-1],max_error,max_residual,max_orth,seconds);
cleanup:
    free(V); free(values); free(exact); free(r); csr_free(A);
    return passed;
}

static int compare_lanczos(void)
{
    // Tridiagonal simetrica, com autovalores simples, para comparar extremos.
    const int n=8, nev=3;
    CSR *A=csr_alloc(n,n,3*n-2);
    if (A==NULL) return 0;
    int k=0;
    for (int i=0;i<n;++i)
    {
        A->rowptr[i]=k;
        if (i>0) {A->colind[k]=i-1; A->val[k++]=-1;}
        A->colind[k]=i; A->val[k++]=3;
        if (i+1<n) {A->colind[k]=i+1; A->val[k++]=-1;}
    }
    A->rowptr[n]=k;
    real values[8], V[64], x[8], R[24];
    EigenPair pairs[3]; EigenInfo info;
    for (int i=0;i<n;++i) x[i]=(real)(i+1);
    int passed=lapack_symmetric_eigen(A,values,V)==0;
    real max_error=0;
    for (int side=0;side<2 && passed;++side)
    {
        EigenTarget target=side==0?EIGEN_SMALLEST:EIGEN_LARGEST;
        EigenStatus s=lanczos(A,x,nev,target,1e-8,n,1,pairs,R,NULL,&info);
        passed=s==EIGEN_CONVERGED && info.returned_pairs==nev;
        for (int i=0;i<info.returned_pairs;++i)
        {
            real expected=values[side==0?i:n-1-i];
            real error=fabs(pairs[i].theta-expected)/fabs(expected);
            max_error=fmax(max_error,error);
            passed=passed && isfinite(error) && error<1e-8 && pairs[i].true_residual<1e-8;
        }
    }
    printf("Lanczos vs dsyevd: %s | max_error=%.12e\n",passed?"OK":"FAIL",max_error);
    csr_free(A);
    return passed;
}

int main(void)
{
    int passed=tridiagonal_test()+dense_test(4)+dense_test(32)+compare_lanczos();
    printf("\nLAPACK: %d/4 passed\n",passed);
    return passed==4?EXIT_SUCCESS:EXIT_FAILURE;
}
