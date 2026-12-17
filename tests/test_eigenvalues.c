#include "eigenvalues.h"
#include "problems.h"
#include <limits.h>

static int total = 0, failures = 0;

static void check(const char *name, int passed)
{
    total += 1;
    failures += !passed;
    printf("%s: %s\n", name, passed ? "OK" : "FAIL");
}

static CSR *diagonal(int n, const real *d)
{
    CSR *A = csr_alloc(n, n, n);
    if (A == NULL)
    {
        return NULL;
    }
    for (int i = 0; i < n; ++i)
    {
        A->rowptr[i] = i;
        A->colind[i] = i;
        A->val[i] = d[i];
    }
    A->rowptr[n] = n;
    return A;
}

static real residual(const CSR *A, const real *x, real theta)
{
    size_t n = (size_t)A->n;
    real *r = calloc(n, sizeof(real));
    if (r == NULL)
    {
        return NAN;
    }
    csr_matvec(A, x, r);
    vector_axpy(n, x, r, -theta);
    real norm = vector_norm2(n, r);
    free(r);
    return theta == 0.0 ? (norm == 0.0 ? 0.0 : INFINITY) : norm / fabs(theta);
}

static int good_pair(const CSR *A, const real *x, real theta, real expected, real tol, real reported)
{
    real res = residual(A, x, theta);
    return isfinite(theta) && isfinite(res) && res < tol && fabs(res - reported) < 1e-12 &&
           fabs(vector_norm2((size_t)A->n, x) - 1.0) < 1e-12 &&
           fabs(theta - expected) < 1e-8 * fmax(1.0, fabs(expected));
}

static void test_power_cases(void)
{
    const real tol = 1e-8;
    real d[] = {1.0, 3.0, 5.0};
    CSR *A = diagonal(3, d);
    if (A == NULL)
    {
        check("power allocation", 0);
        return;
    }
    real x[] = {1.0, 1.0, 1.0};
    real theta, history[1000];
    EigenInfo info;
    EigenStatus s = power(A, x, &theta, tol, 1000, history, &info);
    check("power positive", s == EIGEN_CONVERGED && good_pair(A,x,theta,5,tol,info.true_residual) &&
          info.matvecs == info.iterations && history[info.iterations-1] == info.true_residual);
    A->val[2] = -5.0;
    vector_fill(3, x, 1.0);
    s = power(A, x, &theta, tol, 1000, NULL, &info);
    check("power negative", s == EIGEN_CONVERGED && good_pair(A,x,theta,-5,tol,info.true_residual));
    x[0] = x[1] = 0.0; x[2] = 2.0;
    s = power(A, x, &theta, tol, 1, history, &info);
    check("power exact initial", s == EIGEN_CONVERGED && info.matvecs == 1 && theta == -5.0);
    vector_fill(3, x, 1.0);
    s = power(A, x, &theta, tol, 1, history, &info);
    check("power limit", s == EIGEN_MAX_ITER && info.iterations == 1 && info.true_residual >= tol &&
          fabs(residual(A,x,theta) - info.true_residual) < 1e-12);
    vector_fill(3, x, 0.0);
    check("power zero vector", power(A,x,&theta,tol,10,NULL,&info) == EIGEN_ERROR);
    vector_fill(3, x, 1.0);
    check("power invalid tolerance", power(A,x,&theta,NAN,10,NULL,&info) == EIGEN_ERROR);
    vector_fill(3, A->val, 0.0);
    s = power(A, x, &theta, tol, 10, history, &info);
    check("power zero matrix", s == EIGEN_CONVERGED && theta == 0.0 && info.true_residual == 0.0);
    A->val[0] = 2.0; A->val[1] = -2.0; A->val[2] = 0.0;
    x[0] = x[1] = 1.0; x[2] = 0.0;
    s = power(A, x, &theta, tol, 3, history, &info);
    check("power zero Rayleigh without convergence", s == EIGEN_MAX_ITER && info.true_residual >= tol);
    csr_free(A);
}

static void test_inverse_cases(void)
{
    const real tol = 1e-8, tau = 1e-12;
    real d[] = {1.0, 3.0, 5.0};
    CSR *A = diagonal(3, d);
    if (A == NULL)
    {
        check("inverse allocation", 0);
        return;
    }
    real x[] = {1.0, 1.0, 1.0};
    real theta, history[200];
    EigenInfo info;
    EigenStatus s = inverse_power(A,x,&theta,0,tol,200,tau,100,3,EIGEN_INNER_CG,history,&info);
    check("inverse CG sigma zero", s == EIGEN_CONVERGED && good_pair(A,x,theta,1,tol,info.true_residual) &&
          info.inner_solves == info.iterations-1 && info.matvecs == info.iterations + info.inner_matvecs &&
          info.inner_iterations > 0 && info.inner_residual < tau);
    vector_fill(3, x, 1.0);
    s = inverse_power(A,x,&theta,2.8,tol,200,tau,100,3,EIGEN_INNER_GMRES,history,&info);
    check("inverse GMRES indefinite shift", s == EIGEN_CONVERGED && good_pair(A,x,theta,3,tol,info.true_residual) &&
          A->val[0] == 1.0 && A->val[1] == 3.0 && A->val[2] == 5.0);
    vector_fill(3, x, 1.0);
    s = inverse_power(A,x,&theta,0,tol,200,tau,1,3,EIGEN_INNER_CG,NULL,&info);
    check("inverse inner failure", s == EIGEN_INNER_FAILED && info.inner_solves == 1 &&
          info.matvecs == 1 + info.inner_matvecs && fabs(residual(A,x,theta)-info.true_residual) < 1e-12);
    vector_fill(3, x, 1.0);
    s = inverse_power(A,x,&theta,0,tol,1,tau,100,3,EIGEN_INNER_CG,NULL,&info);
    check("inverse outer limit", s == EIGEN_MAX_ITER && info.inner_solves == 0 && info.iterations == 1);
    check("inverse invalid tau", inverse_power(A,x,&theta,0,tol,10,0,100,3,EIGEN_INNER_CG,NULL,&info) == EIGEN_ERROR);
    csr_free(A);

    // Matriz [0 1; 1 0], sem diagonal armazenada. Shift 1.1 gera B negativa definida.
    A = csr_alloc(2, 2, 2);
    if (A == NULL)
    {
        check("inverse missing diagonal allocation", 0);
        return;
    }
    A->rowptr[0]=0; A->rowptr[1]=1; A->rowptr[2]=2;
    A->colind[0]=1; A->colind[1]=0; A->val[0]=A->val[1]=1;
    x[0]=2; x[1]=1;
    s = inverse_power(A,x,&theta,1.1,tol,200,tau,100,2,EIGEN_INNER_GMRES,NULL,&info);
    check("inverse missing diagonal", s == EIGEN_CONVERGED && good_pair(A,x,theta,1,tol,info.true_residual));
    csr_free(A);
}

static int good_ritz(const CSR *A, EigenPair *p, real *V, int count, const real *expected)
{
    size_t n = (size_t)A->n;
    for (int i=0; i<count; ++i)
    {
        if (!good_pair(A,V+(size_t)i*n,p[i].theta,expected[i],1e-8,p[i].true_residual))
        {
            return 0;
        }
        for (int j=0; j<i; ++j)
        {
            if (fabs(vector_dot(n,V+(size_t)i*n,V+(size_t)j*n)) > 1e-10)
            {
                return 0;
            }
        }
    }
    return 1;
}

static void test_lanczos_cases(void)
{
    real d[] = {1,2,3,5,8,13};
    CSR *A = diagonal(6,d);
    if (A == NULL)
    {
        check("Lanczos allocation", 0);
        return;
    }
    real x[] = {1,1,1,1,1,1}, V[12], history[6];
    real largest[] = {13,8}, smallest[] = {1,2};
    EigenPair p[2]; EigenInfo info;
    EigenStatus s = lanczos(A,x,2,EIGEN_LARGEST,1e-8,6,1,p,V,history,&info);
    check("Lanczos largest", s == EIGEN_CONVERGED && info.returned_pairs==2 && good_ritz(A,p,V,2,largest) &&
          info.matvecs >= info.iterations+2 && x[0]==1);
    s = lanczos(A,x,2,EIGEN_SMALLEST,1e-8,6,2,p,V,NULL,&info);
    check("Lanczos smallest", s == EIGEN_CONVERGED && good_ritz(A,p,V,2,smallest));
    s = lanczos(A,x,2,EIGEN_SMALLEST,1e-8,2,1,p,V,history,&info);
    check("Lanczos limit", s == EIGEN_MAX_ITER && info.returned_pairs==2 && info.converged_pairs<2 &&
          info.matvecs == 4 && fabs(residual(A,V,p[0].theta)-p[0].true_residual)<1e-12);
    vector_fill(6,A->val,2);
    s = lanczos(A,x,2,EIGEN_LARGEST,1e-8,6,1,p,V,NULL,&info);
    check("Lanczos invariant subspace", s == EIGEN_BREAKDOWN && info.returned_pairs==1 && info.converged_pairs==1);
    s = lanczos(A,x,1,EIGEN_LARGEST,1e-8,6,1,p,V,NULL,&info);
    check("Lanczos exact eigenvector", s == EIGEN_CONVERGED && info.returned_pairs==1 && fabs(p[0].theta-2)<1e-12);
    vector_fill(6,x,0);
    check("Lanczos zero vector", lanczos(A,x,1,EIGEN_LARGEST,1e-8,6,1,p,V,NULL,&info)==EIGEN_ERROR);
    check("Lanczos invalid nev", lanczos(A,x,7,EIGEN_LARGEST,1e-8,6,1,p,V,NULL,&info)==EIGEN_ERROR);
    csr_free(A);
}

static real poisson_value(int N, int j, int k)
{
    real h=1.0/(N+1), pi=acos(-1.0);
    real a=sin(j*pi*h/2), b=sin(k*pi*h/2);
    return 4*(a*a+b*b)/(h*h);
}

static void test_poisson(void)
{
    const int N=8;
    CSR *A=poisson2D(N);
    if (A==NULL)
    {
        check("Poisson allocation",0);
        return;
    }
    size_t n=(size_t)A->n;
    real *x=calloc(n,sizeof(real)), *V=calloc(2*n,sizeof(real));
    if (x==NULL || V==NULL)
    {
        check("Poisson vectors",0);
        free(x); free(V); csr_free(A); return;
    }
    real theta; EigenInfo info; EigenPair p[2];
    for (size_t i=0;i<n;++i) x[i]=1.0+(real)(i%7)/7.0;
    EigenStatus s=power(A,x,&theta,1e-8,10000,NULL,&info);
    check("Poisson power",s==EIGEN_CONVERGED && good_pair(A,x,theta,poisson_value(N,N,N),1e-8,info.true_residual));
    for (size_t i=0;i<n;++i) x[i]=1.0+(real)(i%7)/7.0;
    s=inverse_power(A,x,&theta,0,1e-8,100,1e-10,2000,30,EIGEN_INNER_CG,NULL,&info);
    check("Poisson inverse",s==EIGEN_CONVERGED && good_pair(A,x,theta,poisson_value(N,1,1),1e-8,info.true_residual));
    for (size_t i=0;i<n;++i) x[i]=1.0+(real)(i%7)/7.0;
    s=lanczos(A,x,1,EIGEN_SMALLEST,1e-8,64,4,p,V,NULL,&info);
    check("Poisson Lanczos min",s==EIGEN_CONVERGED && good_pair(A,V,p[0].theta,poisson_value(N,1,1),1e-8,p[0].true_residual));
    s=lanczos(A,x,1,EIGEN_LARGEST,1e-8,64,4,p,V,NULL,&info);
    check("Poisson Lanczos max",s==EIGEN_CONVERGED && good_pair(A,V,p[0].theta,poisson_value(N,N,N),1e-8,p[0].true_residual));
    CSR *B=eigen_jacobi_scale(A);
    int passed=B!=NULL;
    if (B!=NULL)
    {
        passed=csr_check(B)==0 && B->nnz==A->nnz;
        for (int k=0;k<A->nnz;++k)
            passed=passed && fabs(B->val[k]-A->val[k]/(4.0*(N+1)*(N+1)))<1e-14;
        csr_free(B);
    }
    check("Poisson symmetric Jacobi scaling",passed);
    free(x); free(V); csr_free(A);
}

int main(void)
{
    test_power_cases();
    test_inverse_cases();
    test_lanczos_cases();
    test_poisson();
    printf("\nEigenvalues: %d/%d passed\n",total-failures,total);
    return failures==0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
