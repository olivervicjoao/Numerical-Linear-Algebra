#include "eigenvalues.h"
#include "lapack_wrapper.h"
#include "problems.h"
#include <time.h>
#include <errno.h>
#include <limits.h>

// Campanha independente das Partes 6 a 8. Nao altera a main de Krylov.
// Uso: experiment_eigenvalues <output_dir> <smoke|full|probe> [matriz_SPD.mtx] [max_basis] [repetitions] [external_min_basis]

static const real tol = 1e-8;
static const int power_limit = 100000;
static const int inner_limit = 20000;
static FILE *runs, *pairs_file, *history_file;
static int run_id;
static int max_basis, repetitions, external_min_basis;

static const char *status_name(EigenStatus status)
{
    switch (status)
    {
        case EIGEN_CONVERGED: return "CONVERGED";
        case EIGEN_MAX_ITER: return "MAX_ITER";
        case EIGEN_BREAKDOWN: return "BREAKDOWN";
        case EIGEN_INNER_FAILED: return "INNER_FAILED";
        default: return "ERROR";
    }
}

static real now(void)
{
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t) != 0) return NAN;
    return (real)t.tv_sec + 1e-9 * t.tv_nsec;
}

static int compare_real(const void *a, const void *b)
{
    real x = *(const real *)a, y = *(const real *)b;
    return (x > y) - (x < y);
}

static real *poisson_spectrum(int N, real factor)
{
    size_t n = (size_t)N * N;
    real *values = calloc(n, sizeof(real));
    if (values == NULL) return NULL;
    real h = 1.0 / (N + 1), pi = acos(-1.0);
    for (int j = 1; j <= N; ++j)
    {
        for (int k = 1; k <= N; ++k)
        {
            real a = sin(j*pi*h/2), b = sin(k*pi*h/2);
            values[(j-1)*N+k-1] = factor*4*(a*a+b*b)/(h*h);
        }
    }
    qsort(values, n, sizeof(real), compare_real);
    return values;
}

// Semente fixa e gerador explicito, para reproduzir x0 em todos os metodos.
static void initial_vector(size_t n, real *x)
{
    uint32_t state = UINT32_C(123456789);
    for (size_t i = 0; i < n; ++i)
    {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        x[i] = 2.0 * ((real)state / UINT32_MAX) - 1.0;
    }
}

static real nearest_value(const real *exact, int n, real theta)
{
    if (exact == NULL || !isfinite(theta)) return NAN;
    int low = 0, high = n-1;
    while (low < high)
    {
        int mid = low + (high-low)/2;
        if (exact[mid] < theta) low = mid+1;
        else high = mid;
    }
    if (low > 0 && fabs(exact[low-1]-theta) < fabs(exact[low]-theta)) --low;
    return exact[low];
}

static void write_pair(int id, int rank, real theta, real estimated, real residual,
                       real expected, real nearest, int n, const real *exact)
{
    real error = isfinite(expected) && expected != 0.0 ? fabs(theta-expected)/fabs(expected) : NAN;
    real nearest_error = isfinite(nearest) && nearest != 0.0 ? fabs(theta-nearest)/fabs(nearest) : NAN;
    int multiplicity = -1;
    if (exact != NULL && isfinite(nearest))
    {
        multiplicity = 0;
        // Multiplicidade numerica do valor analitico, nao do valor de Ritz.
        for (int i=0; i<n; ++i)
            if (fabs(exact[i]-nearest) <= 1e-12*fmax(1.0,fabs(nearest))) ++multiplicity;
    }
    fprintf(pairs_file,"%d,%d,%.17g,%.17g,%.17g,%d,%.17g,%.17g,%.17g,%.17g,%d\n",
            id,rank,theta,estimated,residual,isfinite(residual)&&residual<tol,
            expected,error,nearest,nearest_error,multiplicity);
}

static int write_run(const char *experiment, const char *matrix, int N, const CSR *A,
                     int scaled, const char *method, const char *target, real tau, int nev,
                     int limit, int rep, real seconds, EigenStatus status, const EigenInfo *info,
                     real predicted)
{
    ++run_id;
    fprintf(runs,"%d,%s,%s,%d,%d,%d,%d,%s,%s,%.17g,%d,%d,%d,%.17g,%s,%d,%lld,%d,%lld,%lld,%.17g,%d,%d,%.17g,%d,%.17g\n",
            run_id,experiment,matrix,N,A->n,A->nnz,scaled,method,target,tau,nev,limit,rep,seconds,
            status_name(status),info->iterations,info->matvecs,info->inner_solves,info->inner_iterations,
            info->inner_matvecs,info->inner_residual,info->returned_pairs,info->converged_pairs,
            info->true_residual,info->lapack_info,predicted);
    printf("%s %s scaled=%d %s %s rep=%d: %s | it=%d | matvecs=%lld | residual=%.4e | time=%.3fs\n",
           experiment,matrix,scaled,method,target,rep,status_name(status),info->iterations,
           info->matvecs,info->true_residual,seconds);
    fflush(stdout); fflush(runs);
    return run_id;
}

static int single_method(const char *experiment, const char *matrix, int N, const CSR *A,
                         int scaled, const real *exact, int inverse, real tau, int limit)
{
    size_t n = (size_t)A->n;
    real *x = calloc(n,sizeof(real)), *history = calloc((size_t)limit,sizeof(real));
    if (x == NULL || history == NULL)
    {
        free(x); free(history); return 1;
    }
    real predicted = NAN;
    if (exact != NULL && n > 1)
    {
        real ratio = inverse ? exact[0]/exact[1] : exact[n-2]/exact[n-1];
        if (ratio > 0 && ratio < 1) predicted = log(tol)/log(ratio);
    }
    int error = 0;
    for (int rep=repetitions>1?0:1; rep<=repetitions; ++rep)
    {
        initial_vector(n,x);
        EigenInfo info; real theta=NAN;
        real start=now();
        EigenStatus status = inverse ? inverse_power(A,x,&theta,0,tol,limit,tau,inner_limit,30,EIGEN_INNER_CG,history,&info)
                                      : power(A,x,&theta,tol,limit,history,&info);
        real seconds=now()-start;
        // Aquecimento (rep=0) excluido das medicoes registradas.
        if (rep==0)
        {
            if (status==EIGEN_ERROR) error=1;
            continue;
        }
        int id=write_run(experiment,matrix,N,A,scaled,inverse?"inverse_power_CG":"power",
                         inverse?"smallest":"largest",inverse?tau:NAN,1,limit,rep,seconds,status,&info,predicted);
        if (info.returned_pairs)
        {
            real expected=exact!=NULL?exact[inverse?0:n-1]:NAN;
            write_pair(id,1,theta,NAN,info.true_residual,expected,nearest_value(exact,A->n,theta),A->n,exact);
        }
        for (int k=0;k<info.iterations;++k)
            fprintf(history_file,"%d,%d,%.17g\n",id,k+1,history[k]);
        if (status==EIGEN_ERROR || !isfinite(seconds) || seconds<0) error=1;
        fflush(pairs_file); fflush(history_file);
    }
    free(x); free(history);
    return error;
}

static int lanczos_method(const char *experiment, const char *matrix, int N, const CSR *A,
                          int scaled, const real *exact, int nev, EigenTarget target)
{
    size_t n=(size_t)A->n;
    // Limite separado apenas para os menores autovalores externos sem Jacobi.
    int basis=(N==0 && !scaled && target==EIGEN_SMALLEST)?external_min_basis:max_basis;
    int limit=basis<A->n?basis:A->n;
    real *x=calloc(n,sizeof(real)), *V=calloc(n*(size_t)nev,sizeof(real));
    real *history=calloc((size_t)limit,sizeof(real));
    EigenPair *p=calloc((size_t)nev,sizeof(EigenPair));
    if (x==NULL || V==NULL || history==NULL || p==NULL)
    {
        free(x); free(V); free(history); free(p); return 1;
    }
    int error=0;
    for (int rep=repetitions>1?0:1;rep<=repetitions;++rep)
    {
        initial_vector(n,x);
        EigenInfo info;
        real start=now();
        EigenStatus status=lanczos(A,x,nev,target,tol,limit,20,p,V,history,&info);
        real seconds=now()-start;
        // Aquecimento (rep=0) excluido das medicoes registradas.
        if (rep==0)
        {
            if (status==EIGEN_ERROR) error=1;
            continue;
        }
        int id=write_run(experiment,matrix,N,A,scaled,"lanczos",target==EIGEN_SMALLEST?"smallest":"largest",
                         NAN,nev,limit,rep,seconds,status,&info,NAN);
        for (int i=0;i<info.returned_pairs;++i)
        {
            real expected=exact!=NULL?exact[target==EIGEN_SMALLEST?(size_t)i:n-1-(size_t)i]:NAN;
            write_pair(id,i+1,p[i].theta,p[i].estimated_residual,p[i].true_residual,expected,
                       nearest_value(exact,A->n,p[i].theta),A->n,exact);
        }
        for (int k=0;k<info.iterations;++k)
            if (!isnan(history[k])) fprintf(history_file,"%d,%d,%.17g\n",id,k+1,history[k]);
        if (status==EIGEN_ERROR || !isfinite(seconds) || seconds<0) error=1;
        fflush(pairs_file); fflush(history_file);
    }
    free(x); free(V); free(history); free(p);
    return error;
}

static int dense_method(const char *matrix, int N, const CSR *A, const real *exact)
{
    size_t n=(size_t)A->n;
    real *V=calloc(n*n,sizeof(real)), *values=calloc(n,sizeof(real)), *r=calloc(n,sizeof(real));
    if (V==NULL || values==NULL || r==NULL)
    {
        free(V); free(values); free(r); return 1;
    }
    int error=0;
    for (int rep=repetitions>1?0:1;rep<=repetitions;++rep)
    {
        real start=now();
        int lapack_status=lapack_symmetric_eigen(A,values,V);
        real seconds=now()-start;
        if (rep==0)
        {
            if (lapack_status!=0) error=1;
            continue;
        }
        EigenInfo info={.inner_residual=NAN,.true_residual=NAN,.lapack_info=lapack_status};
        // A validacao dos autopares fica fora do tempo do metodo denso.
        if (lapack_status==0)
        {
            info.true_residual=0;
            info.returned_pairs=(int)n;
            for (size_t i=0;i<n;++i)
            {
                csr_matvec(A,V+i*n,r);
                vector_axpy(n,V+i*n,r,-values[i]);
                real res=vector_norm2(n,r)/fabs(values[i]);
                info.true_residual=isfinite(res)?fmax(info.true_residual,res):INFINITY;
                info.converged_pairs+=res<tol;
                write_pair(run_id+1,(int)i+1,values[i],NAN,res,exact[i],nearest_value(exact,A->n,values[i]),A->n,exact);
            }
        }
        EigenStatus status=lapack_status!=0?EIGEN_ERROR:(info.converged_pairs==(int)n?EIGEN_CONVERGED:EIGEN_MAX_ITER);
        write_run("P8_dense",matrix,N,A,0,"dsyevd","all",NAN,A->n,0,rep,seconds,status,&info,NAN);
        if (lapack_status!=0 || !isfinite(seconds) || seconds<0) error=1;
        fflush(pairs_file);
    }
    free(V); free(values); free(r);
    return error;
}

static int run_e1(int N)
{
    CSR *A=poisson2D(N);
    real *exact=poisson_spectrum(N,1.0);
    if (A==NULL || exact==NULL)
    {
        csr_free(A); free(exact); return 1;
    }
    int error=single_method("E1","poisson",N,A,0,exact,0,NAN,power_limit);
    error |= single_method("E1","poisson",N,A,0,exact,1,1e-10,100);
    error |= lanczos_method("E1","poisson",N,A,0,exact,5,EIGEN_SMALLEST);
    error |= lanczos_method("E1","poisson",N,A,0,exact,5,EIGEN_LARGEST);
    csr_free(A); free(exact);
    return error;
}

static int run_e2(int N)
{
    CSR *A=poisson2D(N);
    real *exact=poisson_spectrum(N,1.0);
    if (A==NULL || exact==NULL)
    {
        csr_free(A); free(exact); return 1;
    }
    real taus[]={1e-1,1e-2,1e-4,1e-6,1e-8,1e-10};
    int error=0;
    for (size_t i=0;i<sizeof(taus)/sizeof(taus[0]);++i)
        error |= single_method("E2","poisson",N,A,0,exact,1,taus[i],100);
    csr_free(A); free(exact);
    return error;
}

static int run_e3(const char *matrix, int N, const CSR *A, const real *exact)
{
    int error=single_method("E3",matrix,N,A,0,exact,0,NAN,power_limit);
    error |= lanczos_method("E3",matrix,N,A,0,exact,5,EIGEN_SMALLEST);
    CSR *B=eigen_jacobi_scale(A);
    if (B==NULL) return 1;
    real *scaled_exact=N>0?poisson_spectrum(N,1.0/(4.0*(N+1)*(N+1))):NULL;
    if (N>0 && scaled_exact==NULL)
    {
        csr_free(B); return 1;
    }
    error |= single_method("E3",matrix,N,B,1,scaled_exact,0,NAN,power_limit);
    error |= lanczos_method("E3",matrix,N,B,1,scaled_exact,5,EIGEN_SMALLEST);
    csr_free(B); free(scaled_exact);
    return error;
}

static int run_e3_model(int N)
{
    CSR *A=poisson2D(N);
    real *exact=poisson_spectrum(N,1.0);
    int error=(A==NULL || exact==NULL)?1:run_e3("poisson",N,A,exact);
    csr_free(A); free(exact);
    return error;
}

static int run_p8(int N, int dense)
{
    CSR *A=poisson2D(N);
    real *exact=poisson_spectrum(N,1.0);
    if (A==NULL || exact==NULL)
    {
        csr_free(A); free(exact); return 1;
    }
    int error=0;
    if (dense) error |= dense_method("poisson",N,A,exact);
    error |= lanczos_method(dense?"P8_dense_comparison":"P8_large","poisson",N,A,0,exact,5,EIGEN_SMALLEST);
    error |= lanczos_method(dense?"P8_dense_comparison":"P8_large","poisson",N,A,0,exact,5,EIGEN_LARGEST);
    csr_free(A); free(exact);
    return error;
}

static FILE *open_output(const char *dir, const char *name)
{
    size_t n=strlen(dir)+strlen(name)+2;
    char *path=malloc(n);
    if (path==NULL) return NULL;
    snprintf(path,n,"%s/%s",dir,name);
    FILE *f=fopen(path,"w");
    if (f==NULL) perror(path);
    free(path);
    return f;
}

static int parse_positive(const char *s)
{
    char *end; errno=0;
    long n=strtol(s,&end,10);
    return errno==0 && end!=s && *end=='\0' && n>0 && n<=INT_MAX?(int)n:0;
}

int main(int argc, char **argv)
{
    if (argc<3 || argc>7 || (strcmp(argv[2],"smoke")!=0 && strcmp(argv[2],"full")!=0 && strcmp(argv[2],"probe")!=0))
    {
        fprintf(stderr,"Usage: %s <output_dir> <smoke|full|probe> [SPD.mtx] [max_basis] [repetitions] [external_min_basis]\n",argv[0]);
        return EXIT_FAILURE;
    }
    int smoke=strcmp(argv[2],"smoke")==0;
    int probe=strcmp(argv[2],"probe")==0;
    const char *external=argc>3?argv[3]:"resources/matrix/SPD/Pres_Poisson.mtx";
    max_basis=argc>4?parse_positive(argv[4]):(smoke?64:probe?4096:1024);
    repetitions=argc>5?parse_positive(argv[5]):((smoke || probe)?1:5);
    external_min_basis=argc>6?parse_positive(argv[6]):max_basis;
    if (max_basis<5 || external_min_basis<5 || repetitions<=0) return EXIT_FAILURE;
    runs=open_output(argv[1],"spectral_runs.csv");
    pairs_file=open_output(argv[1],"spectral_pairs.csv");
    history_file=open_output(argv[1],"spectral_history.csv");
    int error=0;
    if (runs==NULL || pairs_file==NULL || history_file==NULL)
    {
        error=1; goto cleanup;
    }
    fputs("run_id,experiment,matrix,N,n,nnz,scaled,method,target,tau,nev,limit,repetition,seconds,status,iterations,matvecs,inner_solves,inner_iterations,inner_matvecs,inner_residual,returned_pairs,converged_pairs,max_residual,lapack_info,predicted_updates\n",runs);
    fputs("run_id,rank,theta,estimated_residual,true_residual,converged,expected_theta,relative_error,nearest_theta,nearest_relative_error,analytic_multiplicity\n",pairs_file);
    fputs("run_id,iteration,residual\n",history_file);
    if (!probe)
    {
        error |= run_e1(smoke?8:32);
        if (!smoke) error |= run_e1(64);
        error |= run_e2(smoke?8:64);
        error |= run_e3_model(smoke?8:32);
        if (!smoke) error |= run_e3_model(64);
        error |= run_p8(smoke?8:32,1);
        if (!smoke) error |= run_p8(128,0);
    }
    if (!smoke)
    {
        printf("External matrix: %s | basis=%d | external minimum basis=%d | repetitions=%d\n",
               external,max_basis,external_min_basis,repetitions);
        fflush(stdout);
        CSR *A=csr_read_mtx(external);
        if (A==NULL || A->m!=A->n || A->n<5 || csr_check(A)!=0)
        {
            error=1;
        }
        else
        {
            // O arquivo externo deve ser SPD; nao fazemos fatoracao para provar isso.
            const char *name=strrchr(external,'/');
            name=name==NULL?external:name+1;
            if (strpbrk(name,",\n\r")!=NULL) error=1;
            else
            {
                if (probe)
                {
                    error |= lanczos_method("Probe",name,0,A,0,NULL,5,EIGEN_SMALLEST);
                }
                else
                {
                    error |= run_e3(name,0,A,NULL);
                    error |= lanczos_method("P8_large",name,0,A,0,NULL,5,EIGEN_SMALLEST);
                    error |= lanczos_method("P8_large",name,0,A,0,NULL,5,EIGEN_LARGEST);
                }
            }
        }
        csr_free(A);
    }
cleanup:
    if (runs!=NULL) { error |= ferror(runs)!=0; error |= fclose(runs)!=0; }
    if (pairs_file!=NULL) { error |= ferror(pairs_file)!=0; error |= fclose(pairs_file)!=0; }
    if (history_file!=NULL) { error |= ferror(history_file)!=0; error |= fclose(history_file)!=0; }
    printf("Spectral experiments: %d runs; infrastructure %s\n",run_id,error?"FAIL":"OK");
    return error?EXIT_FAILURE:EXIT_SUCCESS;
}
