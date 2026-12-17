/* Teste independente da instrumentacao dos solvers proprios.
 * Nao utiliza PETSc, MPI ou matrizes externas. */
#include <time.h>
#include "solvers.h"
#include "problems.h"

typedef enum { TEST_CG, TEST_PCG, TEST_BICGSTAB, TEST_GMRES } TestMethod;

static const char *method_name(TestMethod method)
{
    switch (method)
    {
        case TEST_CG:       return "CG";
        case TEST_PCG:      return "PCG";
        case TEST_BICGSTAB: return "BiCGSTAB";
        case TEST_GMRES:    return "GMRES(5)";
    }
    return "unknown";
}

static int run_case(const CSR *A, const char *problem, TestMethod method,
                    int jacobi, int exact_initial, int max_iter, SolverInfo *info)
{
    const real tol = 1e-8;
    const int restart = 5;
    size_t m = (size_t)A->m;
    real *b = calloc(m, sizeof(real));
    real *x = calloc(m, sizeof(real));
    real *r = calloc(m, sizeof(real));
    real *d = calloc(m, sizeof(real));
    real *history = calloc((size_t)max_iter + 1, sizeof(real));
    int failed = 1;

    if (!b || !x || !r || !d || !history)
        goto cleanup;

    if (jacobi && jacobi_build(A, d) != 0)
        goto cleanup;

    if (exact_initial)
    {
        vector_fill(m, x, 1.0);
        csr_matvec(A, x, b); // Fora da medicao do solver.
    }
    else
        vector_fill(m, b, 1.0);

    // Sentinela: verifica se o solver reinicia o acumulador a cada chamada.
    info->matvec_seconds = 12345.0;
    info->matvecs = -1;
    struct timespec start, end;
    if (clock_gettime(CLOCK_MONOTONIC, &start) != 0)
        goto cleanup;

    SolverStatus status = SOLVER_ERROR;
    switch (method)
    {
        case TEST_CG:
            status = cg(A, b, x, tol, max_iter, history, info);
            break;
        case TEST_PCG:
            status = pcg(A, b, x, tol, max_iter, d, history, info);
            break;
        case TEST_BICGSTAB:
            status = bicgstab(A, b, x, tol, max_iter, jacobi ? d : NULL,
                              history, info);
            break;
        case TEST_GMRES:
            status = gmres(A, b, x, tol, max_iter, restart, jacobi ? d : NULL,
                           history, info);
            break;
    }
    if (clock_gettime(CLOCK_MONOTONIC, &end) != 0)
        goto cleanup;

    real total = (real)(end.tv_sec - start.tv_sec)
               + (real)(end.tv_nsec - start.tv_nsec) * 1e-9;
    real fraction = total > 0.0 ? 100.0 * info->matvec_seconds / total : NAN;

    // Verificacao independente, fora do tempo e da contagem do solver.
    csr_matvec(A, x, r);
    vector_scale(m, r, -1.0);
    vector_axpy(m, b, r, 1.0);
    real norm_b = vector_norm2(m, b);
    if (norm_b == 0.0) norm_b = 1.0;
    real residual = vector_norm2(m, r) / norm_b;
    int k = info->iterations;

    int counts_ok = 0;
    if (k == 0)
        counts_ok = info->matvecs == 2;
    else if (method == TEST_CG || method == TEST_PCG)
        counts_ok = info->matvecs == k + 2;
    else if (method == TEST_BICGSTAB)
        counts_ok = info->full_iterations >= 0 && info->full_iterations <= k &&
                    info->residual_restarts >= 0 &&
                    info->matvecs == k + info->full_iterations + 2 + info->residual_restarts;
    else
    {
        int cycles = info->matvecs - k - 1;
        counts_ok = cycles >= 1 + (k - 1) / restart && cycles <= k;
    }

    // Os casos com limite 0 ou 1 nao precisam convergir.
    int status_ok = exact_initial ? (status == SOLVER_CONVERGED && k == 0)
                  : max_iter == 0 ? (status == SOLVER_MAX_ITER && k == 0)
                  : max_iter == 1 ? (status == SOLVER_MAX_ITER && k == 1)
                  : (status == SOLVER_CONVERGED && k > 0);

    failed = !(status_ok && counts_ok && k >= 0 && k <= max_iter &&
        isfinite(residual) && isfinite(info->true_residual) &&
        fabs(residual - info->true_residual) <= 1e-12 &&
        (status != SOLVER_CONVERGED || residual < tol) &&
        isfinite(total) && total > 0.0 &&
        isfinite(info->matvec_seconds) && info->matvec_seconds >= 0.0 &&
        info->matvec_seconds <= total + 1e-12);

    // Zero e permitido: depende da resolucao do relogio.
    printf("%s,%s,%s,%s,%d,%d,%d,%d,%d,%.12e,%.12e,%.6f,%.12e,%s\n",
           problem, method_name(method), jacobi ? "Jacobi" : "Identity",
           exact_initial ? "exact" : "zero", max_iter, (int)status, k,
           info->matvecs, info->residual_restarts, total,
           info->matvec_seconds, fraction, residual, failed ? "FAIL" : "OK");

cleanup:
    if (failed) fprintf(stderr, "FAIL: %s / %s (Jacobi=%d, max_iter=%d, exact=%d)\n",
                        problem, method_name(method), jacobi, max_iter, exact_initial);
    free(b); free(x); free(r); free(d); free(history);
    return failed;
}

int main(void)
{
    CSR *poisson = poisson2D(8);
    CSR *cd64 = convectionDiffusion2D(64, 100.0);
    CSR *cd128 = convectionDiffusion2D(128, 100.0);
    if (!poisson || !cd64 || !cd128 || csr_check(poisson) ||
        csr_check(cd64) || csr_check(cd128))
    {
        csr_free(poisson); csr_free(cd64); csr_free(cd128);
        return EXIT_FAILURE;
    }

    SolverInfo info = {.true_residual = NAN};
    int failed = 0, total = 0;
    printf("problem,method,preconditioner,x0,max_iter,status,iterations,matvecs,"
           "residual_restarts,total_seconds,matvec_seconds,matvec_percentage,"
           "verified_residual,result\n");
    for (int method = TEST_CG; method <= TEST_GMRES; ++method)
    {
        int first = method == TEST_PCG ? 1 : 0;
        int last = method == TEST_CG ? 0 : 1;
        for (int j = first; j <= last; ++j)
        {
            failed += run_case(poisson, "Poisson_N8", method, j, 0, 20000, &info);
            failed += run_case(poisson, "Poisson_N8", method, j, 0, 0, &info);
            failed += run_case(poisson, "Poisson_N8", method, j, 0, 1, &info);
            failed += run_case(poisson, "Poisson_N8", method, j, 1, 20000, &info);
            total += 4;
        }
    }
    for (int j = 0; j <= 1; ++j)
    {
        failed += run_case(cd64, "CD_N64_gamma100", TEST_BICGSTAB, j, 0, 20000, &info);
        failed += run_case(cd128, "CD_N128_gamma100", TEST_BICGSTAB, j, 0, 20000, &info);
        total += 2;
    }
    csr_free(poisson); csr_free(cd64); csr_free(cd128);
    fprintf(stderr, "Matvec timing: %d/%d passed\n", total - failed, total);
    return failed ? EXIT_FAILURE : EXIT_SUCCESS;
}
