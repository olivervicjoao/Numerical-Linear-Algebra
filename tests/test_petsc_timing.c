/* Validacao da instrumentacao MatMult do PETSc.
 * Executar com um processo e sem opcoes que alterem o KSP/PC ou monitores.
 * CSV em stdout, resumo e diagnosticos em stderr. */
#include <time.h>
#include <petsclog.h>
#include "petsc_wrapper.h"
#include "problems.h"

static real wall_time(void)
{
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t) != 0) return NAN;
    return (real)t.tv_sec + 1e-9 * (real)t.tv_nsec;
}

/* Leitura independente dos contadores cumulativos, fora do wrapper. */
static PetscErrorCode read_matmult(PetscEventPerfInfo *perf)
{
    PetscLogEvent event = -1;
    PetscFunctionBeginUser;
    PetscCall(PetscLogEventGetId("MatMult", &event));
    PetscCheck(event >= 0, PETSC_COMM_SELF, PETSC_ERR_SUP,
               "MatMult profiling unavailable (PETSc needs logging enabled)");
    PetscCall(PetscLogEventGetPerfInfo(PETSC_DETERMINE, event, perf));
    PetscFunctionReturn(PETSC_SUCCESS);
}

// Teste de controle: tres MatMult explicitos devem incrementar o evento em 3.
static PetscErrorCode check_known_count(const CSR *A)
{
    Mat B;
    Vec x, y;
    PetscEventPerfInfo before = {0}, after = {0};
    PetscFunctionBeginUser;
    PetscCall(csr_to_petsc(A, &B));
    PetscCall(MatCreateVecs(B, &x, &y));
    PetscCall(VecSet(x, 1.0));
    PetscCall(read_matmult(&before));
    for (int i = 0; i < 3; ++i)
    {
        PetscCall(MatMult(B, x, y));
    }
    PetscCall(read_matmult(&after));
    PetscCall(VecDestroy(&x));
    PetscCall(VecDestroy(&y));
    PetscCall(MatDestroy(&B));
    PetscCheck(after.count - before.count == 3 &&
               isfinite(after.time - before.time) && after.time >= before.time,
               PETSC_COMM_SELF, PETSC_ERR_PLIB, "Unexpected MatMult profile counters");
    PetscFunctionReturn(PETSC_SUCCESS);
}

static const char *method_name(PetscSolverMethod method)
{
    switch (method)
    {
        case PETSC_SOLVER_CG: return "CG";
        case PETSC_SOLVER_BICGSTAB: return "BiCGSTAB";
        case PETSC_SOLVER_GMRES: return "GMRES";
    }
    return "unknown";
}

static int run_case(const char *problem, const CSR *A,
                    PetscSolverMethod method, PetscBool jacobi,
                    int max_iter, int exact_guess, int repetition,
                    int check_delta)
{
    const real tol = 1e-8;
    if (!A) return 1;
    size_t n = (size_t)A->m;
    real *b = calloc(n, sizeof(*b));
    real *x = calloc(n, sizeof(*x));
    real *r = calloc(n, sizeof(*r));
    PetscSolverInfo info = {.reason = KSP_CONVERGED_ITERATING,
                            .true_residual = NAN, .matvecs = -1,
                            .matvec_seconds = NAN};
    PetscEventPerfInfo before = {0}, after = {0};
    int failed = 1;
    if (!b || !x || !r) goto cleanup;
    vector_fill(n, b, 1.0);
    if (exact_guess)
    {
        vector_fill(n, x, 1.0);
        csr_matvec(A, x, b);
    }
    if (check_delta && read_matmult(&before) != PETSC_SUCCESS) goto cleanup;
    real start = wall_time();
    PetscErrorCode ierr = petsc_solve(A, b, x, tol, max_iter, 30,
                                     method, jacobi, &info);
    real total = wall_time() - start;
    if (ierr != PETSC_SUCCESS) goto cleanup;
    if (check_delta && read_matmult(&after) != PETSC_SUCCESS) goto cleanup;

    // Verificando o residuo por CSR, fora do intervalo medido.
    csr_matvec(A, x, r);
    vector_scale(n, r, -1.0);
    vector_axpy(n, b, r, 1.0);
    real norm_b = vector_norm2(n, b);
    real verified = vector_norm2(n, r) / (norm_b > 0.0 ? norm_b : 1.0);
    real percentage = total > 0.0 ? 100.0 * info.matvec_seconds / total : NAN;
    PetscInt delta_count = check_delta ? (PetscInt)(after.count - before.count) : -1;
    real delta_time = check_delta ? (real)(after.time - before.time) : NAN;

    failed = !isfinite(total) || total < 0.0 ||
             info.matvecs < 1 || !isfinite(info.matvec_seconds) ||
             info.matvec_seconds < 0.0 ||
             info.matvec_seconds > total + 1e-6 ||
             !isfinite(verified) || !isfinite(info.true_residual) ||
             fabs(verified - info.true_residual) > 1e-12 ||
             info.iterations < 0 || info.iterations > max_iter;
    if (check_delta && (info.matvecs != delta_count ||
                       fabs(info.matvec_seconds - delta_time) > 1e-12)) failed = 1;
    if (max_iter > 1 && (info.reason <= 0 || verified >= tol)) failed = 1;
    if (max_iter == 1 && (info.reason != KSP_DIVERGED_ITS ||
                          info.iterations != 1 || verified < tol)) failed = 1;
    if (exact_guess && info.iterations != 0) failed = 1;

    printf("%s,%d,%s,%s,%d,%d,%d,%d,%d,%.12e,%.12e,%.8f,%d,%.12e,%.12e,%.12e,%s\n",
           problem, A->m, method_name(method), jacobi ? "Jacobi" : "Identity",
           repetition, max_iter, (int)info.iterations, (int)info.reason,
           (int)info.matvecs, total, info.matvec_seconds, percentage,
           (int)delta_count, delta_time, info.true_residual, verified,
           failed ? "FAIL" : "OK");
cleanup:
    if (failed) fprintf(stderr, "%s %s repetition %d: FAIL\n",
                        problem, method_name(method), repetition);
    free(b); free(x); free(r);
    return failed;
}

int main(int argc, char **argv)
{
    if (PetscInitialize(&argc, &argv, NULL, NULL) != PETSC_SUCCESS)
        return EXIT_FAILURE;
    int failures = 0, total = 0;
    CSR *P = poisson2D(32);
    CSR *C = convectionDiffusion2D(32, 20.0);
    if (!P || !C)
    {
        fprintf(stderr, "Error: could not create model matrices\n");
        csr_free(P); csr_free(C); (void)PetscFinalize();
        return EXIT_FAILURE;
    }
    printf("problem,dimension,method,preconditioner,repetition,max_iter,iterations,reason,matvecs,seconds,matvec_seconds,matvec_percentage,external_delta_count,external_delta_seconds,true_residual,verified_residual,result\n");

    // Primeira chamada testa a ativacao automatica do profiler pelo wrapper.
    failures += run_case("Poisson_first", P, PETSC_SOLVER_CG, PETSC_FALSE,
                         20000, 0, 1, 0); ++total;

    // Tres produtos fora do wrapper: nao devem aparecer no proximo solve.
    int control_failed = check_known_count(P) != PETSC_SUCCESS;
    fprintf(stderr, "Direct MatMult control (3 calls): %s\n",
            control_failed ? "FAIL" : "OK");

    // Duas chamadas por configuracao: os acumuladores nao podem vazar
    // entre resolucoes, mesmo quando o metodo e a matriz mudam.
    for (int rep = 1; rep <= 2; ++rep)
    {
        for (int j = 0; j <= 1; ++j)
        {
            PetscBool jacobi = j ? PETSC_TRUE : PETSC_FALSE;
            for (int method = PETSC_SOLVER_CG; method <= PETSC_SOLVER_GMRES; ++method)
            {
                failures += run_case("Poisson", P, (PetscSolverMethod)method,
                                     jacobi, 20000, 0, rep, 1); ++total;
                if (method != PETSC_SOLVER_CG)
                {
                    failures += run_case("ConvectionDiffusion", C, (PetscSolverMethod)method,
                                         jacobi, 20000, 0, rep, 1); ++total;
                }
            }
        }
    }
    // Casos de parada imediata e por limite de iteracoes.
    failures += run_case("Poisson_exact_guess", P, PETSC_SOLVER_CG, PETSC_FALSE,
                         20000, 1, 1, 1); ++total;
    failures += run_case("Poisson_limit1", P, PETSC_SOLVER_GMRES, PETSC_FALSE,
                         1, 0, 1, 1); ++total;

    csr_free(P); csr_free(C);
    PetscErrorCode ierr = PetscFinalize();
    fprintf(stderr, "PETSc matvec timing: %d/%d passed\n", total - failures, total);
    return failures || control_failed || ierr != PETSC_SUCCESS ? EXIT_FAILURE : EXIT_SUCCESS;
}
