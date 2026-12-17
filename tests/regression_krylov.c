/* Regressao direcionada: executar na raiz do repositorio.
 * Opcional: compilar com -DREGRESSION_PETSC para comparar GMRES com PETSc. */
#include "solvers.h"
#include "problems.h"
#ifdef REGRESSION_PETSC
#include "petsc_wrapper.h"
#endif

static int run_case(const char *name, CSR *A, int gmres_case, int jacobi,
                    int external, int max_iter, int restart)
{
    const real tol = 1e-8;
    if (A == NULL || csr_check(A) != 0)
    {
        fprintf(stderr, "%s: invalid matrix\n", name);
        csr_free(A);
        return 1;
    }
    size_t m = (size_t)A->m;
    real *b = calloc(m, sizeof(real));
    real *x = calloc(m, sizeof(real));
    real *d = calloc(m, sizeof(real));
    real *r = calloc(m, sizeof(real));
    real *h = calloc((size_t)max_iter + 1, sizeof(real));
    int failed = 1;
    if (!b || !x || !d || !r || !h) goto cleanup;
    if (external)
    {
        vector_fill(m, x, 1.0);
        csr_matvec(A, x, b);
        vector_fill(m, x, 0.0);
    }
    else vector_fill(m, b, 1.0);
    if (jacobi && jacobi_build(A, d) != 0) goto cleanup;

    SolverInfo info = {.true_residual = NAN};
    SolverStatus status = gmres_case
        ? gmres(A, b, x, tol, max_iter, restart, jacobi ? d : NULL, h, &info)
        : bicgstab(A, b, x, tol, max_iter, jacobi ? d : NULL, h, &info);
    csr_matvec(A, x, r);
    vector_scale(m, r, -1.0);
    vector_axpy(m, b, r, 1.0);
    real verified = vector_norm2(m, r) / vector_norm2(m, b);
    failed = status == SOLVER_ERROR || !isfinite(verified) ||
        !isfinite(info.true_residual) || fabs(verified - info.true_residual) > 1e-12 ||
        (status == SOLVER_CONVERGED && verified >= tol) ||
        info.iterations < 0 || info.iterations > max_iter;
    /* Estas matrizes pequenas e as duas externas convergiram nos testes
       locais. Para gamma=100, a regressao exige status honesto, nao uma
       contagem de iteracoes fixa ou convergencia garantida. */
    if (gmres_case && status != SOLVER_CONVERGED) failed = 1;
    if (!gmres_case && status == SOLVER_CONVERGED &&
        (info.full_iterations > info.iterations || info.full_iterations < 0 ||
        info.matvecs != info.iterations + info.full_iterations + 2 + info.residual_restarts)) failed = 1;
    printf("%s,%s,%s,iter=%d,full=%d,restarts=%d,matvecs=%d,status=%d,res=%.12e,%s\n",
        name, gmres_case ? "GMRES" : "BiCGSTAB", jacobi ? "Jacobi" : "Identity",
        info.iterations, info.full_iterations, info.residual_restarts, info.matvecs,
        (int)status, verified, failed ? "FAIL" : "OK");
#ifdef REGRESSION_PETSC
    if (gmres_case && external)
    {
        PetscSolverInfo ref;
        vector_fill(m, x, 0.0);
        PetscErrorCode ierr = petsc_solve(A, b, x, tol, max_iter, restart,
                                          PETSC_SOLVER_GMRES, jacobi ? PETSC_TRUE : PETSC_FALSE, &ref);
        if (ierr != PETSC_SUCCESS) failed = 1;
        else printf("%s,PETSc,GMRES,iter=%d,reason=%d,res=%.12e\n", name,
                    (int)ref.iterations, (int)ref.reason, ref.true_residual);
    }
#endif
cleanup:
    free(b); free(x); free(d); free(r); free(h); csr_free(A);
    return failed;
}

int main(int argc, char **argv)
{
#ifdef REGRESSION_PETSC
    if (PetscInitialize(&argc, &argv, NULL, NULL) != PETSC_SUCCESS) return EXIT_FAILURE;
#else
    (void)argc; (void)argv;
#endif
    int failed = 0;
#ifndef REGRESSION_SMALL
    failed += run_case("apache1", csr_read_mtx("resources/matrix/SPD/apache1.mtx"), 1, 1, 1, 20000, 30);
    failed += run_case("Pres_Poisson", csr_read_mtx("resources/matrix/SPD/Pres_Poisson.mtx"), 1, 1, 1, 20000, 30);
#endif
    for (int j = 0; j <= 1; ++j)
    {
        failed += run_case("Poisson_N8", poisson2D(8), 1, j, 0, 20000, 5);
        failed += run_case("Poisson_N8", poisson2D(8), 0, j, 0, 20000, 30);
        failed += run_case("CD_N64_gamma100", convectionDiffusion2D(64, 100.0), 0, j, 0, 20000, 30);
        failed += run_case("CD_N128_gamma100", convectionDiffusion2D(128, 100.0), 0, j, 0, 20000, 30);
        failed += run_case("CD_N64_gamma100_limit1", convectionDiffusion2D(64, 100.0), 0, j, 0, 1, 30);
    }
    printf("Regression: %d failures\n", failed);
#ifdef REGRESSION_PETSC
    if (PetscFinalize() != PETSC_SUCCESS) ++failed;
#endif
    return failed ? EXIT_FAILURE : EXIT_SUCCESS;
}
