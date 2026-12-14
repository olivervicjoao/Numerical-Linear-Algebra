#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "csr.h"
#include "petsc_wrapper.h"
#include "preconditioners.h"
#include "problems.h"
#include "solvers.h"
#include "vector.h"

/* Funcao auxiliar para comparar nossos solvers com o PETSc */

static PetscErrorCode compare_solvers(const CSR *A, PetscSolverMethod method, PetscBool use_jacobi, real tol, int max_iter, int restart)
{
    PetscFunctionBeginUser;

    size_t m = (size_t)A->m;

    size_t history_size = (size_t)max_iter + 1;

    // Alocando vetores auxiliares

    real *b, *x_ours, *x_petsc;
    real *r, *inv_diag, *history;

    b        = calloc(m, sizeof(real));
    x_ours   = calloc(m, sizeof(real));
    x_petsc  = calloc(m, sizeof(real));
    r        = calloc(m, sizeof(real));
    inv_diag = calloc(m, sizeof(real));

    history = calloc(history_size, sizeof(real));

    if (b == NULL || x_ours == NULL || x_petsc == NULL || r == NULL || inv_diag == NULL || history == NULL)
    {
        free(b);
        free(x_ours);
        free(x_petsc);
        free(r);
        free(inv_diag);
        free(history);

        SETERRQ(PETSC_COMM_SELF, PETSC_ERR_MEM, "Error allocating auxiliary vectors!");
    }

    // Inicializando o lado direito

    vector_fill(m, b, 1.0);

    // Construindo o pre-condicionador

    if (use_jacobi)
    {
        int result = jacobi_build(A, inv_diag);

        assert(result == 0);
    }

    const real *preconditioner = use_jacobi ? inv_diag : NULL;

    SolverInfo      info_ours;
    PetscSolverInfo info_petsc;

    SolverStatus status;

    const char *method_name = NULL;

    /*
     * Resolvendo o sistema linear utilizando
     * nossos métodos iterativos
    */

    switch (method)
    {
        case PETSC_SOLVER_CG:
        {
            if (use_jacobi)
            {
                method_name = "PCG";

                status = pcg(A, b, x_ours, tol, max_iter, preconditioner, history, &info_ours);
            }
            else
            {
                method_name = "CG";

                status = cg(A, b, x_ours, tol, max_iter, history, &info_ours);
            }

            break;
        }

        case PETSC_SOLVER_BICGSTAB:
        {
            method_name = "BiCGSTAB";

            status = bicgstab(A, b, x_ours, tol, max_iter, preconditioner, history, &info_ours);

            break;
        }

        case PETSC_SOLVER_GMRES:
        {
            method_name = "GMRES";

            status = gmres(A, b, x_ours, tol, max_iter, restart, preconditioner, history, &info_ours);

            break;
        }

        default:
        {
            free(b);
            free(x_ours);
            free(x_petsc);
            free(r);
            free(inv_diag);
            free(history);

            SETERRQ(PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, "Error: invalid solver method!");
        }
    }

    /*
     * Resolvendo o mesmo sistema linear
     * utilizando o PETSc
    */

    PetscCall(petsc_solve(A, b, x_petsc, tol, max_iter, restart, method, use_jacobi, &info_petsc));

    // Calculando a diferença relativa entre as soluções

    vector_copy(m, x_petsc, r);
    vector_axpy(m, x_ours, r, -1.0);

    real norm_x = vector_norm2(m, x_petsc);

    if (norm_x == 0.0)
    {
        norm_x = 1.0;
    }

    real relative_error = vector_norm2(m, r) / norm_x;

    // Imprimindo os resultados

    printf("\n----------------------------------------\n");

    printf("Metodo = %s\n", method_name);

    printf("Pre-condicionador = %s\n", use_jacobi ? "Jacobi" : "Identidade");

    if (method == PETSC_SOLVER_GMRES)
    {
        printf("Restart = %d\n", restart);
    }

    printf("\nNossa implementacao:\n");

    printf("Status = %d\n", status);

    printf("Iteracoes = %d\n", info_ours.iterations);

    printf("Matvecs = %d\n", info_ours.matvecs);

    printf("Residuo verdadeiro = %.12e\n", info_ours.true_residual);

    printf("\nPETSc:\n");

    printf("Converged reason = %d\n", (int)info_petsc.reason);

    printf("Iteracoes = %" PetscInt_FMT "\n", info_petsc.iterations);

    printf("Residuo verdadeiro = %.12e\n", info_petsc.true_residual);

    printf("\nComparacao:\n");

    printf("Diferenca de iteracoes = %d\n", info_ours.iterations - (int)info_petsc.iterations);

    printf("Diferenca relativa das solucoes = %.12e\n", relative_error);

    // Verificando a convergência dos dois métodos

    assert(status == SOLVER_CONVERGED);

    assert(info_petsc.reason > 0);

    assert(isfinite(info_ours.true_residual));
    assert(isfinite(info_petsc.true_residual));

    assert(info_ours.true_residual < tol);
    assert(info_petsc.true_residual < tol);

    // Verificando a diferença entre as soluções

    assert(isfinite(relative_error));
    assert(relative_error < 1e-6);

    printf("Resultado: OK\n");

    // liberando a memoria auxiliar

    free(b);
    free(x_ours);
    free(x_petsc);
    free(r);
    free(inv_diag);
    free(history);

    PetscFunctionReturn(PETSC_SUCCESS);
}

int main(int argc, char **argv)
{
    // Inicializando o PETSc

    PetscCall(PetscInitialize(&argc, &argv, NULL, NULL));

    const int N = 8;

    const real tol   = 1e-8;
    const real gamma = 20.0;

    const int max_iter = 20000;
    const int restart  = 30;

    int passed = 0;

    /* TESTES COM POISSON 2D */

    printf("\n========================================\n");
    printf("         POISSON 2D - PETSc\n");
    printf("========================================\n");

    CSR *A = poisson2D(N);

    assert(A != NULL);

    printf("N = %d\n", N);
    printf("Dimensao = %d\n", A->m);
    printf("nnz = %d\n", A->nnz);

    PetscSolverMethod methods[] = { PETSC_SOLVER_CG, PETSC_SOLVER_BICGSTAB, PETSC_SOLVER_GMRES };

    for (size_t i = 0; i < 3; ++i)
    {
        for (int jacobi = 0; jacobi <= 1; ++jacobi)
        {
            PetscCall(compare_solvers(A, methods[i], jacobi ? PETSC_TRUE : PETSC_FALSE, tol, max_iter, restart));

            passed += 1;
        }
    }

    csr_free(A);

    /* TESTES COM CONVECCAO-DIFUSAO 2D */

    printf("\n========================================\n");
    printf("     CONVECCAO-DIFUSAO 2D - PETSc\n");
    printf("========================================\n");

    A = convectionDiffusion2D(N, gamma);

    assert(A != NULL);

    printf("N = %d\n", N);
    printf("Dimensao = %d\n", A->m);
    printf("nnz = %d\n", A->nnz);
    printf("Gamma = %.2f\n", gamma);

    /*
     * Não utilizamos CG neste problema,
     * pois a matriz não é simétrica.
    */

    for (size_t i = 1; i < 3; ++i)
    {
        for (int jacobi = 0; jacobi <= 1; ++jacobi)
        {
            PetscCall(compare_solvers(A, methods[i], jacobi ? PETSC_TRUE : PETSC_FALSE, tol, max_iter, restart));

            passed += 1;
        }
    }

    csr_free(A);

    /* RESULTADO FINAL */

    printf("\n========================================\n");
    printf("            RESULTADO FINAL\n");
    printf("========================================\n");

    printf("Comparacoes aprovadas = %d/10\n", passed);

    printf("\nTodos os testes passaram.\n");

    // Finalizando o PETSc

    PetscCall(PetscFinalize());

    return EXIT_SUCCESS;
}
