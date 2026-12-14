#include "../include/solvers.h"
#include "csr.h"
#include "vector.h"
#include <math.h>
#include <stdlib.h>

SolverStatus cg(const CSR *A, const real *b, real *x, real tol, int max_iter, real *history, SolverInfo *info)
{
    /*
     * Verifica os parâmetros de entrada
     *      A deve ser quadrada e possuir dimensão positiva
     *      tol deve ser positiva e finita
     *      max_iter deve ser não negativo
     *      Os ponteiros devem ser válidos
    */

    if (A == NULL || b == NULL || x == NULL || history == NULL || info == NULL)
    {
        printf("Error: pointers must be valid!\n");
        return SOLVER_ERROR;
    }
    if (!(A->n == A->m) || A->m <= 0)
    {
        printf("Error: A must be a square matrix!\n");
        return SOLVER_ERROR;
    }
    if (tol <= 0.0 || !isfinite(tol))
    {
        printf("Error: tol must be positive and finite!\n");
        return SOLVER_ERROR;
    }
    if (max_iter < 0)
    {
        printf("Error: max iter must be positive!\n");
        return SOLVER_ERROR;
    }

    int m = A->m;

    // Inicialização das informações da execução
    info->iterations    = 0;
    info->matvecs       = 0;
    info->true_residual = NAN;

    // Alocando vetors auxiliares
    real *r, *d, *q;

    r = calloc(m, sizeof(real));
    d = calloc(m, sizeof(real));
    q = calloc(m, sizeof(real));

    if (r == NULL || d == NULL || q == NULL)
    {
        free(r);
        free(d);
        free(q);

        fprintf(stderr, "Error allocating auxiliary vectors!\n");

        return SOLVER_ERROR;
    }

    real norm_b = vector_norm2(m, b);

    if (norm_b == 0.0)
    {
        norm_b = 1.0;
    }

    // Calculando o resíduo inicial
    csr_matvec(A, x, q);
    info->matvecs += 1;

    vector_copy(m, b, r);
    vector_axpy(m, q, r, -1);

    // Inicializando a direção da busca
    vector_copy(m, r, d);

    // Calcula o produto interno inicial
    real rho = vector_dot(m, r, r);

    // Armazena o resíduo da iteração zero
    history[0] = sqrt(rho) / norm_b;

    SolverStatus status = SOLVER_MAX_ITER;

    // Denominador do comprimento do passo
    real denominator;

    // Coeficiente de conjugação
    real beta;

    real lambda;
    real rho_new;

    while (info->iterations < max_iter)
    {
        // Verificando a convergência
        if (history[info->iterations] < tol)
        {
            status = SOLVER_CONVERGED;
            break;
        }

        csr_matvec(A, d, q);
        info->matvecs += 1;

        denominator = vector_dot(m, d, q);

        if (denominator <= 0 || !isfinite(denominator))
        {
            status = SOLVER_BREAKDOWN;
            break;
        }

        lambda = rho / denominator;

        if (!isfinite(lambda))
        {
            status = SOLVER_BREAKDOWN;
            break;
        }

        // Atualizando a solucao
        vector_axpy(m, d, x, lambda);

        // Atualizando o resíduo
        vector_axpy(m, q, r, -lambda);

        rho_new = vector_dot(m, r, r);

        info->iterations += 1;

        history[info->iterations] = sqrt(rho_new) / norm_b;

        if (history[info->iterations] < tol)
        {
            status = SOLVER_CONVERGED;
            break;
        }

        beta = rho_new / rho;

        // Atualizando a direção de busca
        vector_scale(m, d, beta);
        vector_axpy(m, r, d, 1);

        rho = rho_new;
    }

    if (status == SOLVER_MAX_ITER && history[info->iterations] < tol)
    {
        status = SOLVER_CONVERGED;
    }

    // Calcula o resíduo verdadeiro ao final
    csr_matvec(A, x, q);
    info->matvecs += 1;

    vector_copy(m, b, r);
    vector_axpy(m, q, r, -1);

    info->true_residual = vector_norm2(m, r) / norm_b;

    // liberando a memoria auxiliar
    free(r);
    free(d);
    free(q);

    return status;
}
