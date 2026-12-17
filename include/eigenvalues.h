#ifndef EIGENVALUES_H
#define EIGENVALUES_H

#include "csr.h"
#include "defines.h"
#include "vector.h"

typedef struct
{
    int iterations;
    long long matvecs;           // Inclui os matvecs dos sistemas internos
    real true_residual;          // Maior residuo relativo dos autopares retornados
    int inner_solves;
    long long inner_iterations;
    long long inner_matvecs;
    real inner_residual;         // Ultimo residuo verdadeiro do resolvedor interno
    int converged_pairs;
    int returned_pairs;
    int lapack_info;
} EigenInfo;

typedef enum
{
    EIGEN_CONVERGED,
    EIGEN_MAX_ITER,
    EIGEN_BREAKDOWN,
    EIGEN_ERROR,
    EIGEN_INNER_FAILED
} EigenStatus;

typedef enum
{
    EIGEN_INNER_CG,
    EIGEN_INNER_GMRES
} EigenInnerMethod;

typedef enum
{
    EIGEN_SMALLEST,
    EIGEN_LARGEST
} EigenTarget;

typedef struct
{
    real theta;
    real estimated_residual;
    real true_residual;
} EigenPair;

// x: entrada e saida. history: NULL ou max_iter posicoes.
EigenStatus power(const CSR *A, real *x, real *theta, real tol, int max_iter, real *history, EigenInfo *info);

// CG somente se A - sigma*I for SPD. O sistema interno parte de zero.
EigenStatus inverse_power(const CSR *A, real *x, real *theta, real sigma, real tol, int max_iter,
                          real inner_tol, int inner_max_iter, int restart, EigenInnerMethod method,
                          real *history, EigenInfo *info);

// x0: somente leitura. pairs[nev], vectors[n*nev] em colunas, history[max_iter] opcional.
// A verificacao de Ritz ocorre a cada check_every passos, no ultimo passo e no breakdown.
// history contem NAN nos passos sem verificacao. Os pares retornam em ordem crescente
// (SMALLEST) ou decrescente (LARGEST). Consultar info->returned_pairs.
EigenStatus lanczos(const CSR *A, const real *x0, int nev, EigenTarget target, real tol, int max_iter,
                    int check_every, EigenPair *pairs, real *vectors, real *history, EigenInfo *info);

// Cria D^(-1/2)*A*D^(-1/2), sem alterar A. Caller libera com csr_free.
CSR *eigen_jacobi_scale(const CSR *A);

#endif  // EIGENVALUES_H
