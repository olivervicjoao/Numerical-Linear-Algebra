
#ifndef SOLVERS_H
#define SOLVERS_H

#include "csr.h"
#include "defines.h"
#include "preconditioners.h"
#include "vector.h"

typedef struct
{
    int  iterations;
    int  matvecs;
    real true_residual;
    int  full_iterations;    // Ciclos completos do BiCGSTAB
    int  residual_restarts;  // Reinicializacoes por residuo verdadeiro
    real matvec_seconds;    // Tempo acumulado dos produtos matriz-vetor (s)
} SolverInfo;

typedef enum
{
    SOLVER_CONVERGED,
    SOLVER_MAX_ITER,
    SOLVER_BREAKDOWN,
    SOLVER_ERROR
} SolverStatus;

SolverStatus cg(const CSR *A, const real *b, real *x, real tol, int max_iter, real *history, SolverInfo *info);
SolverStatus pcg(const CSR *A, const real *b, real *x, real tol, int max_iter, const real *inv_diag, real *history, SolverInfo *info);
SolverStatus bicgstab(const CSR *A, const real *b, real *x, real tol, int max_iter, const real *inv_diag, real *history, SolverInfo *info);
SolverStatus gmres(const CSR *A, const real *b, real *x, real tol, int max_iter, int restart, const real *inv_diag, real *history, SolverInfo *info);

#endif  // SOLVERS_H
