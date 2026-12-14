#ifndef SOLVERS_H
#define SOLVERS_H

#include "csr.h"
#include "defines.h"
#include "vector.h"

typedef struct
{
    int  iterations;
    int  matvecs;
    real true_residual;
} SolverInfo;

typedef enum
{
    SOLVER_CONVERGED,
    SOLVER_MAX_ITER,
    SOLVER_BREAKDOWN,
    SOLVER_ERROR
} SolverStatus;

SolverStatus cg(const CSR *A, const real *b, real *x, real tol, int max_iter, real *history, SolverInfo *info);

#endif  // SOLVERS_H
