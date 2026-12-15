#ifndef PETSC_WRAPPER_H
#define PETSC_WRAPPER_H

#include <petscksp.h>

#include "csr.h"
#include "defines.h"
#include "solvers.h"

typedef enum
{
    PETSC_SOLVER_CG,
    PETSC_SOLVER_BICGSTAB,
    PETSC_SOLVER_GMRES
} PetscSolverMethod;

typedef struct
{
    PetscInt           iterations;
    KSPConvergedReason reason;
    real               true_residual;
    PetscInt           matvecs;        // Chamadas de MatMult (-1 se indisponivel)
    real               matvec_seconds; // Tempo acumulado de MatMult (s)
} PetscSolverInfo;

PetscErrorCode csr_to_petsc(const CSR *A, Mat *B);

PetscErrorCode
petsc_solve(const CSR *A, const real *b, real *x, real tol, int max_iter, int restart, PetscSolverMethod method, PetscBool use_jacobi, PetscSolverInfo *info);

#endif  // PETSC_WRAPPER_H
