#ifndef LAPACK_WRAPPER_H
#define LAPACK_WRAPPER_H

#include "csr.h"
#include "defines.h"

// Autovalores em ordem crescente; autovetores armazenados por colunas.
// Os arrays de entrada nao sao modificados. Retorna 0 se LAPACK teve sucesso.
int lapack_tridiagonal_eigen(int n, const real *alpha, const real *beta, real *values, real *vectors);
int lapack_symmetric_eigen(const CSR *A, real *values, real *vectors);

#endif  // LAPACK_WRAPPER_H
