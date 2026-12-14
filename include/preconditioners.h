#ifndef PRECONDITIONERS_H
#define PRECONDITIONERS_H

#include "csr.h"
#include "defines.h"
#include "vector.h"

int jacobi_build(const CSR *A, real *inv_diag);

void jacobi_apply(size_t m, const real *inv_diag, const real *r, real *z);

#endif  // PRECONDITIONERS_H
