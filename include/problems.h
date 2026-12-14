#ifndef PROBLEMS_H
#define PROBLEMS_H

/*
 * Nesse arquivo estou definindo alguns problemas propostos pelo professor para testar os
 * resolvedores KSP dados
 */

#include "csr.h"
#include "defines.h"
#include "vector.h"

CSR *poisson2D(int N);
CSR *convectionDiffusion2D(int N, real gamma);

#endif  // PROBLEMS_H
