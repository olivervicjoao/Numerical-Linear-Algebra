#include "../include/lapack_wrapper.h"
#include <lapacke.h>

int lapack_tridiagonal_eigen(int n, const real *alpha, const real *beta, real *values, real *vectors)
{
    if (n <= 0 || alpha == NULL || values == NULL || vectors == NULL || (n > 1 && beta == NULL))
    {
        return -1;
    }
    // dstev modifica as diagonais, entao uso copias.
    real *off = calloc((size_t)n, sizeof(real));

    if (off == NULL)
    {
        return -1;
    }

    memcpy(values, alpha, (size_t)n * sizeof(real));
    if (n > 1)
    {
        memcpy(off, beta, (size_t)(n - 1) * sizeof(real));
    }

    int status = LAPACKE_dstev(LAPACK_COL_MAJOR, 'V', n, values, off, vectors, n);

    free(off);

    return status;
}

int lapack_symmetric_eigen(const CSR *A, real *values, real *vectors)
{
    if (A == NULL || values == NULL || vectors == NULL || A->n <= 0 || A->m != A->n)
    {
        return -1;
    }

    size_t n = (size_t)A->n;
    if (n > SIZE_MAX / sizeof(real) / n)
    {
        return -1;
    }

    // Montando a matriz densa em column-major. O caller alocou n*n posicoes.
    memset(vectors, 0, n * n * sizeof(real));

    for (int i = 0; i < A->m; ++i)
    {
        for (int k = A->rowptr[i]; k < A->rowptr[i + 1]; ++k)
        {
            vectors[i + (size_t)A->colind[k] * n] = A->val[k];
        }
    }

    // A matriz deve ser simetrica. dsyevd usa o triangulo superior.
    return LAPACKE_dsyevd(LAPACK_COL_MAJOR, 'V', 'U', A->n, vectors, A->n, values);
}
