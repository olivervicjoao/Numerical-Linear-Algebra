#include "../include/preconditioners.h"

int jacobi_build(const CSR *A, real *inv_diag)
{
    // Checagens iniciais
    if (A == NULL || inv_diag == NULL)
    {
        printf("Error: Invalid pointers!\n");
        return 1;
    }
    if (A->m != A->n || A->m <= 0)
    {
        printf("Error: Invalid dimensions!\n");
        return 1;
    }

    if (csr_check(A) != 0)
    {
        printf("Error: invalid matrix!\n");
        return 1;
    }

    bool found;
    real diagonal;

    for (int i = 0; i < A->m; ++i)
    {
        found = false;

        for (int p = A->rowptr[i]; p < A->rowptr[i + 1]; ++p)
        {
            if (A->colind[p] == i)
            {
                diagonal = A->val[p];

                if (diagonal == 0 || !isfinite(diagonal))
                {
                    printf("Error: can't calculate the inverse of the diagonal!\n");
                    return 1;
                }

                inv_diag[i] = 1.0 / diagonal;

                if (!isfinite(inv_diag[i]))
                {
                    printf("Error: inverse of diagonal is not finite!\n");
                    return 1;
                }

                found = true;

                break;
            }
        }

        if (!found)
        {
            printf("This line doesn't have diagonal!\n");
            return 1;
        }
    }

    return 0;
}

void jacobi_apply(size_t m, const real *inv_diag, const real *r, real *z)
{
    for (size_t i = 0; i < m; ++i)
    {
        z[i] = inv_diag[i] * r[i];
    }
}
