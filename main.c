#include "include/problems.h"
#include <stdio.h>

/* Verifica se dois vetores possuem os mesmos valores,
 * considerando uma tolerância numérica. */
static void check_vector(size_t n, const real *x, const real *expected)
{
    for (size_t i = 0; i < n; ++i)
    {
        assert(fabs(x[i] - expected[i]) < 1e-12);
    }
}

static void check_symmetry(const CSR *A)
{
    assert(A->m == A->n);

    /* Percorre todas as linhas da matriz */
    for (int i = 0; i < A->m; ++i)
    {
        /* Percorre os elementos armazenados na linha i */
        for (int p = A->rowptr[i]; p < A->rowptr[i + 1]; ++p)
        {
            int j     = A->colind[p];
            int found = 0;

            /* Procura a_ji na linha j */
            for (int q = A->rowptr[j]; q < A->rowptr[j + 1]; ++q)
            {
                if (A->colind[q] == i)
                {
                    /* Verifica se a_ij == a_ji */
                    assert(fabs(A->val[p] - A->val[q]) < 1e-12);

                    found = 1;
                    break;
                }
            }

            /* O elemento simétrico deve existir */
            assert(found);
        }
    }
}

int main(void)
{
    int sizes[] = { 1, 2, 3, 4, 32, 64, 128, 256 };

    int expected_nnz[] = { 1, 12, 33, 64, 4992, 20224, 81408, 326656 };

    size_t num_tests = sizeof(sizes) / sizeof(sizes[0]);

    for (size_t t = 0; t < num_tests; ++t)
    {
        int N = sizes[t];

        printf("\nTestando Poisson 2D com N = %d\n", N);

        CSR *A = poisson2D(N);

        if (A == NULL)
        {
            fprintf(stderr, "Error creating matrix!\n");
            return 1;
        }

        /* TESTE A: dimensões e quantidade de não nulos */
        assert(A->m == N * N);
        assert(A->n == N * N);
        assert(A->nnz == expected_nnz[t]);

        printf("Dimensoes: %d x %d\n", A->m, A->n);
        printf("nnz = %d\n", A->nnz);

        /* TESTE B: estrutura CSR */
        assert(csr_check(A) == 0);

        printf("Estrutura CSR: OK\n");

        /* TESTE C: simetria */
        check_symmetry(A);

        printf("Simetria: OK\n");

        /* TESTE D: coeficientes do estêncil */

        real h           = 1.0 / (N + 1.0);
        real diagonal    = 4.0 / (h * h);
        real offdiagonal = -1.0 / (h * h);

        for (int i = 0; i < A->m; ++i)
        {
            int diagonal_count = 0;

            for (int p = A->rowptr[i]; p < A->rowptr[i + 1]; ++p)
            {
                if (A->colind[p] == i)
                {
                    assert(fabs(A->val[p] - diagonal) < 1e-12 * fabs(diagonal));

                    ++diagonal_count;
                }
                else
                {
                    assert(fabs(A->val[p] - offdiagonal) < 1e-12 * fabs(offdiagonal));
                }
            }

            /* Cada linha deve possuir exatamente
             * um elemento diagonal */
            assert(diagonal_count == 1);
        }

        printf("Coeficientes do estencil: OK\n");

        csr_free(A);

        printf("Teste aprovado.\n");
    }

    printf("\nTodos os testes passaram.\n");

    return 0;
}
