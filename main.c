#include "csr.h"
#include "include/vector.h"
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

int main(void)
{
    return 0;
}
