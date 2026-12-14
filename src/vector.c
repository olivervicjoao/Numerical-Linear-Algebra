#include "../include/vector.h"
#include "defines.h"
#include <math.h>
#include <stddef.h>
#include <stdio.h>

void vector_print(size_t n, const real *x)
{
    printf("[ ");
    for (size_t i = 0; i < n; ++i)
    {
        printf("%.5f ", x[i]);
    }
    printf("]\n");
}

real vector_dot(size_t n, const real *x, const real *y)
{
    real sum = 0;

    for (size_t i = 0; i < n; ++i)
    {
        sum += x[i] * y[i];
    }

    return sum;
}

real vector_norm2(size_t n, const real *x)
{
    real sum = 0;

    sum = vector_dot(n, x, x);

    return sqrt(sum);
}

void vector_copy(size_t n, const real *x, real *y)
{
    for (size_t i = 0; i < n; ++i)
    {
        y[i] = x[i];
    }
}

void vector_fill(size_t n, real *x, real alpha)
{
    for (size_t i = 0; i < n; ++i)
    {
        x[i] = alpha;
    }
}

void vector_scale(size_t n, real *x, real alpha)
{
    for (size_t i = 0; i < n; ++i)
    {
        x[i] *= alpha;
    }
}

void vector_axpy(size_t n, const real *x, real *y, real alpha)
{
    for (size_t i = 0; i < n; ++i)
    {
        y[i] += x[i] * alpha;
    }
}
