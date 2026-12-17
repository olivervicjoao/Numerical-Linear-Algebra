#ifndef VECTOR_H
#define VECTOR_H

#include "defines.h"
#include <stddef.h>

void vector_print(size_t n, const real *x);
real vector_dot(size_t n, const real *x, const real *y);
real vector_norm2(size_t n, const real *x);
void vector_copy(size_t n, const real *x, real *y);
void vector_fill(size_t n, real *x, real alpha);
void vector_scale(size_t n, real *x, real alpha);
void vector_axpy(size_t n, const real *x, real *y, real alpha);

#endif  // VECTOR_H
