#include "../include/problems.h"
#include "csr.h"
#include "vector.h"
#include <stddef.h>
#include <stdio.h>

CSR *poisson2D(int N)
{
    // Verificação da dimensão da malha (válida ou não)
    if (N <= 0)
    {
        printf("Not a valid dimension!\n");
        return NULL;
    }

    // Calculando as dimensões da matriz
    int m   = N * N;
    int nnz = 5 * m - 4 * N;

    // Calculando o espaçamento da malha
    real h  = 1.0 / ((real)(N + 1));
    real h2 = h * h;

    // Calculando os coeficientes do estêncil
    real diagonal    = 4.0 / h2;
    real offdiagonal = -1.0 / h2;

    // Aqui, já vou fazer a alocação seguindo o formato CSR
    CSR *A = csr_alloc(m, m, nnz);

    if (A == NULL)
    {
        printf("Error allocating the matrix!\n");
        return NULL;
    }

    // Um contador simples (global) dos coeficientes armazenados
    int p = 0;

    // Laço para percorrer as linhas horizontais da malha
    for (int j = 0; j < N; ++j)
    {
        // percorrendo as colunas da malha
        for (int i = 0; i < N; ++i)
        {
            // Indie global da icognita
            int k = j * N + i;
            // Marcando o inicio da linha k no CSR
            A->rowptr[k] = p;

            // Vizinho sul
            if (j > 0)
            {
                A->colind[p] = k - N;
                A->val[p]    = offdiagonal;
                p += 1;
            }

            // Vizinho oeste
            if (i > 0)
            {
                A->colind[p] = k - 1;
                A->val[p]    = offdiagonal;
                p += 1;
            }
            // Diagonal principal (sempre existe)
            A->colind[p] = k;
            A->val[p]    = diagonal;
            p += 1;

            // Vizinho leste
            if (i < N - 1)
            {
                A->colind[p] = k + 1;
                A->val[p]    = offdiagonal;
                p += 1;
            }

            // Vizinho norte
            if (j < N - 1)
            {
                A->colind[p] = k + N;
                A->val[p]    = offdiagonal;
                p += 1;
            }
        }
    }

    A->rowptr[m] = p;

    // Verificando a qtd de elementos armazenados
    if (p != nnz)
    {
        csr_free(A);
        printf("Error creating the matrix!\n");
        return NULL;
    }

    // Valida a estrutura CSR
    if (csr_check(A) != 0)
    {
        csr_free(A);
        printf("Error creating the matrix!\n");
        return NULL;
    }

    return A;
}

CSR *convectionDiffusion2D(int N, real gamma)
{
    // Verificação da dimensão da malha(válida ou não)
    if (N <= 0)
    {
        printf("Not a valid dimension!\n");
        return NULL;
    }

    // Calculando as dimensões da matriz
    int m   = N * N;
    int nnz = 5 * m - 4 * N;

    // Calculando o espaçamento da malha
    real h  = 1.0 / ((real)(N + 1));
    real h2 = h * h;

    // Calculando os coeficientes de difusão e de conveccão
    real diffusion  = 1.0 / h2;
    real convection = gamma / (2.0 * h);

    // Calculando os coeficientes do estêncil
    real diagonal = 4.0 * diffusion;
    real lower    = -diffusion - convection;
    real upper    = -diffusion + convection;

    // Aqui, já vou fazer a alocação seguindo o formato CSR
    CSR *A = csr_alloc(m, m, nnz);

    if (A == NULL)
    {
        printf("Error allocating the matrix!\n");
        return NULL;
    }

    // Um contador simples (global) dos coeficientes armazenados
    int p = 0;

    // Laço para percorrer as linhas horizontais da malha
    for (int j = 0; j < N; ++j)
    {
        // percorrendo as colunas da malha
        for (int i = 0; i < N; ++i)
        {
            // Indie global da icognita
            int k = j * N + i;
            // Marcando o inicio da linha k no CSR
            A->rowptr[k] = p;

            // Vizinho sul
            if (j > 0)
            {
                A->colind[p] = k - N;
                A->val[p]    = lower;
                p += 1;
            }

            // Vizinho oeste
            if (i > 0)
            {
                A->colind[p] = k - 1;
                A->val[p]    = lower;
                p += 1;
            }
            // Diagonal principal (sempre existe)
            A->colind[p] = k;
            A->val[p]    = diagonal;
            p += 1;

            // Vizinho leste
            if (i < N - 1)
            {
                A->colind[p] = k + 1;
                A->val[p]    = upper;
                p += 1;
            }

            // Vizinho norte
            if (j < N - 1)
            {
                A->colind[p] = k + N;
                A->val[p]    = upper;
                p += 1;
            }
        }
    }

    A->rowptr[m] = p;

    // Verificando a qtd de elementos armazenados
    if (p != nnz)
    {
        csr_free(A);
        printf("Error creating the matrix!\n");
        return NULL;
    }

    // Valida a estrutura CSR
    if (csr_check(A) != 0)
    {
        csr_free(A);
        printf("Error creating the matrix!\n");
        return NULL;
    }

    return A;
}
