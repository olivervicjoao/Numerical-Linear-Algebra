#include "../include/solvers.h"
#include <time.h>

// Mede somente o produto matriz-vetor, sem alterar o CSR do professor.
static void timed_matvec(const CSR *A, const real *x, real *y, SolverInfo *info)
{
    struct timespec start, end;

    int start_status = clock_gettime(CLOCK_MONOTONIC, &start);
    csr_matvec(A, x, y);
    int end_status = clock_gettime(CLOCK_MONOTONIC, &end);

    // O produto foi realizado, mesmo se o relogio falhar.
    info->matvecs += 1;

    if (start_status != 0 || end_status != 0)
    {
        info->matvec_seconds = NAN;
        return;
    }

    real elapsed = (real)(end.tv_sec - start.tv_sec)
                 + (real)(end.tv_nsec - start.tv_nsec) * 1e-9;

    if (!isfinite(elapsed) || elapsed < 0.0)
    {
        info->matvec_seconds = NAN;
        return;
    }

    info->matvec_seconds += elapsed;
}

SolverStatus cg(const CSR *A, const real *b, real *x, real tol, int max_iter, real *history, SolverInfo *info)
{
    /*
     * Verifica os parâmetros de entrada
     *      A deve ser quadrada e possuir dimensão positiva
     *      tol deve ser positiva e finita
     *      max_iter deve ser não negativo
     *      Os ponteiros devem ser válidos
    */

    if (A == NULL || b == NULL || x == NULL || history == NULL || info == NULL)
    {
        printf("Error: pointers must be valid!\n");
        return SOLVER_ERROR;
    }
    if (!(A->n == A->m) || A->m <= 0)
    {
        printf("Error: A must be a square matrix!\n");
        return SOLVER_ERROR;
    }
    if (tol <= 0.0 || !isfinite(tol))
    {
        printf("Error: tol must be positive and finite!\n");
        return SOLVER_ERROR;
    }
    if (max_iter < 0)
    {
        printf("Error: max iter must be positive!\n");
        return SOLVER_ERROR;
    }

    int m = A->m;

    // Inicialização das informações da execução
    info->iterations    = 0;
    info->matvecs       = 0;
    info->true_residual = NAN;
    info->full_iterations = 0;
    info->residual_restarts = 0;
    info->matvec_seconds = 0.0;

    // Alocando vetors auxiliares
    real *r, *d, *q;

    r = calloc(m, sizeof(real));
    d = calloc(m, sizeof(real));
    q = calloc(m, sizeof(real));

    if (r == NULL || d == NULL || q == NULL)
    {
        free(r);
        free(d);
        free(q);

        fprintf(stderr, "Error allocating auxiliary vectors!\n");

        return SOLVER_ERROR;
    }

    real norm_b = vector_norm2(m, b);

    if (norm_b == 0.0)
    {
        norm_b = 1.0;
    }

    // Calculando o resíduo inicial
    timed_matvec(A, x, q, info);

    vector_copy(m, b, r);
    vector_axpy(m, q, r, -1);

    // Inicializando a direção da busca
    vector_copy(m, r, d);

    // Calcula o produto interno inicial
    real rho = vector_dot(m, r, r);

    // Armazena o resíduo da iteração zero
    history[0] = sqrt(rho) / norm_b;

    SolverStatus status = SOLVER_MAX_ITER;

    // Denominador do comprimento do passo
    real denominator;

    // Coeficiente de conjugação
    real beta;

    real lambda;
    real rho_new;

    while (info->iterations < max_iter)
    {
        // Verificando a convergência
        if (history[info->iterations] < tol)
        {
            status = SOLVER_CONVERGED;
            break;
        }

        timed_matvec(A, d, q, info);

        denominator = vector_dot(m, d, q);

        if (denominator <= 0 || !isfinite(denominator))
        {
            status = SOLVER_BREAKDOWN;
            break;
        }

        lambda = rho / denominator;

        if (!isfinite(lambda))
        {
            status = SOLVER_BREAKDOWN;
            break;
        }

        // Atualizando a solucao
        vector_axpy(m, d, x, lambda);

        // Atualizando o resíduo
        vector_axpy(m, q, r, -lambda);

        rho_new = vector_dot(m, r, r);

        info->iterations += 1;

        history[info->iterations] = sqrt(rho_new) / norm_b;

        if (history[info->iterations] < tol)
        {
            status = SOLVER_CONVERGED;
            break;
        }

        beta = rho_new / rho;

        // Atualizando a direção de busca
        vector_scale(m, d, beta);
        vector_axpy(m, r, d, 1);

        rho = rho_new;
    }

    if (status == SOLVER_MAX_ITER && history[info->iterations] < tol)
    {
        status = SOLVER_CONVERGED;
    }

    // Calcula o resíduo verdadeiro ao final
    timed_matvec(A, x, q, info);

    vector_copy(m, b, r);
    vector_axpy(m, q, r, -1);

    info->true_residual = vector_norm2(m, r) / norm_b;

    // liberando a memoria auxiliar
    free(r);
    free(d);
    free(q);

    return status;
}

SolverStatus pcg(const CSR *A, const real *b, real *x, real tol, int max_iter, const real *inv_diag, real *history, SolverInfo *info)
{
    /*
     * Verifica os parâmetros de entrada
     *      A deve ser quadrada e possuir dimensão positiva
     *      tol deve ser positiva e finita
     *      max_iter deve ser não negativo
     *      Os ponteiros devem ser válidos
    */

    if (A == NULL || b == NULL || x == NULL || history == NULL || info == NULL)
    {
        printf("Error: pointers must be valid!\n");
        return SOLVER_ERROR;
    }
    if (!(A->n == A->m) || A->m <= 0)
    {
        printf("Error: A must be a square matrix with positive dimension!\n");
        return SOLVER_ERROR;
    }
    if (tol <= 0.0 || !isfinite(tol))
    {
        printf("Error: tol must be positive and finite!\n");
        return SOLVER_ERROR;
    }
    if (max_iter < 0)
    {
        printf("Error: max iter must be non-negative!\n");
        return SOLVER_ERROR;
    }

    int m = A->m;

    // Inicialização das informações da execução
    info->iterations    = 0;
    info->matvecs       = 0;
    info->true_residual = NAN;
    info->full_iterations = 0;
    info->residual_restarts = 0;
    info->matvec_seconds = 0.0;

    // Verificando validade do pre-condicionador
    if (inv_diag != NULL)
    {
        for (int i = 0; i < m; ++i)
        {
            if (inv_diag[i] <= 0 || !isfinite(inv_diag[i]))
            {
                printf("Error: incompatible value in preconditioner!\n");
                return SOLVER_ERROR;
            }
        }
    }

    // Alocando vetores auxiliares
    real *r, *d, *q, *z;

    r = calloc(m, sizeof(real));
    d = calloc(m, sizeof(real));
    q = calloc(m, sizeof(real));
    z = calloc(m, sizeof(real));

    if (r == NULL || d == NULL || q == NULL || z == NULL)
    {
        free(r);
        free(d);
        free(q);
        free(z);

        fprintf(stderr, "Error allocating auxiliary vectors!\n");

        return SOLVER_ERROR;
    }

    real norm_b = vector_norm2(m, b);

    // Verificando se a norma do lado direito é finita
    if (!isfinite(norm_b))
    {
        free(r);
        free(d);
        free(q);
        free(z);

        history[0] = NAN;

        return SOLVER_BREAKDOWN;
    }

    // Tratamento de sistemas homogêneos
    if (norm_b == 0.0)
    {
        norm_b = 1.0;
    }

    // Calculando o resíduo inicial
    timed_matvec(A, x, q, info);

    vector_copy(m, b, r);
    vector_axpy(m, q, r, -1);

    // Armazena o resíduo da iteração zero
    history[0] = vector_norm2(m, r) / norm_b;

    SolverStatus status = SOLVER_MAX_ITER;

    // Produtos internos pré-condicionados
    real rho = 0.0;
    real rho_new;

    // Denominador do comprimento do passo
    real denominator;

    // Coeficiente de conjugação
    real beta;

    // Comprimento do passo
    real lambda;

    // Verificando a validade do resíduo inicial
    if (!isfinite(history[0]))
    {
        status = SOLVER_BREAKDOWN;
    }

    // Verificando a convergência inicial
    else if (history[0] < tol)
    {
        status = SOLVER_CONVERGED;
    }

    // Inicialização do PCG caso seja necessário iterar
    else if (max_iter > 0)
    {
        // Aplicando o pré-condicionador ao resíduo inicial
        if (inv_diag == NULL)
        {
            vector_copy(m, r, z);
        }
        else
        {
            jacobi_apply(m, inv_diag, r, z);
        }

        // Inicializando a direção da busca
        vector_copy(m, z, d);

        // Produto interno pré-condicionado
        rho = vector_dot(m, r, z);
    }

    while (status == SOLVER_MAX_ITER && info->iterations < max_iter)
    {
        // Para M SPD e r não nulo rho deve ser estritamente positivo
        if (rho <= 0.0 || !isfinite(rho))
        {
            printf("Error: invalid preconditioned inner product!\n");

            status = SOLVER_BREAKDOWN;
            break;
        }

        timed_matvec(A, d, q, info);

        denominator = vector_dot(m, d, q);

        if (denominator <= 0.0 || !isfinite(denominator))
        {
            status = SOLVER_BREAKDOWN;
            break;
        }

        lambda = rho / denominator;

        if (!isfinite(lambda))
        {
            status = SOLVER_BREAKDOWN;
            break;
        }

        // Atualizando a solucao
        vector_axpy(m, d, x, lambda);

        // Atualizando o resíduo
        vector_axpy(m, q, r, -lambda);

        info->iterations += 1;

        // Armazenando a norma euclidiana do resíduo relativo
        history[info->iterations] = vector_norm2(m, r) / norm_b;

        // Verificando a validade do resíduo
        if (!isfinite(history[info->iterations]))
        {
            status = SOLVER_BREAKDOWN;
            break;
        }

        // Verificando a convergência
        if (history[info->iterations] < tol)
        {
            status = SOLVER_CONVERGED;
            break;
        }

        // Evitando calcular uma nova direção desnecessariamente
        if (info->iterations == max_iter)
        {
            break;
        }

        // Aplicando novamente o pré-condicionador
        if (inv_diag == NULL)
        {
            vector_copy(m, r, z);
        }
        else
        {
            jacobi_apply(m, inv_diag, r, z);
        }

        // Calculando o novo produto interno pré-condicionado
        rho_new = vector_dot(m, r, z);

        if (rho_new <= 0.0 || !isfinite(rho_new))
        {
            status = SOLVER_BREAKDOWN;
            break;
        }

        beta = rho_new / rho;

        if (!isfinite(beta))
        {
            status = SOLVER_BREAKDOWN;
            break;
        }

        // Atualizando a direção de busca
        vector_scale(m, d, beta);
        vector_axpy(m, z, d, 1.0);

        rho = rho_new;
    }

    if (status == SOLVER_MAX_ITER && history[info->iterations] < tol)
    {
        status = SOLVER_CONVERGED;
    }

    // Calcula o resíduo verdadeiro ao final
    timed_matvec(A, x, q, info);

    vector_copy(m, b, r);
    vector_axpy(m, q, r, -1);

    info->true_residual = vector_norm2(m, r) / norm_b;

    // Verificando a validade do resíduo verdadeiro
    if (!isfinite(info->true_residual))
    {
        status = SOLVER_BREAKDOWN;
    }

    // liberando a memoria auxiliar
    free(r);
    free(d);
    free(q);
    free(z);

    return status;
}
SolverStatus bicgstab(const CSR *A, const real *b, real *x, real tol, int max_iter, const real *inv_diag, real *history, SolverInfo *info)
{
    /*
     * Verifica os parâmetros de entrada
     *      A deve ser quadrada e possuir dimensão positiva
     *      tol deve ser positiva e finita
     *      max_iter deve ser não negativo
     *      Os ponteiros devem ser válidos
    */

    if (A == NULL || b == NULL || x == NULL || history == NULL || info == NULL)
    {
        printf("Error: pointers must be valid!\n");
        return SOLVER_ERROR;
    }
    if (!(A->n == A->m) || A->m <= 0)
    {
        printf("Error: A must be a square matrix!\n");
        return SOLVER_ERROR;
    }
    if (tol <= 0.0 || !isfinite(tol))
    {
        printf("Error: tol must be positive and finite!\n");
        return SOLVER_ERROR;
    }
    if (max_iter < 0)
    {
        printf("Error: max iter must be non-negative!\n");
        return SOLVER_ERROR;
    }

    int m = A->m;

    // Inicialização das informações da execução
    info->iterations    = 0;
    info->matvecs       = 0;
    info->true_residual = NAN;
    info->full_iterations = 0;
    info->residual_restarts = 0;
    info->matvec_seconds = 0.0;

    // Verificando validade do pre-condicionador
    if (inv_diag != NULL)
    {
        for (int i = 0; i < m; ++i)
        {
            if (inv_diag[i] == 0.0 || !isfinite(inv_diag[i]))
            {
                printf("Error: incompatible value in preconditioner!\n");
                return SOLVER_ERROR;
            }
        }
    }

    // Alocando vetores auxiliares
    real *r, *r_hat, *p, *p_hat, *v, *s, *s_hat, *t;

    r     = calloc(m, sizeof(real));
    r_hat = calloc(m, sizeof(real));
    p     = calloc(m, sizeof(real));
    p_hat = calloc(m, sizeof(real));
    v     = calloc(m, sizeof(real));
    s     = calloc(m, sizeof(real));
    s_hat = calloc(m, sizeof(real));
    t     = calloc(m, sizeof(real));

    if (r == NULL || r_hat == NULL || p == NULL || p_hat == NULL || v == NULL || s == NULL || s_hat == NULL || t == NULL)
    {
        free(r);
        free(r_hat);
        free(p);
        free(p_hat);
        free(v);
        free(s);
        free(s_hat);
        free(t);

        fprintf(stderr, "Error allocating auxiliary vectors!\n");

        return SOLVER_ERROR;
    }

    real norm_b = vector_norm2(m, b);

    // Verificando se a norma do lado direito é finita
    if (!isfinite(norm_b))
    {
        free(r);
        free(r_hat);
        free(p);
        free(p_hat);
        free(v);
        free(s);
        free(s_hat);
        free(t);

        history[0] = NAN;

        return SOLVER_BREAKDOWN;
    }

    // Tratamento de sistemas homogêneos
    if (norm_b == 0.0)
    {
        norm_b = 1.0;
    }

    // Calculando o resíduo inicial
    timed_matvec(A, x, v, info);

    vector_copy(m, b, r);
    vector_axpy(m, v, r, -1);

    history[0] = vector_norm2(m, r) / norm_b;

    // Inicializando o "resíduo sombra"
    vector_copy(m, r, r_hat);

    // Variáveis escalares
    real rho, beta, rho_old, alpha, omega, denominator, residual_s;

    rho_old = alpha = omega = 1;

    // A primeira direcao apos cada reinicializacao e p = r.
    int first_iteration = 1;
    int verified_current = 0;

    SolverStatus status;

    status = SOLVER_MAX_ITER;

    if (!isfinite(history[0]))
    {
        // Verificando a validade do resíduo inicial
        status = SOLVER_BREAKDOWN;
    }
    else if (history[0] < tol)
    {
        // Verificando a convergência inicial
        status = SOLVER_CONVERGED;
    }

    // Verificando se é necessário iniciar as iterações
    if (status == SOLVER_MAX_ITER && max_iter > 0)
    {
        // Mensagem para o João de amanhã: cara, fazia um tempo que eu nao usava do...while. Como o algoritmo tava com cara disso, resolvi matar a saudade
        do
        {
            rho = vector_dot(m, r_hat, r);

            // Verificando breakdown de rho
            if (rho == 0.0 || !isfinite(rho))
            {
                status = SOLVER_BREAKDOWN;
                break;
            }

            if (first_iteration)
            {
                vector_copy(m, r, p);
                first_iteration = 0;
            }
            else
            {
                beta = (rho / rho_old) * (alpha / omega);

                // Verificando se beta é finito
                if (!isfinite(beta))
                {
                    status = SOLVER_BREAKDOWN;
                    break;
                }

                vector_axpy(m, v, p, -omega);
                vector_scale(m, p, beta);
                vector_axpy(m, r, p, 1);
            }

            // Aplicando o pre-condicionador à direção de busca
            if (inv_diag == NULL)
            {
                vector_copy(m, p, p_hat);
            }
            else
            {
                jacobi_apply(m, inv_diag, p, p_hat);
            }

            // Primeiro produto matriz-vetor da iteração
            timed_matvec(A, p_hat, v, info);

            denominator = vector_dot(m, r_hat, v);

            // Verificando breakdown do denominador de alpha
            if (denominator == 0.0 || !isfinite(denominator))
            {
                status = SOLVER_BREAKDOWN;
                break;
            }

            alpha = rho / denominator;

            // Verificando validade de alpha
            if (alpha == 0.0 || !isfinite(alpha))
            {
                status = SOLVER_BREAKDOWN;
                break;
            }

            // Calculando o resíduo intermediário
            vector_copy(m, r, s);
            vector_axpy(m, v, s, -alpha);

            residual_s = vector_norm2(m, s) / norm_b;

            // Verificando validade do resíduo intermediário
            if (!isfinite(residual_s))
            {
                status = SOLVER_BREAKDOWN;
                break;
            }

            // Verificando convergência intermediária
            if (residual_s < tol)
            {
                // Atualizacao parcial: somente o primeiro matvec.
                vector_axpy(m, p_hat, x, alpha);
                vector_copy(m, s, r);
            }
            else
            {
                // Aplicando o pre-condicionador ao resíduo intermediário
                if (inv_diag == NULL)
                {
                    vector_copy(m, s, s_hat);
                }
                else
                {
                    jacobi_apply(m, inv_diag, s, s_hat);
                }

                // Segundo produto matriz-vetor da iteração
                timed_matvec(A, s_hat, t, info);

                denominator = vector_dot(m, t, t);

                // Verificando breakdown do denominador de omega
                if (denominator <= 0.0 || !isfinite(denominator))
                {
                    status = SOLVER_BREAKDOWN;
                    break;
                }

                omega = vector_dot(m, t, s) / denominator;

                // Verificando breakdown de omega
                if (omega == 0.0 || !isfinite(omega))
                {
                    status = SOLVER_BREAKDOWN;
                    break;
                }

                // Atualizando a solucao
                vector_axpy(m, p_hat, x, alpha);
                vector_axpy(m, s_hat, x, omega);

                // Atualizando o resíduo
                vector_copy(m, s, r);
                vector_axpy(m, t, r, -omega);

                // Contando somente os ciclos com os dois matvecs do metodo.
                info->full_iterations += 1;
            }

            verified_current = 0;
            info->iterations += 1;

            // Armazenando o resíduo relativo recursivo
            history[info->iterations] = vector_norm2(m, r) / norm_b;

            if (!isfinite(history[info->iterations]))
            {
                status = SOLVER_BREAKDOWN;
                break;
            }

            // A convergencia recursiva precisa ser confirmada com b - A*x.
            if (history[info->iterations] < tol)
            {
                timed_matvec(A, x, t, info);

                vector_copy(m, b, r);
                vector_axpy(m, t, r, -1.0);

                info->true_residual = vector_norm2(m, r) / norm_b;
                history[info->iterations] = info->true_residual;
                verified_current = 1;

                if (!isfinite(info->true_residual))
                {
                    status = SOLVER_BREAKDOWN;
                    break;
                }

                if (info->true_residual < tol)
                {
                    status = SOLVER_CONVERGED;
                    break;
                }

                // O residuo recursivo perdeu precisao. Reiniciando o BiCGSTAB
                // com a aproximacao atual, sem zerar x ou o contador global.
                if (info->iterations < max_iter)
                {
                    vector_copy(m, r, r_hat);
                    rho_old = alpha = omega = 1.0;
                    first_iteration = 1;
                    info->residual_restarts += 1;
                    continue;
                }

                break;
            }

            // Armazenando rho para a próxima iteração
            rho_old = rho;

        } while (status == SOLVER_MAX_ITER && info->iterations < max_iter);
    }

    // Reutilizando o residuo verdadeiro se x ainda nao foi alterado.
    if (!verified_current)
    {
        timed_matvec(A, x, v, info);

        vector_copy(m, b, r);
        vector_axpy(m, v, r, -1.0);

        info->true_residual = vector_norm2(m, r) / norm_b;
    }

    // Garantindo que o status final seja consistente com o residuo verdadeiro.
    if (!isfinite(info->true_residual))
    {
        status = SOLVER_BREAKDOWN;
    }
    else if (status != SOLVER_BREAKDOWN && info->true_residual < tol)
    {
        status = SOLVER_CONVERGED;
    }
    else if (status == SOLVER_CONVERGED)
    {
        status = SOLVER_MAX_ITER;
    }

    history[info->iterations] = info->true_residual;

    // liberando a memoria auxiliar
    free(r);
    free(r_hat);
    free(p);
    free(p_hat);
    free(v);
    free(s);
    free(s_hat);
    free(t);

    return status;
}

static real gmres_arnoldi_mgs(size_t m, size_t j, real *V, real *w, real *h)
{
    // Ortogonalizando w em relação aos vetores da base
    for (size_t i = 0; i <= j; ++i)
    {
        const real *vi = V + i * m;

        // Calculando o coeficiente de projeção
        h[i] = vector_dot(m, vi, w);

        if (!isfinite(h[i]))
        {
            return NAN;
        }

        // Removendo a componente de w na direção de vi
        vector_axpy(m, vi, w, -h[i]);
    }

    // Reortogonalizacao: segunda passagem de Gram-Schmidt modificado.
    // As novas projecoes devem ser somadas aos coeficientes de Hessenberg.
    for (size_t i = 0; i <= j; ++i)
    {
        const real *vi = V + i * m;
        real correction = vector_dot(m, vi, w);

        if (!isfinite(correction))
        {
            return NAN;
        }

        h[i] += correction;

        if (!isfinite(h[i]))
        {
            return NAN;
        }

        vector_axpy(m, vi, w, -correction);
    }

    // Calculando a norma do vetor ortogonalizado
    h[j + 1] = vector_norm2(m, w);

    if (!isfinite(h[j + 1]))
    {
        return NAN;
    }

    // Verificando se existe uma nova direção para a base
    if (h[j + 1] > 0.0)
    {
        real inv_norm = 1.0 / h[j + 1];

        if (!isfinite(inv_norm))
        {
            return NAN;
        }

        real *v_next = V + (j + 1) * m;

        // Copiando e normalizando o novo vetor da base
        vector_copy(m, w, v_next);
        vector_scale(m, v_next, inv_norm);
    }

    return h[j + 1];
}

static real gmres_givens(real a, real b, real *c, real *s)
{
    // Calculando a norma euclidiana das duas componentes
    real radius = hypot(a, b);

    // Verificando a validade da rotação
    if (radius == 0.0 || !isfinite(radius))
    {
        return radius;
    }

    // Calculando o cosseno e o seno da rotação
    *c = a / radius;
    *s = b / radius;

    return radius;
}

static void gmres_apply_givens(real c, real s, real *a, real *b)
{
    // Aplicando a rotação de Givens
    real temp = c * (*a) + s * (*b);

    *b = -s * (*a) + c * (*b);
    *a = temp;
}

static int gmres_back_substitution(size_t k, size_t ld, const real *H, const real *g, real *y)
{
    // Resolvendo o sistema triangular superior
    for (size_t ii = k; ii > 0; --ii)
    {
        size_t i = ii - 1;

        real sum = g[i];

        // Calculando a contribuição das incógnitas já conhecidas
        for (size_t j = i + 1; j < k; ++j)
        {
            sum -= H[j * ld + i] * y[j];
        }

        real diagonal = H[i * ld + i];

        // Verificando a validade do elemento da diagonal
        if (diagonal == 0.0 || !isfinite(diagonal))
        {
            return 1;
        }

        // Calculando a incógnita atual
        y[i] = sum / diagonal;

        if (!isfinite(y[i]))
        {
            return 1;
        }
    }

    return 0;
}

SolverStatus gmres(const CSR *A, const real *b, real *x, real tol, int max_iter, int restart, const real *inv_diag, real *history, SolverInfo *info)
{
    /*
     * Verifica os parâmetros de entrada
     *      A deve ser quadrada e possuir dimensão positiva
     *      tol deve ser positiva e finita
     *      max_iter deve ser não negativo
     *      restart deve ser positivo
     *      Os ponteiros devem ser válidos
    */

    if (A == NULL || b == NULL || x == NULL || history == NULL || info == NULL)
    {
        printf("Error: pointers must be valid!\n");
        return SOLVER_ERROR;
    }
    if (!(A->n == A->m) || A->m <= 0)
    {
        printf("Error: A must be a square matrix!\n");
        return SOLVER_ERROR;
    }
    if (tol <= 0.0 || !isfinite(tol))
    {
        printf("Error: tol must be positive and finite!\n");
        return SOLVER_ERROR;
    }
    if (max_iter < 0 || restart <= 0)
    {
        printf("Error: invalid iteration or restart limit!\n");
        return SOLVER_ERROR;
    }

    size_t m   = (size_t)A->m;
    size_t ell = (size_t)restart;

    // Limitando a dimensão do espaço de Krylov
    if (ell > m)
    {
        ell = m;
    }

    if (max_iter > 0 && ell > (size_t)max_iter)
    {
        ell = (size_t)max_iter;
    }

    if (max_iter == 0)
    {
        ell = 1;
    }

    // Leading dimension da matriz de Hessenberg
    size_t ld = ell + 1;

    // Inicialização das informações da execução
    info->iterations    = 0;
    info->matvecs       = 0;
    info->true_residual = NAN;
    info->full_iterations = 0;
    info->residual_restarts = 0;
    info->matvec_seconds = 0.0;

    // Verificando validade do pre-condicionador
    if (inv_diag != NULL)
    {
        for (size_t i = 0; i < m; ++i)
        {
            if (inv_diag[i] == 0.0 || !isfinite(inv_diag[i]))
            {
                printf("Error: incompatible value in preconditioner!\n");
                return SOLVER_ERROR;
            }
        }
    }

    real norm_b = vector_norm2(m, b);

    // Verificando se a norma do lado direito é finita
    if (!isfinite(norm_b))
    {
        history[0] = NAN;

        return SOLVER_BREAKDOWN;
    }

    // Tratamento de sistemas homogêneos
    if (norm_b == 0.0)
    {
        norm_b = 1.0;
    }

    // Verificando possível overflow no tamanho das alocações
    if (ld > SIZE_MAX / sizeof(real) / m || ld > SIZE_MAX / sizeof(real) / ell)
    {
        fprintf(stderr, "Error: invalid allocation size!\n");

        return SOLVER_ERROR;
    }

    /*
     * Alocando as matrizes e os vetores auxiliares
     *      V: base ortonormal do espaço de Krylov
     *      H: matriz de Hessenberg
     *      r: resíduo
     *      w: vetor auxiliar do processo de Arnoldi
     *      z: vetor pre-condicionado
     *      c: cossenos das rotações de Givens
     *      s: senos das rotações de Givens
     *      g: lado direito do problema de mínimos quadrados
     *      y: solução do problema de mínimos quadrados
     *
     * As matrizes V e H são armazenadas por colunas
    */

    real *V, *H, *r, *w, *z, *c, *s, *g, *y;

    V = calloc(ld * m, sizeof(real));
    H = calloc(ld * ell, sizeof(real));

    r = calloc(m, sizeof(real));
    w = calloc(m, sizeof(real));
    z = calloc(m, sizeof(real));

    c = calloc(ell, sizeof(real));
    s = calloc(ell, sizeof(real));
    g = calloc(ld, sizeof(real));
    y = calloc(ell, sizeof(real));

    if (V == NULL || H == NULL || r == NULL || w == NULL || z == NULL || c == NULL || s == NULL || g == NULL || y == NULL)
    {
        free(V);
        free(H);
        free(r);
        free(w);
        free(z);
        free(c);
        free(s);
        free(g);
        free(y);

        fprintf(stderr, "Error allocating auxiliary vectors!\n");

        return SOLVER_ERROR;
    }

    // Calculando o resíduo inicial
    timed_matvec(A, x, w, info);

    vector_copy(m, b, r);
    vector_axpy(m, w, r, -1);

    // Calculando a norma do resíduo inicial
    real beta = vector_norm2(m, r);

    // Armazenando o resíduo da iteração zero
    history[0] = beta / norm_b;

    SolverStatus status;

    status = SOLVER_MAX_ITER;

    if (!isfinite(history[0]))
    {
        // Verificando a validade do resíduo inicial
        status = SOLVER_BREAKDOWN;
    }
    else if (history[0] < tol)
    {
        // Verificando a convergência inicial
        status = SOLVER_CONVERGED;
    }

    // Indica se a solução já foi atualizada em algum ciclo
    int updated = 0;

    /*
     * Laço externo: ciclos de reinicialização do GMRES
     * A cada ciclo é construída uma nova base de Krylov
    */

    while (status == SOLVER_MAX_ITER && info->iterations < max_iter)
    {
        // Verificando a validade da norma do resíduo
        if (beta <= 0.0 || !isfinite(beta) || !isfinite(1.0 / beta))
        {
            status = SOLVER_BREAKDOWN;
            break;
        }

        // Inicializando o primeiro vetor da base de Krylov
        // v_0 = r / beta
        vector_copy(m, r, V);
        vector_scale(m, V, 1.0 / beta);

        // Inicializando o lado direito do problema de mínimos quadrados
        // g = beta * e_1
        vector_fill(ld, g, 0.0);
        g[0] = beta;

        // Número de direções construídas no ciclo atual
        size_t k = 0;

        // Indica possível happy breakdown no processo de Arnoldi
        int happy_breakdown = 0;

        /*
         * Laço interno: processo de Arnoldi
         *      Construção da base ortonormal
         *      Construção da matriz de Hessenberg
         *      Aplicação das rotações de Givens
         *      Verificação da convergência
        */

        for (size_t j = 0; j < ell && info->iterations < max_iter; ++j)
        {
            // Acessando o vetor atual da base de Krylov
            const real *vj = V + j * m;

            // Acessando a coluna atual da matriz de Hessenberg
            real *h = H + j * ld;

            // Aplicando o pre-condicionador à direita
            // z = M^(-1) * v_j
            if (inv_diag == NULL)
            {
                vector_copy(m, vj, z);
            }
            else
            {
                jacobi_apply(m, inv_diag, vj, z);
            }

            // Calculando o produto matriz-vetor
            // w = A * z
            timed_matvec(A, z, w, info);

            // Processo de Arnoldi com Gram-Schmidt modificado
            real h_next = gmres_arnoldi_mgs(m, j, V, w, h);

            // Verificando a validade do processo de Arnoldi
            if (!isfinite(h_next))
            {
                status = SOLVER_BREAKDOWN;
                break;
            }

            // Aplicando as rotações de Givens anteriores
            // à coluna atual da matriz de Hessenberg
            for (size_t i = 0; i < j; ++i)
            {
                gmres_apply_givens(c[i], s[i], &h[i], &h[i + 1]);
            }

            // Calculando a nova rotação de Givens
            real radius = gmres_givens(h[j], h[j + 1], &c[j], &s[j]);

            // Verificando breakdown na construção da rotação
            if (radius == 0.0 || !isfinite(radius))
            {
                status = SOLVER_BREAKDOWN;
                break;
            }

            // Aplicando a nova rotação à matriz de Hessenberg
            // Eliminando o elemento da subdiagonal
            h[j]     = radius;
            h[j + 1] = 0.0;

            // Aplicando a nova rotação ao lado direito
            gmres_apply_givens(c[j], s[j], &g[j], &g[j + 1]);

            /*
             * Após as rotações de Givens, o módulo de g[j + 1]
             * fornece uma estimativa da norma do resíduo
             * sem a necessidade de outro produto matriz-vetor
            */

            real residual = fabs(g[j + 1]) / norm_b;

            // Verificando a validade do resíduo
            if (!isfinite(residual) || !isfinite(g[j]))
            {
                status = SOLVER_BREAKDOWN;
                break;
            }

            // Atualizando o número de direções do ciclo
            k = j + 1;

            // Atualizando o número total de iterações
            info->iterations += 1;

            // Armazenando o resíduo relativo
            history[info->iterations] = residual;

            // Verificando possível happy breakdown
            happy_breakdown = (h_next == 0.0);

            // Verificando a convergência ou a impossibilidade
            // de construir uma nova direção de Krylov
            if (residual < tol || happy_breakdown)
            {
                break;
            }
        }

        // Verificando se foi possível construir alguma direção
        if (k == 0)
        {
            break;
        }

        /*
         * Finalização do ciclo atual
         *      Resolvendo o problema de mínimos quadrados
         *      Atualizando a solução
         *      Calculando o resíduo para o próximo ciclo
        */

        // Resolvendo o sistema triangular superior
        // R * y = g
        if (gmres_back_substitution(k, ld, H, g, y) != 0)
        {
            status = SOLVER_BREAKDOWN;
            break;
        }

        // Calculando a combinação linear dos vetores da base
        // w = V * y
        vector_fill(m, w, 0.0);

        for (size_t j = 0; j < k; ++j)
        {
            vector_axpy(m, V + j * m, w, y[j]);
        }

        // Aplicando o pre-condicionador à correção da solução
        // z = M^(-1) * V * y
        if (inv_diag == NULL)
        {
            vector_copy(m, w, z);
        }
        else
        {
            jacobi_apply(m, inv_diag, w, z);
        }

        // Verificando se a atualização da solução é válida
        int valid_update = 1;

        for (size_t i = 0; i < m; ++i)
        {
            if (!isfinite(x[i] + z[i]))
            {
                valid_update = 0;
                break;
            }
        }

        if (!valid_update)
        {
            status = SOLVER_BREAKDOWN;
            break;
        }

        // Atualizando a solução
        // x = x + M^(-1) * V * y
        vector_axpy(m, z, x, 1.0);

        // Calculando o resíduo verdadeiro ao final do ciclo
        timed_matvec(A, x, w, info);

        vector_copy(m, b, r);
        vector_axpy(m, w, r, -1);

        // Atualizando a norma do resíduo
        beta = vector_norm2(m, r);

        info->true_residual = beta / norm_b;

        // Substituindo a estimativa pelo resíduo verdadeiro
        // ao final do ciclo
        history[info->iterations] = info->true_residual;

        updated = 1;

        // Verificando a validade do resíduo verdadeiro
        if (!isfinite(info->true_residual))
        {
            status = SOLVER_BREAKDOWN;
        }
        else if (status == SOLVER_MAX_ITER)
        {
            // Verificando a convergência
            if (info->true_residual < tol)
            {
                status = SOLVER_CONVERGED;
            }
            else if (happy_breakdown)
            {
                // Arnoldi não produziu uma nova direção,
                // mas a solução ainda não convergiu
                status = SOLVER_BREAKDOWN;
            }
        }

        /*
         * Caso o método ainda não tenha convergido,
         * o próximo ciclo utilizará o resíduo recém-calculado
         * para construir uma nova base de Krylov
        */
    }

    /*
     * O resíduo verdadeiro já foi calculado ao final
     * do último ciclo que atualizou a solução.
     *
     * Caso nenhum ciclo tenha atualizado a solução,
     * calculamos o resíduo verdadeiro aqui.
    */

    if (!updated)
    {
        timed_matvec(A, x, w, info);

        vector_copy(m, b, r);
        vector_axpy(m, w, r, -1);

        info->true_residual = vector_norm2(m, r) / norm_b;
    }

    // Verificando a validade do resíduo verdadeiro
    if (!isfinite(info->true_residual))
    {
        status = SOLVER_BREAKDOWN;
    }

    // liberando a memoria auxiliar
    free(V);
    free(H);
    free(r);
    free(w);
    free(z);
    free(c);
    free(s);
    free(g);
    free(y);

    return status;
}
