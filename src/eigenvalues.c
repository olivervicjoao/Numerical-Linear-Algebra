#include "../include/eigenvalues.h"
#include "../include/solvers.h"
#include "../include/lapack_wrapper.h"
#include <float.h>
#include <limits.h>

static void eigen_info_init(EigenInfo *info)
{
    *info = (EigenInfo){0};
    info->true_residual = NAN;
    info->inner_residual = NAN;
}

static int eigen_valid(const CSR *A, const real *x, real tol, int max_iter)
{
    if (A == NULL || x == NULL || A->m <= 0 || A->m != A->n ||
        !isfinite(tol) || tol <= 0.0 || max_iter <= 0)
    {
        fprintf(stderr, "Error: invalid eigenvalue parameters!\n");
        return 0;
    }
    // CSR valido e simetria sao de responsabilidade do caller.
    return 1;
}

static int normalize(size_t n, real *x)
{
    real norm_x = vector_norm2(n, x);

    if (!isfinite(norm_x) || norm_x <= 0.0 || !isfinite(1.0 / norm_x))
    {
        return 0;
    }
    vector_scale(n, x, 1.0 / norm_x);
    return 1;
}

static real relative_residual(real norm_r, real theta)
{
    if (!isfinite(norm_r) || !isfinite(theta))
    {
        return NAN;
    }
    // O criterio relativo nao esta definido para theta = 0.
    return theta == 0.0 ? (norm_r == 0.0 ? 0.0 : INFINITY) : norm_r / fabs(theta);
}

// Calcula o quociente de Rayleigh e o residuo para o mesmo vetor x.
static real evaluate_pair(const CSR *A, const real *x, real *y, real *r, real *theta, EigenInfo *info)
{
    size_t n = (size_t)A->n;

    csr_matvec(A, x, y);
    info->matvecs += 1;

    *theta = vector_dot(n, x, y);
    vector_copy(n, y, r);
    vector_axpy(n, x, r, -(*theta));

    return relative_residual(vector_norm2(n, r), *theta);
}

EigenStatus power(const CSR *A, real *x, real *theta, real tol, int max_iter, real *history, EigenInfo *info)
{
    if (info == NULL || theta == NULL)
    {
        return EIGEN_ERROR;
    }
    eigen_info_init(info);
    *theta = NAN;

    if (!eigen_valid(A, x, tol, max_iter))
    {
        return EIGEN_ERROR;
    }

    size_t n = (size_t)A->n;
    real *y = calloc(n, sizeof(real));
    real *r = calloc(n, sizeof(real));

    if (y == NULL || r == NULL || !normalize(n, x))
    {
        free(y);
        free(r);
        fprintf(stderr, "Error: invalid vector or allocation failure!\n");
        return EIGEN_ERROR;
    }

    EigenStatus status = EIGEN_MAX_ITER;

    for (int k = 0; k < max_iter; ++k)
    {
        // y = A*x; theta = x^T*y; r = y - theta*x
        real residual = evaluate_pair(A, x, y, r, theta, info);
        info->iterations += 1;
        info->true_residual = residual;
        info->returned_pairs = isfinite(*theta) && !isnan(residual) ? 1 : 0;

        if (history != NULL)
        {
            history[k] = residual;
        }
        if (isnan(residual))
        {
            status = EIGEN_BREAKDOWN;
            break;
        }
        if (residual < tol)
        {
            info->converged_pairs = 1;
            status = EIGEN_CONVERGED;
            break;
        }
        if (k + 1 == max_iter)
        {
            break;
        }
        // Normalizo y antes de copiar para preservar o autopar se houver falha.
        if (!normalize(n, y))
        {
            status = EIGEN_BREAKDOWN;
            break;
        }
        vector_copy(n, y, x);
    }

    free(y);
    free(r);

    return status;
}

// Montando B = A - sigma*I. Inclui diagonais ausentes sem desordenar as colunas.
static CSR *shifted_matrix(const CSR *A, real sigma)
{
    int extra = 0;
    for (int i = 0; i < A->n; ++i)
    {
        int found = 0;
        for (int k = A->rowptr[i]; k < A->rowptr[i + 1]; ++k)
        {
            if (A->colind[k] == i)
            {
                found = 1;
                break;
            }
        }
        if (!found && sigma != 0.0)
        {
            extra += 1;
        }
    }
    if (extra > INT_MAX - A->nnz)
    {
        return NULL;
    }
    CSR *B = csr_alloc(A->n, A->n, A->nnz + extra);
    if (B == NULL)
    {
        return NULL;
    }
    int p = 0;
    for (int i = 0; i < A->n; ++i)
    {
        B->rowptr[i] = p;
        int inserted = 0;
        for (int k = A->rowptr[i]; k < A->rowptr[i + 1]; ++k)
        {
            int j = A->colind[k];
            if (!inserted && j > i && sigma != 0.0)
            {
                B->colind[p] = i;
                B->val[p++] = -sigma;
                inserted = 1;
            }
            B->colind[p] = j;
            B->val[p] = A->val[k];
            if (j == i)
            {
                B->val[p] -= sigma;
                inserted = 1;
            }
            if (!isfinite(B->val[p]))
            {
                csr_free(B);
                return NULL;
            }
            p += 1;
        }
        if (!inserted && sigma != 0.0)
        {
            B->colind[p] = i;
            B->val[p++] = -sigma;
        }
    }
    B->rowptr[A->n] = p;
    return B;
}

EigenStatus inverse_power(const CSR *A, real *x, real *theta, real sigma, real tol, int max_iter,
                          real inner_tol, int inner_max_iter, int restart, EigenInnerMethod method,
                          real *history, EigenInfo *info)
{
    if (info == NULL || theta == NULL)
    {
        return EIGEN_ERROR;
    }
    eigen_info_init(info);
    *theta = NAN;

    if (!eigen_valid(A, x, tol, max_iter) || !isfinite(sigma) ||
        !isfinite(inner_tol) || inner_tol <= 0.0 || inner_tol >= 1.0 ||
        inner_max_iter <= 0 || (method != EIGEN_INNER_CG && method != EIGEN_INNER_GMRES) ||
        (method == EIGEN_INNER_GMRES && restart <= 0))
    {
        return EIGEN_ERROR;
    }

    size_t n = (size_t)A->n;
    CSR *B = sigma != 0.0 ? shifted_matrix(A, sigma) : NULL;
    const CSR *operator = sigma == 0.0 ? A : B;
    real *y = calloc(n, sizeof(real));
    real *r = calloc(n, sizeof(real));
    real *inner_history = calloc((size_t)inner_max_iter + 1, sizeof(real));

    if (operator == NULL || y == NULL || r == NULL || inner_history == NULL || !normalize(n, x))
    {
        csr_free(B);
        free(y);
        free(r);
        free(inner_history);
        return EIGEN_ERROR;
    }

    EigenStatus status = EIGEN_MAX_ITER;

    for (int k = 0; k < max_iter; ++k)
    {
        // Avaliando o autopar na matriz ORIGINAL, nao na deslocada.
        real residual = evaluate_pair(A, x, y, r, theta, info);
        info->iterations += 1;
        info->true_residual = residual;
        info->returned_pairs = isfinite(*theta) && !isnan(residual) ? 1 : 0;
        if (history != NULL)
        {
            history[k] = residual;
        }
        if (isnan(residual))
        {
            status = EIGEN_BREAKDOWN;
            break;
        }
        if (residual < tol)
        {
            info->converged_pairs = 1;
            status = EIGEN_CONVERGED;
            break;
        }
        if (k + 1 == max_iter)
        {
            break;
        }

        // Resolvendo (A - sigma*I)*y = x com os nossos solvers.
        // O x atual permanece inalterado ate confirmar o sistema interno.
        vector_fill(n, y, 0.0);
        SolverInfo inner_info = {.true_residual = NAN};
        SolverStatus inner_status;

        if (method == EIGEN_INNER_CG)
        {
            inner_status = cg(operator, x, y, inner_tol, inner_max_iter, inner_history, &inner_info);
        }
        else
        {
            inner_status = gmres(operator, x, y, inner_tol, inner_max_iter, restart, NULL, inner_history, &inner_info);
        }
        info->inner_solves += 1;
        info->inner_iterations += inner_info.iterations;
        info->inner_matvecs += inner_info.matvecs;
        info->matvecs += inner_info.matvecs;
        info->inner_residual = inner_info.true_residual;

        // Nao confiar somente no status do GC (residuo recursivo).
        if (inner_status == SOLVER_ERROR || inner_status == SOLVER_BREAKDOWN ||
            !isfinite(inner_info.true_residual) || inner_info.true_residual >= inner_tol)
        {
            status = EIGEN_INNER_FAILED;
            break;
        }
        if (!normalize(n, y))
        {
            status = EIGEN_BREAKDOWN;
            break;
        }
        vector_copy(n, y, x);
    }

    csr_free(B);
    free(y);
    free(r);
    free(inner_history);

    return status;
}

static int ritz_index(int k, int i, EigenTarget target)
{
    return target == EIGEN_SMALLEST ? i : k - 1 - i;
}

EigenStatus lanczos(const CSR *A, const real *x0, int nev, EigenTarget target, real tol, int max_iter,
                    int check_every, EigenPair *pairs, real *vectors, real *history, EigenInfo *info)
{
    if (info == NULL)
    {
        return EIGEN_ERROR;
    }
    eigen_info_init(info);
    if (!eigen_valid(A, x0, tol, max_iter) || pairs == NULL || vectors == NULL ||
        nev <= 0 || nev > A->n || nev > max_iter || check_every <= 0 ||
        (target != EIGEN_SMALLEST && target != EIGEN_LARGEST))
    {
        return EIGEN_ERROR;
    }

    size_t n = (size_t)A->n;
    int limit = max_iter < A->n ? max_iter : A->n;
    size_t m = (size_t)limit;
    if (m > SIZE_MAX / sizeof(real) / n || m > SIZE_MAX / sizeof(real) / m)
    {
        return EIGEN_ERROR;
    }

    // V armazena toda a base. Z guarda os autovetores de T, por colunas.
    real *V = calloc(n * m, sizeof(real));
    real *alpha = calloc(m, sizeof(real));
    real *beta = calloc(m, sizeof(real));
    real *w = calloc(n, sizeof(real));
    real *r = calloc(n, sizeof(real));
    real *values = calloc(m, sizeof(real));
    real *Z = calloc(m * m, sizeof(real));

    EigenStatus status = EIGEN_ERROR;
    if (V == NULL || alpha == NULL || beta == NULL || w == NULL || r == NULL || values == NULL || Z == NULL)
    {
        goto cleanup;
    }
    for (int i = 0; i < nev; ++i)
    {
        pairs[i] = (EigenPair){NAN, NAN, NAN};
    }
    vector_copy(n, x0, V);
    if (!normalize(n, V))
    {
        goto cleanup;
    }

    status = EIGEN_MAX_ITER;
    for (int j = 0; j < limit; ++j)
    {
        real *vj = V + (size_t)j * n;
        csr_matvec(A, vj, w);
        info->matvecs += 1;
        info->iterations += 1;
        if (history != NULL)
        {
            history[j] = NAN;
        }

        // Recorrencia de tres termos do Lanczos.
        real scale = vector_norm2(n, w);
        if (j > 0)
        {
            vector_axpy(n, V + (size_t)(j - 1) * n, w, -beta[j - 1]);
        }
        alpha[j] = vector_dot(n, vj, w);
        vector_axpy(n, vj, w, -alpha[j]);

        // Reortogonalizacao completa: duas passagens de MGS sobre toda a base.
        for (int pass = 0; pass < 2; ++pass)
        {
            for (int i = 0; i <= j; ++i)
            {
                const real *vi = V + (size_t)i * n;
                real correction = vector_dot(n, vi, w);
                vector_axpy(n, vi, w, -correction);
            }
        }
        beta[j] = vector_norm2(n, w);
        if (!isfinite(scale) || !isfinite(alpha[j]) || !isfinite(beta[j]))
        {
            status = EIGEN_BREAKDOWN;
            break;
        }

        int k = j + 1;
        // Se w ficou na escala do arredondamento, nao normalizar ruido numerico.
        real threshold = 32.0 * DBL_EPSILON * fmax(scale, fabs(alpha[j]));
        int invariant = beta[j] <= threshold;
        int terminal = invariant || k == limit;
        int check = terminal || (k >= nev && (k == nev || k % check_every == 0));

        if (check)
        {
            // dstev retorna os valores de Ritz e os autovetores de T_k.
            // beta[j] fica fora de T_k; e usado na estimativa do residuo.
            info->lapack_info = lapack_tridiagonal_eigen(k, alpha, beta, values, Z);
            if (info->lapack_info != 0)
            {
                status = EIGEN_ERROR;
                break;
            }
            int count = k < nev ? k : nev;
            real max_est = 0.0;
            for (int i = 0; i < count; ++i)
            {
                int idx = ritz_index(k, i, target);
                real est = relative_residual(beta[j] * fabs(Z[j + (size_t)idx * k]), values[idx]);
                max_est = isnan(est) ? INFINITY : fmax(max_est, est);
            }
            if (history != NULL)
            {
                history[j] = max_est;
            }

            // So formar os vetores de Ritz e fazer matvecs extras quando a
            // estimativa indicar convergencia ou quando o metodo for parar.
            if (terminal || (count == nev && max_est < tol))
            {
                info->returned_pairs = count;
                info->converged_pairs = 0;
                info->true_residual = 0.0;
                for (int i = 0; i < count; ++i)
                {
                    int idx = ritz_index(k, i, target);
                    const real *s = Z + (size_t)idx * k;
                    real *v = vectors + (size_t)i * n;
                    vector_fill(n, v, 0.0);
                    for (int t = 0; t < k; ++t)
                    {
                        vector_axpy(n, V + (size_t)t * n, v, s[t]);
                    }
                    pairs[i].theta = values[idx];
                    pairs[i].estimated_residual = relative_residual(beta[j] * fabs(s[j]), values[idx]);
                    pairs[i].true_residual = NAN;
                    if (normalize(n, v))
                    {
                        csr_matvec(A, v, r);
                        info->matvecs += 1;
                        vector_axpy(n, v, r, -values[idx]);
                        pairs[i].true_residual = relative_residual(vector_norm2(n, r), values[idx]);
                    }
                    real res = pairs[i].true_residual;
                    info->true_residual = isnan(res) ? INFINITY : fmax(info->true_residual, res);
                    if (res < tol)
                    {
                        info->converged_pairs += 1;
                    }
                }
                if (info->converged_pairs == nev)
                {
                    status = EIGEN_CONVERGED;
                    break;
                }
            }
        }
        if (terminal)
        {
            status = invariant ? EIGEN_BREAKDOWN : EIGEN_MAX_ITER;
            break;
        }
        if (!normalize(n, w))
        {
            status = EIGEN_BREAKDOWN;
            break;
        }
        vector_copy(n, w, V + (size_t)k * n);
    }

cleanup:
    free(V);
    free(alpha);
    free(beta);
    free(w);
    free(r);
    free(values);
    free(Z);
    return status;
}

CSR *eigen_jacobi_scale(const CSR *A)
{
    if (A == NULL || A->m <= 0 || A->m != A->n)
    {
        return NULL;
    }
    size_t n = (size_t)A->n;
    real *d = calloc(n, sizeof(real));
    if (d == NULL)
    {
        return NULL;
    }
    // Extraindo D^(-1/2), que exige diagonal positiva.
    for (int i = 0; i < A->n; ++i)
    {
        real diag = 0.0;
        for (int k = A->rowptr[i]; k < A->rowptr[i + 1]; ++k)
        {
            if (A->colind[k] == i)
            {
                diag = A->val[k];
                break;
            }
        }
        if (!isfinite(diag) || diag <= 0.0)
        {
            free(d);
            return NULL;
        }
        d[i] = 1.0 / sqrt(diag);
    }
    CSR *B = csr_alloc(A->n, A->n, A->nnz);
    if (B != NULL)
    {
        memcpy(B->rowptr, A->rowptr, (n + 1) * sizeof(int));
        memcpy(B->colind, A->colind, (size_t)A->nnz * sizeof(int));
        for (int i = 0; i < A->n; ++i)
        {
            for (int k = A->rowptr[i]; k < A->rowptr[i + 1]; ++k)
            {
                // Ordenacao dos fatores igual para a_ij e a_ji, preservando simetria.
                int j = A->colind[k];
                int first = i < j ? i : j;
                int second = i < j ? j : i;
                B->val[k] = (A->val[k] * d[first]) * d[second];
                if (!isfinite(B->val[k]))
                {
                    csr_free(B);
                    free(d);
                    return NULL;
                }
            }
        }
    }
    free(d);
    return B;
}
