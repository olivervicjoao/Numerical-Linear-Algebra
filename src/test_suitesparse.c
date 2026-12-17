#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

#include "../include/test_suitesparse.h"
#include "../include/petsc_wrapper.h"
#include "../include/preconditioners.h"
#include "../include/vector.h"

#define REPETITIONS 5
#define PATTERN_SIZE 800

/* Criando um diretorio, caso ele ainda nao exista */
static int create_directory(const char *path)
{
    struct stat st;

    if (mkdir(path, 0777) == 0)
    {
        return 0;
    }
    if (errno == EEXIST && stat(path, &st) == 0 && S_ISDIR(st.st_mode))
    {
        return 0;
    }

    fprintf(stderr, "Error creating directory: %s (%s)\n", path, strerror(errno));
    return 1;
}

/* Criando tambem os diretorios intermediarios */
static int create_output_directory(const char *path)
{
    if (path == NULL || path[0] == '\0')
    {
        return 1;
    }

    char *temp = malloc(strlen(path) + 1);
    if (temp == NULL)
    {
        return 1;
    }
    strcpy(temp, path);

    for (char *p = temp + 1; *p != '\0'; ++p)
    {
        if (*p == '/')
        {
            *p = '\0';
            if (create_directory(temp) != 0)
            {
                free(temp);
                return 1;
            }
            *p = '/';
        }
    }

    int result = create_directory(temp);
    free(temp);
    return result;
}

/* Abrindo um arquivo no diretorio de saida */
static FILE *open_output(const char *dir, const char *name)
{
    size_t length = strlen(dir) + strlen(name) + 2;
    char *path = malloc(length);
    if (path == NULL)
    {
        return NULL;
    }

    snprintf(path, length, "%s/%s", dir, name);
    FILE *file = fopen(path, "w");
    if (file == NULL)
    {
        fprintf(stderr, "Error opening file: %s (%s)\n", path, strerror(errno));
    }
    free(path);
    return file;
}

/* Estruturas auxiliares para guardar os resultados de cada execucao */
typedef struct
{
    const char *name;
    const char *path;
    int spd;
} MatrixCase;

typedef struct
{
    const char *name;
    PetscSolverMethod method;
    int jacobi;
} SolverCase;

typedef struct
{
    int repetition, iterations, matvecs, full_iterations;
    int code;
    const char *status;
    real seconds, residual, error_inf, verified_residual;
    int residual_restarts;
    real matvec_seconds, matvec_percentage;
    real median_matvec_seconds, median_matvec_percentage;
} RunResult;

/* Buscando um coeficiente de uma linha ordenada em CSR */
static real csr_value(const CSR *A, int row, int col)
{
    int lo = A->rowptr[row], hi = A->rowptr[row + 1];

    while (lo < hi)
    {
        int mid = lo + (hi - lo) / 2;
        if (A->colind[mid] < col)
            lo = mid + 1;
        else
            hi = mid;
    }

    if (lo < A->rowptr[row + 1] && A->colind[lo] == col)
        return A->val[lo];

    return 0.0;
}

/* Exportando a figura do padrao de esparsidade sem montar A densa.
 * Cada pixel representa um bloco de linhas e colunas da matriz original.
 */
static int write_pattern(const CSR *A, const char *dir, const char *name)
{
    char filename[128];
    snprintf(filename, sizeof(filename), "%s_pattern.svg", name);
    FILE *f = open_output(dir, filename);
    if (f == NULL) return 1;

    unsigned char *pixels = calloc((size_t)PATTERN_SIZE * PATTERN_SIZE, 1);
    if (pixels == NULL)
    {
        fclose(f);
        return 1;
    }

    for (int i = 0; i < A->m; ++i)
    {
        size_t row = (size_t)((uint64_t)i * PATTERN_SIZE / A->m);
        for (int p = A->rowptr[i]; p < A->rowptr[i + 1]; ++p)
        {
            if (A->val[p] == 0.0) continue;
            size_t col = (size_t)((uint64_t)A->colind[p] * PATTERN_SIZE / A->n);
            pixels[row * PATTERN_SIZE + col] = 1;
        }
    }

    fprintf(f, "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 900 925\" width=\"900\" height=\"925\">\n"
               "<rect width=\"900\" height=\"925\" fill=\"white\"/>\n"
               "<text x=\"450\" y=\"30\" text-anchor=\"middle\" font-family=\"sans-serif\" font-size=\"22\">%s - %d x %d (nnz = %d)</text>\n"
               "<g transform=\"translate(60 55)\" fill=\"#163d68\" shape-rendering=\"crispEdges\">\n",
            name, A->m, A->n, A->nnz);
    for (int i = 0; i < PATTERN_SIZE; ++i)
    {
        for (int j = 0; j < PATTERN_SIZE; )
        {
            if (!pixels[(size_t)i * PATTERN_SIZE + j]) { ++j; continue; }
            int start = j;
            do { ++j; } while (j < PATTERN_SIZE && pixels[(size_t)i * PATTERN_SIZE + j]);
            fprintf(f, "<rect x=\"%d\" y=\"%d\" width=\"%d\" height=\"1\"/>\n", start, i, j - start);
        }
    }
    fprintf(f, "</g><rect x=\"60\" y=\"55\" width=\"800\" height=\"800\" fill=\"none\" stroke=\"#333\"/>\n"
               "<text x=\"60\" y=\"878\" font-family=\"sans-serif\" font-size=\"14\">1</text>\n"
               "<text x=\"860\" y=\"878\" text-anchor=\"end\" font-family=\"sans-serif\" font-size=\"14\">%d</text>\n"
               "<text x=\"48\" y=\"66\" text-anchor=\"end\" font-family=\"sans-serif\" font-size=\"14\">1</text>\n"
               "<text x=\"48\" y=\"855\" text-anchor=\"end\" font-family=\"sans-serif\" font-size=\"14\">%d</text>\n"
               "<text x=\"460\" y=\"902\" text-anchor=\"middle\" font-family=\"sans-serif\" font-size=\"16\">Columns (binned occupancy)</text></svg>\n", A->n, A->m);
    free(pixels);
    int failed = ferror(f);
    if (fclose(f) != 0) failed = 1;
    return failed;
}

/* Medicao do tempo de parede (monotonico) */
static int wall_time(real *seconds)
{
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t) != 0) return 1;
    *seconds = (real)t.tv_sec + (real)t.tv_nsec * 1e-9;
    return 0;
}

static const char *own_status(SolverStatus status)
{
    switch (status)
    {
        case SOLVER_CONVERGED: return "CONVERGED";
        case SOLVER_MAX_ITER:  return "MAX_ITER";
        case SOLVER_BREAKDOWN: return "BREAKDOWN";
        default:              return "ERROR";
    }
}

/* Calculando o erro absoluto na norma infinito, x_exato = 1 */
static real solution_error(size_t m, const real *x)
{
    real error = 0.0;
    for (size_t i = 0; i < m; ++i)
    {
        if (!isfinite(x[i])) return NAN;
        real e = fabs(x[i] - 1.0);
        if (e > error) error = e;
    }
    return error;
}

static int compare_time(const void *a, const void *b)
{
    real x = ((const RunResult *)a)->seconds;
    real y = ((const RunResult *)b)->seconds;
    return (x > y) - (x < y);
}

/* Mediana independente: se alguma medicao estiver indisponivel, retorna NA. */
static int compare_real(const void *a, const void *b)
{
    real x = *(const real *)a, y = *(const real *)b;
    return (x > y) - (x < y);
}

static real median_metric(const RunResult *runs, int percentage)
{
    real values[REPETITIONS];
    for (int i = 0; i < REPETITIONS; ++i)
    {
        values[i] = percentage ? runs[i].matvec_percentage : runs[i].matvec_seconds;
        if (!isfinite(values[i])) return NAN;
    }
    qsort(values, REPETITIONS, sizeof(values[0]), compare_real);
    return values[REPETITIONS / 2];
}

/* Imprimindo um numero ou NA quando nao se aplica */
static void write_real(FILE *f, real value)
{
    if (isfinite(value)) fprintf(f, "%.17e", value);
    else fputs("NA", f);
}

static void write_int(FILE *f, int value)
{
    if (value >= 0) fprintf(f, "%d", value);
    else fputs("NA", f);
}

/* Linha compartilhada pelos CSVs de execucoes e medianas */
static void write_run(FILE *f, const MatrixCase *matrix, const SolverCase *solver,
                      const char *implementation, int restart, int vectors,
                      const RunResult *r)
{
    fprintf(f, "%s,%s,%s,%s,%d,%d,%s,%d,", matrix->name, implementation,
            solver->name, solver->jacobi ? "Jacobi" : "Identity",
            solver->method == PETSC_SOLVER_GMRES ? restart : 0,
            r->repetition, r->status, r->code);
    write_int(f, r->iterations); fputc(',', f);
    write_int(f, r->full_iterations); fputc(',', f);
    write_int(f, r->matvecs); fputc(',', f);
    write_int(f, vectors); fputc(',', f);
    write_real(f, r->seconds); fputc(',', f);
    write_real(f, r->iterations > 0 ? r->seconds / r->iterations : NAN); fputc(',', f);
    write_real(f, r->residual); fputc(',', f);
    write_real(f, r->error_inf); fputc(',', f);
    write_real(f, r->verified_residual); fputc(',', f);
    write_real(f, r->full_iterations > 0 ? r->seconds / r->full_iterations : NAN); fputc(',', f);
    write_int(f, r->residual_restarts); fputc(',', f);
    write_real(f, r->matvec_seconds); fputc(',', f);
    write_real(f, r->matvec_percentage); fputc(',', f);
    write_real(f, r->median_matvec_seconds); fputc(',', f);
    write_real(f, r->median_matvec_percentage); fputc('\n', f);
}

/* Executando uma configuracao 5 vezes, com x_0 = 0 em todas elas.
 * O tempo inclui a chamada inteira ao solver, inclusive o residuo final.
 * A construcao de Jacobi do nosso codigo e medida separadamente.
 */
static PetscErrorCode run_case(const CSR *A, const MatrixCase *matrix,
                               const SolverCase *solver, const real *b,
                               real *x, real *history, real *residual_work, const real *inv_diag,
                               int jacobi_ok, int petsc, FILE *runs,
                               FILE *medians, FILE *histories)
{
    const real tol = 1e-8;
    const int max_iter = 20000, restart = 30;
    size_t m = (size_t)A->m;
    int ell = A->m < restart ? A->m : restart;
    const char *implementation = petsc ? "PETSc" : "Own";
    int vectors = -1;

    if (!petsc)
    {
        switch (solver->method)
        {
            case PETSC_SOLVER_CG: vectors = solver->jacobi ? 4 : 3; break;
            case PETSC_SOLVER_BICGSTAB: vectors = 8; break;
            case PETSC_SOLVER_GMRES: vectors = ell + 4; break;
        }
    }

    if (solver->jacobi && !jacobi_ok)
    {
        RunResult skipped = {.iterations = -1, .matvecs = -1, .full_iterations = -1,
                             .status = "SKIPPED_JACOBI", .seconds = NAN, .residual = NAN,
                             .error_inf = NAN, .verified_residual = NAN, .residual_restarts = -1,
                             .matvec_seconds = NAN, .matvec_percentage = NAN,
                             .median_matvec_seconds = NAN, .median_matvec_percentage = NAN};
        write_run(medians, matrix, solver, implementation, restart, vectors, &skipped);
        printf("%s / %s / Jacobi: skipped (invalid diagonal)\n", matrix->name, solver->name);
        return PETSC_SUCCESS;
    }

    RunResult result[REPETITIONS];
    PetscErrorCode failure = PETSC_SUCCESS;
    // Uma resolucao completa de aquecimento por configuracao e implementacao.
    // Ela nao entra nos CSVs, nos historicos nem na mediana.
    for (int rep = -1; rep < REPETITIONS; ++rep)
    {
        RunResult warmup;
        RunResult *r = rep < 0 ? &warmup : &result[rep];
        *r = (RunResult){.repetition = rep + 1, .iterations = -1, .matvecs = -1,
                         .full_iterations = -1, .status = "ERROR", .seconds = NAN,
                         .residual = NAN, .error_inf = NAN, .verified_residual = NAN,
                         .residual_restarts = -1, .matvec_seconds = NAN, .matvec_percentage = NAN,
                         .median_matvec_seconds = NAN, .median_matvec_percentage = NAN};
        vector_fill(m, x, 0.0);
        if (!petsc) vector_fill((size_t)max_iter + 1, history, NAN);
        real t0, t1;
        if (wall_time(&t0)) return PETSC_ERR_PLIB;

        if (petsc)
        {
            PetscSolverInfo info;
            PetscErrorCode ierr = petsc_solve(A, b, x, tol, max_iter, restart,
                                              solver->method,
                                              solver->jacobi ? PETSC_TRUE : PETSC_FALSE,
                                              &info);
            if (wall_time(&t1)) return PETSC_ERR_PLIB;
            if (ierr != PETSC_SUCCESS)
            {
                r->code = (int)ierr;
                failure = ierr;
            }
            else
            {
                r->iterations = (int)info.iterations;
                r->matvecs = (int)info.matvecs;
                r->matvec_seconds = info.matvec_seconds;
                r->code = (int)info.reason;
                r->residual = info.true_residual;
                r->status = info.reason > 0 ? "CONVERGED" : "PETSC_NOT_CONVERGED";
            }
        }
        else
        {
            SolverInfo info = {.true_residual = NAN};
            const real *M = solver->jacobi ? inv_diag : NULL;
            SolverStatus status = SOLVER_ERROR;

            switch (solver->method)
            {
                case PETSC_SOLVER_CG:
                    if (M == NULL) status = cg(A, b, x, tol, max_iter, history, &info);
                    else status = pcg(A, b, x, tol, max_iter, M, history, &info);
                    break;
                case PETSC_SOLVER_BICGSTAB:
                    status = bicgstab(A, b, x, tol, max_iter, M, history, &info);
                    break;
                case PETSC_SOLVER_GMRES:
                    status = gmres(A, b, x, tol, max_iter, restart, M, history, &info);
                    break;
            }
            if (wall_time(&t1)) return PETSC_ERR_PLIB;
            r->code = (int)status;
            r->status = own_status(status);
            if (status == SOLVER_ERROR) failure = PETSC_ERR_PLIB;
            else
            {
                r->iterations = info.iterations;
                r->matvecs = info.matvecs;
                r->matvec_seconds = info.matvec_seconds;
                r->residual = info.true_residual;
                // Matvecs extras de verificacao nao contam como ciclos completos.
                if (solver->method == PETSC_SOLVER_BICGSTAB)
                {
                    r->full_iterations = info.full_iterations;
                    r->residual_restarts = info.residual_restarts;
                }

                if (info.iterations < 0 || info.iterations > max_iter)
                    failure = PETSC_ERR_PLIB;
                else if (rep >= 0)
                    for (int k = 0; k <= info.iterations; ++k)
                    {
                        fprintf(histories, "%s,%s,%s,%d,%d,", matrix->name, solver->name,
                                solver->jacobi ? "Jacobi" : "Identity", rep + 1, k);
                        write_real(histories, history[k]); fputc('\n', histories);
                    }
            }
        }

        if (rep < 0)
        {
            if (failure != PETSC_SUCCESS) return failure;
            continue;
        }

        r->seconds = t1 - t0;
        if (isfinite(r->matvec_seconds) && r->matvec_seconds >= 0.0 &&
            r->seconds > 0.0 && r->matvec_seconds <= r->seconds)
            r->matvec_percentage = 100.0 * (r->matvec_seconds / r->seconds);
        r->error_inf = solution_error(m, x);

        // Recalculando o residuo fora da medicao de tempo e dos matvecs do solver
        if (failure == PETSC_SUCCESS)
        {
            csr_matvec(A, x, residual_work);
            vector_scale(m, residual_work, -1.0);
            vector_axpy(m, b, residual_work, 1.0);
            r->verified_residual = vector_norm2(m, residual_work) / vector_norm2(m, b);
        }
        if (strcmp(r->status, "CONVERGED") == 0 &&
            (!isfinite(r->residual) || r->residual >= tol || !isfinite(r->error_inf) ||
             !isfinite(r->verified_residual) || r->verified_residual >= tol))
            r->status = "RESIDUAL_CHECK_FAILED";

        write_run(runs, matrix, solver, implementation, restart, vectors, r);
        if (fflush(runs) != 0 || fflush(histories) != 0) return PETSC_ERR_FILE_WRITE;
        printf("%s / %s / %s / %s / rep %d: %s, iter = %d, r = %.3e, t = %.6f s\n",
               matrix->name, implementation, solver->name, solver->jacobi ? "Jacobi" : "Identity",
               rep + 1, r->status, r->iterations, r->residual, r->seconds);
        fflush(stdout);
        if (failure != PETSC_SUCCESS) return failure;
    }

    /* Selecionando a execucao cujo tempo e a mediana das cinco repeticoes.
     * Os outros campos desta linha pertencem a essa mesma execucao. */
    qsort(result, REPETITIONS, sizeof(result[0]), compare_time);
    RunResult median = result[REPETITIONS / 2];
    median.median_matvec_seconds = median_metric(result, 0);
    median.median_matvec_percentage = median_metric(result, 1);
    write_run(medians, matrix, solver, implementation, restart, vectors, &median);
    return fflush(medians) == 0 ? PETSC_SUCCESS : PETSC_ERR_FILE_WRITE;
}

/* Caracterizando e resolvendo uma matriz sem conversao para forma densa */
static PetscErrorCode run_matrix(const MatrixCase *matrix, const char *output_dir,
                                  FILE *metadata, FILE *runs, FILE *medians, FILE *histories)
{
    PetscErrorCode ierr = PETSC_SUCCESS;
    CSR *A = csr_read_mtx(matrix->path);
    real *b = NULL, *x = NULL, *inv_diag = NULL, *history = NULL, *residual_work = NULL;
    if (A == NULL) return PETSC_ERR_FILE_OPEN;
    if (A->m <= 0 || A->m != A->n || csr_check(A) != 0)
    {
        ierr = PETSC_ERR_ARG_WRONG;
        goto cleanup;
    }

    size_t m = (size_t)A->m;
    if (m < 10000 || m > 1000000)
        fprintf(stderr, "Warning: %s is outside the assignment size range (10000..1000000).\n", matrix->path);

    int symmetric = 1, missing = 0, zero = 0, nonpositive = 0;
    int explicit_zeros = 0;
    real diag_min = INFINITY, diag_max = -INFINITY;
    for (int i = 0; i < A->m; ++i)
    {
        int found = 0;
        for (int p = A->rowptr[i]; p < A->rowptr[i + 1]; ++p)
        {
            int j = A->colind[p];
            real value = A->val[p];
            if (!isfinite(value)) { ierr = PETSC_ERR_ARG_WRONG; goto cleanup; }
            if (value == 0.0) ++explicit_zeros;
            if (j == i)
            {
                found = 1;
                if (value == 0.0) ++zero;
                if (value <= 0.0) ++nonpositive;
                if (value < diag_min) diag_min = value;
                if (value > diag_max) diag_max = value;
            }
            else if (symmetric)
            {
                real transposed = csr_value(A, j, i);
                real scale = fmax(fabs(value), fabs(transposed));
                if (!isfinite(transposed) || fabs(value - transposed) > 1e-12 * scale)
                    symmetric = 0;
            }
        }
        if (!found) ++missing;
    }

    /* A classificacao SPD vem da colecao, nao apenas do teste de simetria. */
    if ((matrix->spd && (!symmetric || missing || nonpositive)) ||
        (!matrix->spd && symmetric))
    {
        fprintf(stderr, "Error: matrix classification does not match %s.\n", matrix->name);
        ierr = PETSC_ERR_ARG_WRONG;
        goto cleanup;
    }

    b = malloc(m * sizeof(real));
    x = malloc(m * sizeof(real));
    inv_diag = malloc(m * sizeof(real));
    history = malloc(20001 * sizeof(real));
    residual_work = malloc(m * sizeof(real));
    if (!b || !x || !inv_diag || !history || !residual_work) { ierr = PETSC_ERR_MEM; goto cleanup; }

    // Construindo o sistema com solucao exata conhecida: b = A * 1
    vector_fill(m, x, 1.0);
    csr_matvec(A, x, b);
    real norm_b = vector_norm2(m, b);
    if (!isfinite(norm_b) || norm_b <= 0.0) { ierr = PETSC_ERR_ARG_WRONG; goto cleanup; }

    // Construindo Jacobi uma vez por matriz e medindo o custo separadamente
    real t0, t1;
    if (wall_time(&t0)) { ierr = PETSC_ERR_PLIB; goto cleanup; }
    int jacobi_ok = !missing && !zero && jacobi_build(A, inv_diag) == 0;
    if (wall_time(&t1)) { ierr = PETSC_ERR_PLIB; goto cleanup; }

    fprintf(metadata, "%s,%d,%d,%d,%.17e,%d,%d,%d,%d,%d,%d,",
            matrix->name, A->m, A->n, A->nnz, (real)A->nnz / A->m,
            symmetric, matrix->spd, missing, zero, nonpositive, jacobi_ok);
    write_real(metadata, diag_min); fputc(',', metadata);
    write_real(metadata, diag_max); fputc(',', metadata);
    write_real(metadata, norm_b); fputc(',', metadata);
    write_real(metadata, jacobi_ok ? t1 - t0 : NAN);
    fprintf(metadata, ",%d,%d\n", explicit_zeros, A->nnz - explicit_zeros);

    if (fflush(metadata) != 0) { ierr = PETSC_ERR_FILE_WRITE; goto cleanup; }
    if (write_pattern(A, output_dir, matrix->name)) { ierr = PETSC_ERR_FILE_WRITE; goto cleanup; }

    const SolverCase cases[] = {
        {"CG", PETSC_SOLVER_CG, 0}, {"PCG", PETSC_SOLVER_CG, 1},
        {"BiCGSTAB", PETSC_SOLVER_BICGSTAB, 0}, {"BiCGSTAB", PETSC_SOLVER_BICGSTAB, 1},
        {"GMRES", PETSC_SOLVER_GMRES, 0}, {"GMRES", PETSC_SOLVER_GMRES, 1}
    };

    for (size_t i = matrix->spd ? 0 : 2; i < sizeof(cases) / sizeof(cases[0]); ++i)
        for (int petsc = 0; petsc <= 1; ++petsc)
        {
            ierr = run_case(A, matrix, &cases[i], b, x, history, residual_work, inv_diag,
                            jacobi_ok, petsc, runs, medians, histories);
            if (ierr != PETSC_SUCCESS) goto cleanup;
        }

cleanup:
    free(b); free(x); free(inv_diag); free(history); free(residual_work);
    csr_free(A);
    return ierr;
}

static PetscErrorCode test_matrix_list(const MatrixCase *matrices, size_t count,
                                       const char *output_dir)
{
    PetscFunctionBeginUser;
    PetscCheck(matrices && count > 0 && output_dir && *output_dir,
               PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, "Error: invalid experiment paths!");
    PetscMPIInt size;
    PetscCallMPI(MPI_Comm_size(PETSC_COMM_WORLD, &size));
    PetscCheck(size == 1, PETSC_COMM_SELF, PETSC_ERR_SUP, "Error: run with one MPI process!");
    PetscCheck(create_output_directory(output_dir) == 0, PETSC_COMM_SELF, PETSC_ERR_FILE_OPEN,
               "Error creating output directory!");

    FILE *metadata = open_output(output_dir, "external_matrices.csv");
    FILE *runs = open_output(output_dir, "external_runs.csv");
    FILE *medians = open_output(output_dir, "external_medians.csv");
    FILE *histories = open_output(output_dir, "external_history.csv");
    FILE *summary = open_output(output_dir, "external_summary.txt");
    PetscErrorCode ierr = PETSC_SUCCESS;
    if (!metadata || !runs || !medians || !histories || !summary)
    {
        ierr = PETSC_ERR_FILE_OPEN;
        goto cleanup;
    }

    fputs("matrix,m,n,nnz,nnz_per_row,symmetric,spd_declared,missing_diagonal,zero_diagonal,nonpositive_diagonal,jacobi_ok,diag_min,diag_max,norm_b,jacobi_build_seconds,explicit_zeros,numerical_nnz\n", metadata);
    const char *header = "matrix,implementation,method,preconditioner,restart,repetition,status,code,iterations,bicgstab_full_iterations,matvecs,work_vectors,seconds,seconds_per_iteration,true_residual,error_inf,verified_residual,seconds_per_full_iteration,residual_restarts,matvec_seconds,matvec_percentage,median_matvec_seconds,median_matvec_percentage\n";
    fputs(header, runs); fputs(header, medians);
    fputs("matrix,method,preconditioner,repetition,iteration,relative_residual\n", histories);

    char version[256];
    ierr = PetscGetVersion(version, sizeof(version));
    if (ierr != PETSC_SUCCESS) goto cleanup;
    fprintf(summary, "%s\n"
            "tol=1e-8; max_iter=20000; restart=30; repetitions=%d\n"
            "b=A*ones; x0=0; serial; CLOCK_MONOTONIC\n"
            "Timings: full solver calls; own Jacobi setup separate; PETSc setup included.\n"
            "One unrecorded full warmup per applicable configuration and implementation.\n"
            "Own: CLOCK_MONOTONIC around csr_matvec; PETSc: MatMult profiling delta.\n"
            "Matvecs include solver residual checks, exclude independent verification.\n"
            "Percentage = 100 * matvec_seconds / seconds (NA if invalid/unavailable).\n"
            "PETSc internal work vectors, residual history, full BiCGSTAB cycles and residual restarts: NA.\n"
            "Independent medians of matvec seconds and percentages in median rows only.\n"
            "Median rows select the run with median elapsed time.\n"
            "Non-convergence is recorded, not treated as an execution failure.\n"
            "Do not enable PETSc monitors or override solver options for benchmark runs.\n",
            version, REPETITIONS);

    for (size_t i = 0; i < count; ++i)
    {
        fprintf(summary, "Matrix %s: %s (SPD declared=%d)\n",
                matrices[i].name, matrices[i].path, matrices[i].spd);
        printf("\nMatrix %s: %s\n", matrices[i].name, matrices[i].path);
        ierr = run_matrix(&matrices[i], output_dir, metadata, runs, medians, histories);
        if (ierr != PETSC_SUCCESS) break;
    }
    fprintf(summary, "Execution error code: %d\n", (int)ierr);

cleanup:
    {
        FILE *files[] = {metadata, runs, medians, histories, summary};
        for (size_t i = 0; i < sizeof(files) / sizeof(files[0]); ++i)
        {
            if (files[i] == NULL) continue;
            int failed = ferror(files[i]);
            if (fclose(files[i]) != 0) failed = 1;
            if (failed && ierr == PETSC_SUCCESS) ierr = PETSC_ERR_FILE_WRITE;
        }
    }
    if (ierr == PETSC_SUCCESS) printf("External experiments completed: %s\n", output_dir);
    PetscFunctionReturn(ierr);
}


/* Executando uma matriz isoladamente, com o seu nome real nos CSVs.
 * O nome deve conter somente letras ASCII, numeros e underscores.
 */
PetscErrorCode test_suitesparse_matrix(const char *name, const char *path,
                                     PetscBool spd, const char *output_dir)
{
    PetscFunctionBeginUser;
    PetscCheck(name && *name && path && *path && strlen(name) < 100 &&
               strspn(name, "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_") == strlen(name),
               PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, "Error: invalid matrix name or path!");
    const MatrixCase matrix = {name, path, spd ? 1 : 0};
    PetscCall(test_matrix_list(&matrix, 1, output_dir));
    PetscFunctionReturn(PETSC_SUCCESS);
}

/* Mantendo a interface anterior para compatibilidade. */
PetscErrorCode test_suitesparse(const char *spd_path, const char *nonsym_path,
                               const char *output_dir)
{
    PetscFunctionBeginUser;
    PetscCheck(spd_path && *spd_path && nonsym_path && *nonsym_path,
               PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, "Error: invalid matrix paths!");
    const MatrixCase matrices[] = {{"SPD", spd_path, 1}, {"nonsymmetric", nonsym_path, 0}};
    PetscCall(test_matrix_list(matrices, sizeof(matrices) / sizeof(matrices[0]), output_dir));
    PetscFunctionReturn(PETSC_SUCCESS);
}
