#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

#include "../include/test_model_problems.h"
#include "../include/problems.h"
#include "../include/petsc_wrapper.h"
#include "../include/preconditioners.h"
#include "../include/vector.h"

#define REPETITIONS 5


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
    const char *group;
    int N;
    real gamma;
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
} RunResult;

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

static int compare_time(const void *a, const void *b)
{
    real x = ((const RunResult *)a)->seconds;
    real y = ((const RunResult *)b)->seconds;
    return (x > y) - (x < y);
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
    write_real(f, r->full_iterations > 0 ? r->seconds / r->full_iterations : NAN);
    fprintf(f, ",%s,%d,%.17g\n", matrix->group, matrix->N, matrix->gamma);
}

/* Executando uma configuracao 5 vezes, com x_0 = 0 em todas elas.
 * O tempo inclui a chamada inteira ao solver, inclusive o residuo final.
 * A construcao de Jacobi do nosso codigo e medida separadamente.
 */
static PetscErrorCode run_case(const CSR *A, const MatrixCase *matrix,
                               const SolverCase *solver, const real *b,
                               real *x, real *history, real *residual_work, const real *inv_diag,
                               int jacobi_ok, int petsc, int restart, FILE *runs,
                               FILE *medians, FILE *histories)
{
    const real tol = 1e-8;
    const int max_iter = 20000;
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
        RunResult skipped = {0, -1, -1, -1, 0, "SKIPPED_JACOBI", NAN, NAN, NAN, NAN};
        write_run(medians, matrix, solver, implementation, restart, vectors, &skipped);
        printf("%s / %s / Jacobi: skipped (invalid diagonal)\n", matrix->name, solver->name);
        return PETSC_SUCCESS;
    }

    RunResult result[REPETITIONS];
    PetscErrorCode failure = PETSC_SUCCESS;
    for (int rep = 0; rep < REPETITIONS; ++rep)
    {
        RunResult *r = &result[rep];
        *r = (RunResult){rep + 1, -1, -1, -1, 0, "ERROR", NAN, NAN, NAN, NAN};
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
                r->code = (int)info.reason;
                r->residual = info.true_residual;
                r->status = info.reason > 0 ? "CONVERGED" : "PETSC_NOT_CONVERGED";
            }
        }
        else
        {
            SolverInfo info = {0, 0, NAN};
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
                r->residual = info.true_residual;
                /* A convencao do professor conta apenas os ciclos completos
                 * do BiCGSTAB. A nossa conta tambem a ultima etapa parcial.
                 * A formula abaixo vale para saidas normais, nao breakdown. */
                if (solver->method == PETSC_SOLVER_BICGSTAB &&
                    (status == SOLVER_CONVERGED || status == SOLVER_MAX_ITER) &&
                    info.matvecs >= 2)
                    r->full_iterations = (info.matvecs - 2) / 2;

                if (info.iterations >= 0 && info.iterations <= max_iter)
                    for (int k = 0; k <= info.iterations; ++k)
                    {
                        fprintf(histories, "%s,%s,%s,%d,%d,%d,%s,%d,%.17g,",
                                matrix->name, solver->name,
                                solver->jacobi ? "Jacobi" : "Identity",
                                solver->method == PETSC_SOLVER_GMRES ? restart : 0,
                                rep + 1, k, matrix->group, matrix->N, matrix->gamma);
                        write_real(histories, history[k]); fputc('\n', histories);
                    }
                else failure = PETSC_ERR_PLIB;
            }
        }

        r->seconds = t1 - t0;
        // A solucao exata nao e conhecida para b = 1.
        r->error_inf = NAN;

        // Recalculando o residuo fora da medicao de tempo e dos matvecs do solver
        if (failure == PETSC_SUCCESS)
        {
            csr_matvec(A, x, residual_work);
            vector_scale(m, residual_work, -1.0);
            vector_axpy(m, b, residual_work, 1.0);
            r->verified_residual = vector_norm2(m, residual_work) / vector_norm2(m, b);
        }
        if (strcmp(r->status, "CONVERGED") == 0 &&
            (!isfinite(r->residual) || r->residual >= tol ||
             !isfinite(r->verified_residual) || r->verified_residual >= tol))
        {
            r->status = "RESIDUAL_CHECK_FAILED";
            /* Registrando a discrepancia sem interromper os demais casos. */
        }

        write_run(runs, matrix, solver, implementation, restart, vectors, r);
        if (fflush(runs) != 0 || fflush(histories) != 0) return PETSC_ERR_FILE_WRITE;
        printf("%s / N=%d / gamma=%.0f / restart=%d / %s / %s / %s / rep %d: %s, iter = %d, r = %.3e, t = %.6f s\n",
               matrix->name, matrix->N, matrix->gamma,
               solver->method == PETSC_SOLVER_GMRES ? restart : 0,
               implementation, solver->name, solver->jacobi ? "Jacobi" : "Identity",
               rep + 1, r->status, r->iterations, r->residual, r->seconds);
        fflush(stdout);
        if (failure != PETSC_SUCCESS) return failure;
    }

    /* Selecionando a execucao cujo tempo e a mediana das cinco repeticoes.
     * Os outros campos desta linha pertencem a essa mesma execucao. */
    qsort(result, REPETITIONS, sizeof(result[0]), compare_time);
    write_run(medians, matrix, solver, implementation, restart, vectors, &result[REPETITIONS / 2]);
    return fflush(medians) == 0 ? PETSC_SUCCESS : PETSC_ERR_FILE_WRITE;
}


/* Configuracoes de solver compartilhadas entre os experimentos */
static const SolverCase solvers[] = {
    {"CG", PETSC_SOLVER_CG, 0}, {"PCG", PETSC_SOLVER_CG, 1},
    {"BiCGSTAB", PETSC_SOLVER_BICGSTAB, 0}, {"BiCGSTAB", PETSC_SOLVER_BICGSTAB, 1},
    {"GMRES", PETSC_SOLVER_GMRES, 0}, {"GMRES", PETSC_SOLVER_GMRES, 1}
};

/* Cada chamada monta a matriz, constroi b=1 e prepara Jacobi uma vez.
 * mode: 0 = todos os metodos, 1 = restart obrigatorio (Jacobi),
 *       2 = restart complementar (sem Jacobi).
 */
static PetscErrorCode run_matrix(const MatrixCase *matrix, int mode,
                                  FILE *metadata, FILE *runs,
                                  FILE *medians, FILE *histories,
                                  int *comparisons)
{
    PetscErrorCode ierr = PETSC_SUCCESS;
    CSR *A = matrix->spd ? poisson2D(matrix->N) :
                           convectionDiffusion2D(matrix->N, matrix->gamma);
    real *b = NULL, *x = NULL, *inv_diag = NULL;
    real *history = NULL, *residual_work = NULL;

    if (A == NULL) return PETSC_ERR_MEM;
    if (A->m != matrix->N * matrix->N || A->m != A->n ||
        csr_check(A) != 0)
    {
        ierr = PETSC_ERR_ARG_WRONG;
        goto cleanup;
    }

    size_t m = (size_t)A->m;
    b = malloc(m * sizeof(real));
    x = malloc(m * sizeof(real));
    inv_diag = malloc(m * sizeof(real));
    residual_work = malloc(m * sizeof(real));
    history = malloc(20001 * sizeof(real));
    if (!b || !x || !inv_diag || !residual_work || !history)
    {
        ierr = PETSC_ERR_MEM;
        goto cleanup;
    }

    // Condicoes do problema modelo: b = 1, x_0 = 0 em cada execucao
    vector_fill(m, b, 1.0);

    // Caracterizando a diagonal e verificando a montagem
    int missing = 0, zero = 0, nonpositive = 0;
    real diag_min = INFINITY, diag_max = -INFINITY;
    for (int i = 0; i < A->m; ++i)
    {
        int found = 0;
        for (int p = A->rowptr[i]; p < A->rowptr[i+1]; ++p)
        {
            real a = A->val[p];
            if (!isfinite(a)) { ierr = PETSC_ERR_ARG_WRONG; goto cleanup; }
            if (A->colind[p] == i)
            {
                found = 1;
                if (a == 0.0) ++zero;
                if (a <= 0.0) ++nonpositive;
                diag_min = fmin(diag_min, a);
                diag_max = fmax(diag_max, a);
            }
        }
        if (!found) ++missing;
    }
    real t0, t1;
    if (wall_time(&t0)) { ierr = PETSC_ERR_PLIB; goto cleanup; }
    int jacobi_ok = !missing && !zero && jacobi_build(A, inv_diag) == 0;
    if (wall_time(&t1)) { ierr = PETSC_ERR_PLIB; goto cleanup; }
    // Diagonal dos problemas modelo deve ser positiva.
    if (!jacobi_ok || nonpositive) { ierr = PETSC_ERR_ARG_WRONG; goto cleanup; }

    fprintf(metadata, "%s,%d,%d,%d,%.17e,%d,%d,%d,%d,%d,%d,",
            matrix->name, A->m, A->n, A->nnz, (real)A->nnz / A->m,
            matrix->spd, matrix->spd, missing, zero, nonpositive, jacobi_ok);
    write_real(metadata, diag_min); fputc(',', metadata);
    write_real(metadata, diag_max); fputc(',', metadata);
    write_real(metadata, vector_norm2(m, b)); fputc(',', metadata);
    write_real(metadata, t1 - t0);
    fprintf(metadata, ",%s,%d,%.17g\n", matrix->group, matrix->N, matrix->gamma);

    // Executando os metodos aplicaveis; CG apenas para Poisson.
    if (mode == 0)
    {
        for (size_t i = matrix->spd ? 0 : 2; i < sizeof(solvers)/sizeof(solvers[0]); ++i)
        {
            for (int petsc = 0; petsc <= 1; ++petsc)
            {
                ierr = run_case(A, matrix, &solvers[i], b, x, history, residual_work,
                                inv_diag, jacobi_ok, petsc, 30, runs, medians, histories);
                if (ierr != PETSC_SUCCESS) goto cleanup;
            }
            ++*comparisons;
        }
    }
    else
    {
        // Restart 30 ja esta registrado no grupo baseline.
        const int restarts[] = {10, 100};
        const SolverCase *solver = &solvers[mode == 1 ? 5 : 4];
        for (size_t j = 0; j < sizeof(restarts)/sizeof(restarts[0]); ++j)
        {
            for (int petsc = 0; petsc <= 1; ++petsc)
            {
                ierr = run_case(A, matrix, solver, b, x, history, residual_work,
                                inv_diag, jacobi_ok, petsc, restarts[j], runs, medians, histories);
                if (ierr != PETSC_SUCCESS) goto cleanup;
            }
            ++*comparisons;
        }
    }

cleanup:
    free(b); free(x); free(inv_diag); free(history); free(residual_work);
    csr_free(A);
    return ierr;
}

PetscErrorCode test_model_problems(const char *output_dir, PetscBool extended)
{
    PetscFunctionBeginUser;
    PetscCheck(output_dir && *output_dir, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG,
               "Error: invalid output directory!");
    PetscMPIInt size;
    PetscCallMPI(MPI_Comm_size(PETSC_COMM_WORLD, &size));
    PetscCheck(size == 1, PETSC_COMM_SELF, PETSC_ERR_SUP, "Error: run with one MPI process!");
    PetscCheck(create_output_directory(output_dir) == 0, PETSC_COMM_SELF,
               PETSC_ERR_FILE_OPEN, "Error creating output directory!");

    FILE *metadata = open_output(output_dir, "model_matrices.csv");
    FILE *runs = open_output(output_dir, "model_runs.csv");
    FILE *medians = open_output(output_dir, "model_medians.csv");
    FILE *histories = open_output(output_dir, "model_history.csv");
    FILE *summary = open_output(output_dir, "model_summary.txt");
    PetscErrorCode ierr = PETSC_SUCCESS;
    int comparisons = 0;
    if (!metadata || !runs || !medians || !histories || !summary)
    {
        ierr = PETSC_ERR_FILE_OPEN;
        goto cleanup;
    }

    fputs("matrix,m,n,nnz,nnz_per_row,symmetric,spd_declared,missing_diagonal,zero_diagonal,nonpositive_diagonal,jacobi_ok,diag_min,diag_max,norm_b,jacobi_build_seconds,group,N,gamma\n", metadata);
    const char *header = "matrix,implementation,method,preconditioner,restart,repetition,status,code,iterations,bicgstab_full_iterations,matvecs,work_vectors,seconds,seconds_per_iteration,true_residual,error_inf,verified_residual,seconds_per_full_iteration,group,N,gamma\n";
    fputs(header, runs); fputs(header, medians);
    fputs("matrix,method,preconditioner,restart,repetition,iteration,group,N,gamma,relative_residual\n", histories);
    char version[256];
    ierr = PetscGetVersion(version, sizeof(version));
    if (ierr != PETSC_SUCCESS) goto cleanup;
    fprintf(summary, "%s\nmode=%s\ntol=1e-8; max_iter=20000; repetitions=%d\n"
            "b=ones; x0=0; serial; CLOCK_MONOTONIC\n"
            "Timings: full solver calls; own Jacobi setup separate; PETSc setup included.\n"
            "PETSc internal MatMult counts, memory and residual history: not instrumented.\n"
            "Time fraction in MatMult not instrumented. Model exact solution not supplied (error_inf=NA).\n"
            "Median rows select the run with median elapsed time; non-convergence recorded.\n"
            "Baseline GMRES(30) rows also serve as restart study reference.\n"
            "Do not enable PETSc monitors or override solver options for benchmark runs.\n",
            version, extended ? "full" : "core", REPETITIONS);

    /* Experimentos obrigatorios: 40 comparacoes + 8 de restart */
    const int sizes[] = {32, 64, 128, 256};
    for (size_t i = 0; i < sizeof(sizes)/sizeof(sizes[0]); ++i)
    {
        for (int spd = 1; spd >= 0; --spd)
        {
            MatrixCase matrix = {spd ? "Poisson" : "ConvectionDiffusion", "baseline", sizes[i], spd ? 0.0 : 20.0, spd};
            ierr = run_matrix(&matrix, 0, metadata, runs, medians, histories, &comparisons);
            if (ierr != PETSC_SUCCESS) goto finish;
        }
    }
    const int restart_sizes[] = {64, 128};
    for (size_t i = 0; i < sizeof(restart_sizes)/sizeof(restart_sizes[0]); ++i)
    {
        for (int spd = 1; spd >= 0; --spd)
        {
            MatrixCase matrix = {spd ? "Poisson" : "ConvectionDiffusion", "restart_required", restart_sizes[i], spd ? 0.0 : 20.0, spd};
            ierr = run_matrix(&matrix, 1, metadata, runs, medians, histories, &comparisons);
            if (ierr != PETSC_SUCCESS) goto finish;
        }
    }

    /* Experimentos complementares: 42 comparacoes adicionais */
    if (extended)
    {
        for (size_t i = 0; i < sizeof(restart_sizes)/sizeof(restart_sizes[0]); ++i)
        {
            for (int spd = 1; spd >= 0; --spd)
            {
                MatrixCase matrix = {spd ? "Poisson" : "ConvectionDiffusion", "restart_extra", restart_sizes[i], spd ? 0.0 : 20.0, spd};
                ierr = run_matrix(&matrix, 2, metadata, runs, medians, histories, &comparisons);
                if (ierr != PETSC_SUCCESS) goto finish;
            }
        }
        for (int spd = 1; spd >= 0; --spd)
        {
            MatrixCase matrix = {spd ? "Poisson" : "ConvectionDiffusion", "mesh_extra", 16, spd ? 0.0 : 20.0, spd};
            ierr = run_matrix(&matrix, 0, metadata, runs, medians, histories, &comparisons);
            if (ierr != PETSC_SUCCESS) goto finish;
        }
        const real gammas[] = {5.0, 50.0, 100.0};
        for (size_t i = 0; i < sizeof(restart_sizes)/sizeof(restart_sizes[0]); ++i)
        {
            for (size_t j = 0; j < sizeof(gammas)/sizeof(gammas[0]); ++j)
            {
                MatrixCase matrix = {"ConvectionDiffusion", "gamma_sweep", restart_sizes[i], gammas[j], 0};
                ierr = run_matrix(&matrix, 0, metadata, runs, medians, histories, &comparisons);
                if (ierr != PETSC_SUCCESS) goto finish;
            }
        }
    }
finish:
    fprintf(summary, "Completed comparisons: %d/%d\nExecution error code: %d\n",
            comparisons, extended ? 90 : 48, (int)ierr);
cleanup:
    {
        FILE *files[] = {metadata, runs, medians, histories, summary};
        for (size_t i = 0; i < sizeof(files)/sizeof(files[0]); ++i)
        {
            if (files[i] == NULL) continue;
            int failed = ferror(files[i]);
            if (fclose(files[i]) != 0) failed = 1;
            if (failed && ierr == PETSC_SUCCESS) ierr = PETSC_ERR_FILE_WRITE;
        }
    }
    if (ierr == PETSC_SUCCESS)
        printf("Model experiments completed: %d comparisons, %d runs (%s)\n", comparisons, comparisons * 2 * REPETITIONS, output_dir);
    PetscFunctionReturn(ierr);
}
