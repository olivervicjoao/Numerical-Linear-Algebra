#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "../include/test_petsc.h"
#include "../include/petsc_wrapper.h"
#include "../include/problems.h"
#include "../include/preconditioners.h"
#include "../include/vector.h"

/* Contabilizando os testes sem depender de assert() (tambem em Release) */
typedef struct
{
    int total;
    int passed;
} TestCount;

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

/* Fechando o arquivo e verificando erros de escrita */
static int close_output(FILE *file)
{
    if (file == NULL)
    {
        return 0;
    }
    int failed = ferror(file) != 0;
    if (fclose(file) != 0)
    {
        failed = 1;
    }
    return failed;
}

static void register_test(TestCount *count, int passed)
{
    count->total += 1;
    count->passed += (passed != 0);
}

/* Calculando o residuo verdadeiro com nosso proprio csr_matvec */
static real true_residual(const CSR *A, const real *b, const real *x, real *r)
{
    size_t m = (size_t)A->m;
    csr_matvec(A, x, r);
    vector_scale(m, r, -1.0);
    vector_axpy(m, b, r, 1.0);

    real norm_b = vector_norm2(m, b);
    return vector_norm2(m, r) / (norm_b == 0.0 ? 1.0 : norm_b);
}

/* Calculando a diferenca relativa entre dois vetores */
static real relative_difference(size_t m, const real *reference,
                                const real *x, real *r)
{
    vector_copy(m, reference, r);
    vector_axpy(m, x, r, -1.0);
    real norm_ref = vector_norm2(m, reference);
    return vector_norm2(m, r) / (norm_ref == 0.0 ? 1.0 : norm_ref);
}

/* TESTE A: conversao de CSR para Mat e produto matriz-vetor */
static int test_matvec(const CSR *A, const char *problem, int N,
                       real gamma, FILE *csv)
{
    Mat B = NULL;
    Vec X = NULL, Y = NULL;
    real *x = NULL, *y_csr = NULL, *y_petsc = NULL, *r = NULL;
    PetscErrorCode ierr = PETSC_SUCCESS, cleanup_error;
    real error = NAN, max_error = NAN;
    int passed = 0;

    if (A == NULL || csr_check(A) != 0)
    {
        goto cleanup;
    }

    size_t m = (size_t)A->m;
    size_t n = (size_t)A->n;

    x       = calloc(n, sizeof(real));
    y_csr   = calloc(m, sizeof(real));
    y_petsc = calloc(m, sizeof(real));
    r       = calloc(m, sizeof(real));

    if (x == NULL || y_csr == NULL || y_petsc == NULL || r == NULL)
    {
        ierr = PETSC_ERR_MEM;
        goto cleanup;
    }

    // Utilizando o mesmo vetor dos testes anteriores: x_i = i + 1
    for (size_t i = 0; i < n; ++i)
    {
        x[i] = (real)(i + 1);
    }
    csr_matvec(A, x, y_csr);

    if ((ierr = csr_to_petsc(A, &B)) != PETSC_SUCCESS)
    {
        goto cleanup;
    }

    PetscInt rows, cols;
    if ((ierr = MatGetSize(B, &rows, &cols)) != PETSC_SUCCESS)
    {
        goto cleanup;
    }
    if (rows != A->m || cols != A->n)
    {
        goto cleanup;
    }

    if ((ierr = VecCreateSeqWithArray(PETSC_COMM_SELF, 1, A->n, x, &X)) != PETSC_SUCCESS ||
        (ierr = VecCreateSeqWithArray(PETSC_COMM_SELF, 1, A->m, y_petsc, &Y)) != PETSC_SUCCESS ||
        (ierr = MatMult(B, X, Y)) != PETSC_SUCCESS)
    {
        goto cleanup;
    }

    max_error = 0.0;
    passed = 1;

    for (size_t i = 0; i < m; ++i)
    {
        real diff = fabs(y_csr[i] - y_petsc[i]);
        if (!isfinite(y_csr[i]) || !isfinite(y_petsc[i]) ||
            diff > 1e-12 * (1.0 + fabs(y_csr[i])))
        {
            passed = 0;
        }
        max_error = fmax(max_error, diff);
    }

    error = relative_difference(m, y_csr, y_petsc, r);
    passed = passed && isfinite(error) && error < 1e-12;

cleanup:
    // Destruindo os objetos PETSc antes de liberar os arrays compartilhados
    if (X != NULL)
    {
        cleanup_error = VecDestroy(&X);
        if (!ierr) ierr = cleanup_error;
    }
    if (Y != NULL)
    {
        cleanup_error = VecDestroy(&Y);
        if (!ierr) ierr = cleanup_error;
    }
    if (B != NULL)
    {
        cleanup_error = MatDestroy(&B);
        if (!ierr) ierr = cleanup_error;
    }

    free(x);
    free(y_csr);
    free(y_petsc);
    free(r);

    passed = passed && ierr == PETSC_SUCCESS;

    fprintf(csv, "%s,%d,%.17g,%d,%d,%d,%.17e,%.17e,%d,%d\n",
            problem, N, gamma, A ? A->m : 0, A ? A->n : 0,
            A ? A->nnz : 0, error, max_error, (int)ierr, passed);

    printf("CSR/PETSc %-20s N=%-4d %s\n", problem, N,
           passed ? "OK" : "FALHOU");
    return passed;
}

/* Diferentes condicoes iniciais para os testes dos solvers */
typedef enum
{
    RHS_ONES,         // b = 1, x0 = 0 (problemas modelo)
    KNOWN_SOLUTION,   // b = A*1, x0 = 0 (solucao conhecida)
    EXACT_GUESS,      // b = A*1, x0 = 1
    HOMOGENEOUS      // b = 0, x0 = 1
} TestProblem;

/* TESTE B: comparando nossos solvers com o KSP */
static int compare_solvers(const CSR *A, const char *problem,
                           int N, real gamma, PetscSolverMethod method,
                           PetscBool use_jacobi, int restart,
                           TestProblem test_problem, int expected_iterations,
                           int min_iterations, int test_id,
                           FILE *csv, FILE *history_csv)
{
    const real tol = 1e-8;
    const int max_iter = 20000;
    const real solution_tol = 1e-6;

    const char *method_name = method == PETSC_SOLVER_CG ?
        (use_jacobi ? "PCG" : "CG") :
        (method == PETSC_SOLVER_BICGSTAB ? "BiCGSTAB" : "GMRES");
    const char *pc_name = use_jacobi ? "Jacobi" : "Identity";
    const char *rhs_name = test_problem == RHS_ONES ? "ones" :
        (test_problem == HOMOGENEOUS ? "zero" : "A_times_ones");
    const char *guess_name = (test_problem == EXACT_GUESS ||
                             test_problem == HOMOGENEOUS) ? "ones" : "zero";

    real *b = NULL, *x_ours = NULL, *x_petsc = NULL, *r = NULL;
    real *inv_diag = NULL, *history = NULL, *expected = NULL;

    SolverInfo ours = {.true_residual = NAN};
    PetscSolverInfo reference = {
        .reason = KSP_CONVERGED_ITERATING,
        .true_residual = NAN,
        .matvecs = -1,
        .matvec_seconds = NAN
    };
    SolverStatus status = SOLVER_ERROR;
    PetscErrorCode ierr = PETSC_SUCCESS;
    real residual_ours = NAN, residual_petsc = NAN;
    real difference = NAN, error_ours = NAN, error_petsc = NAN;
    int history_ok = 0, passed = 0;

    if (A == NULL || A->m <= 0 || A->m != A->n || csr_check(A) != 0)
    {
        goto cleanup;
    }

    size_t m = (size_t)A->m;
    size_t history_size = (size_t)max_iter + 1;

    // Alocando os vetores auxiliares
    b        = calloc(m, sizeof(real));
    x_ours   = calloc(m, sizeof(real));
    x_petsc  = calloc(m, sizeof(real));
    r        = calloc(m, sizeof(real));
    inv_diag = calloc(m, sizeof(real));
    expected = calloc(m, sizeof(real));
    history  = malloc(history_size * sizeof(real));

    if (b == NULL || x_ours == NULL || x_petsc == NULL || r == NULL ||
        inv_diag == NULL || expected == NULL || history == NULL)
    {
        ierr = PETSC_ERR_MEM;
        goto cleanup;
    }
    vector_fill(history_size, history, NAN);

    // Inicializando o lado direito e a aproximacao inicial
    if (test_problem == RHS_ONES)
    {
        vector_fill(m, b, 1.0);
    }
    else if (test_problem != HOMOGENEOUS)
    {
        vector_fill(m, expected, 1.0);
        csr_matvec(A, expected, b);
    }
    if (test_problem == EXACT_GUESS || test_problem == HOMOGENEOUS)
    {
        vector_fill(m, x_ours, 1.0);
        vector_fill(m, x_petsc, 1.0);
    }

    if (use_jacobi && jacobi_build(A, inv_diag) != 0)
    {
        goto cleanup;
    }
    const real *preconditioner = use_jacobi ? inv_diag : NULL;
    real initial_residual = true_residual(A, b, x_ours, r);

    // Resolvendo com a nossa implementacao
    switch (method)
    {
        case PETSC_SOLVER_CG:
        {
            if (use_jacobi)
            {
                status = pcg(A, b, x_ours, tol, max_iter,
                             preconditioner, history, &ours);
            }
            else
            {
                status = cg(A, b, x_ours, tol, max_iter, history, &ours);
            }
            break;
        }
        case PETSC_SOLVER_BICGSTAB:
        {
            status = bicgstab(A, b, x_ours, tol, max_iter,
                              preconditioner, history, &ours);
            break;
        }
        case PETSC_SOLVER_GMRES:
        {
            status = gmres(A, b, x_ours, tol, max_iter, restart,
                           preconditioner, history, &ours);
            break;
        }
    }

    // Identificando o teste antes do KSPSolve (util para o monitor do PETSc)
    printf("\nKSP test_id=%d: %s, N=%d, %s, %s, restart=%d\n",
           test_id, problem, N, method_name, pc_name,
           method == PETSC_SOLVER_GMRES ? restart : 0);
    fflush(stdout);

    // Resolvendo com o PETSc utilizando a mesma aproximacao inicial
    ierr = petsc_solve(A, b, x_petsc, tol, max_iter, restart,
                       method, use_jacobi, &reference);

    // Calculando independentemente os residuos verdadeiros
    residual_ours  = true_residual(A, b, x_ours, r);
    residual_petsc = true_residual(A, b, x_petsc, r);
    difference = relative_difference(m, x_petsc, x_ours, r);
    // Para x* = 0, a diferenca absoluta evita dividir por uma norma quase nula
    if (test_problem == HOMOGENEOUS)
    {
        vector_copy(m, x_petsc, r);
        vector_axpy(m, x_ours, r, -1.0);
        difference = vector_norm2(m, r);
    }

    if (test_problem != RHS_ONES)
    {
        error_ours  = relative_difference(m, expected, x_ours, r);
        error_petsc = relative_difference(m, expected, x_petsc, r);
    }

    // Verificando e escrevendo o historico da nossa implementacao
    if (status != SOLVER_ERROR && ours.iterations >= 0 && ours.iterations <= max_iter)
    {
        history_ok = isfinite(history[0]) &&
            fabs(history[0] - initial_residual) <= 1e-12 * (1.0 + fabs(initial_residual));

        for (int k = 0; k <= ours.iterations; ++k)
        {
            fprintf(history_csv, "%d,%d,%.17e\n", test_id, k, history[k]);
            if (!isfinite(history[k]) || history[k] < 0.0)
            {
                history_ok = 0;
            }
        }
        history_ok = history_ok && history[ours.iterations] < tol;
    }

    /* O numero de iteracoes nao precisa coincidir com o PETSc.
     * Verificando a convergencia, os residuos verdadeiros e as solucoes.
     */
    passed = status == SOLVER_CONVERGED && ierr == PETSC_SUCCESS &&
             reference.reason > 0 && history_ok &&
             ours.iterations >= 0 && ours.iterations <= max_iter &&
             reference.iterations >= 0 && reference.iterations <= max_iter &&
             isfinite(ours.true_residual) && ours.true_residual < tol &&
             isfinite(reference.true_residual) && reference.true_residual <= tol &&
             isfinite(residual_ours) && residual_ours < tol &&
             isfinite(residual_petsc) && residual_petsc <= tol &&
             fabs(residual_ours - ours.true_residual) < 1e-12 &&
             fabs(residual_petsc - reference.true_residual) < 1e-12 &&
             isfinite(difference) && difference < solution_tol;

    // Verificando se os vetores possuem apenas componentes finitas
    for (size_t i = 0; i < m; ++i)
    {
        passed = passed && isfinite(x_ours[i]) && isfinite(x_petsc[i]);
    }

    if (test_problem != RHS_ONES)
    {
        passed = passed && isfinite(error_ours) && error_ours < solution_tol &&
                 isfinite(error_petsc) && error_petsc < solution_tol;
    }

    // Validando casos em que conhecemos o numero esperado de iteracoes
    if (expected_iterations >= 0)
    {
        passed = passed && ours.iterations == expected_iterations &&
                 reference.iterations == expected_iterations;
    }
    if (min_iterations > 0)
    {
        passed = passed && ours.iterations >= min_iterations &&
                 reference.iterations >= min_iterations;
    }

    // Verificando a contagem de matvecs de nossa implementacao
    if (status == SOLVER_CONVERGED)
    {
        int k = ours.iterations;
        if (method == PETSC_SOLVER_CG)
        {
            passed = passed && ours.matvecs == k + 2;
        }
        else if (method == PETSC_SOLVER_BICGSTAB)
        {
            passed = passed && ours.full_iterations >= 0 &&
                     ours.full_iterations <= k &&
                     ours.matvecs == k + ours.full_iterations + 2 + ours.residual_restarts;
        }
        else if (k == 0)
        {
            passed = passed && ours.matvecs == 2;
        }
        else
        {
            int ell = restart < A->m ? restart : A->m;
            if (ell > max_iter) ell = max_iter;
            int cycles = ours.matvecs - k - 1;
            passed = passed && cycles >= 1 + (k - 1)/ell && cycles <= k;
        }
    }

cleanup:
    // Escrevendo os resultados mesmo quando algum teste falha
    fprintf(csv, "%d,%s,%d,%.17g,%d,%d,%s,%s,%d,%s,%s,%.17e,%d,"
                 "%d,%d,%d,%.17e,%.17e,%d,%d,%d,%.17e,%.17e,"
                 "%.17e,%.17e,%.17e,%d,%d\n",
            test_id, problem, N, gamma, A ? A->m : 0, A ? A->nnz : 0,
            method_name, pc_name, method == PETSC_SOLVER_GMRES ? restart : 0,
            rhs_name, guess_name, tol, max_iter,
            (int)status, ours.iterations, ours.matvecs, ours.true_residual, residual_ours,
            (int)ierr, (int)reference.reason, (int)reference.iterations,
            reference.true_residual, residual_petsc,
            difference, error_ours, error_petsc, history_ok, passed);

    printf("KSP %-20s N=%-3d %-9s %-8s restart=%-2d iter=%d/%d %s\n",
           problem, N, method_name, pc_name,
           method == PETSC_SOLVER_GMRES ? restart : 0,
           ours.iterations, (int)reference.iterations, passed ? "OK" : "FALHOU");

    // liberando a memoria auxiliar
    free(b);
    free(x_ours);
    free(x_petsc);
    free(r);
    free(inv_diag);
    free(expected);
    free(history);
    return passed;
}

/* Construindo uma matriz retangular para validar o conversor */
static CSR *rectangular_matrix(void)
{
    CSR *A = csr_alloc(2, 3, 4);
    if (A != NULL)
    {
        const int rowptr[] = {0, 2, 4};
        const int colind[] = {0, 2, 0, 1};
        const real val[] = {2.0, -1.0, 3.0, 4.0};
        memcpy(A->rowptr, rowptr, sizeof(rowptr));
        memcpy(A->colind, colind, sizeof(colind));
        memcpy(A->val, val, sizeof(val));
    }
    return A;
}

/* Construindo uma matriz diagonal nao constante
 * Jacobi transforma o operador pre-condicionado na identidade.
 */
static CSR *diagonal_matrix(void)
{
    CSR *A = csr_alloc(3, 3, 3);
    if (A != NULL)
    {
        const int rowptr[] = {0, 1, 2, 3};
        const int colind[] = {0, 1, 2};
        const real val[] = {1.0, 10.0, 100.0};
        memcpy(A->rowptr, rowptr, sizeof(rowptr));
        memcpy(A->colind, colind, sizeof(colind));
        memcpy(A->val, val, sizeof(val));
    }
    return A;
}

/* Registrando os resultados dos testes de parametros invalidos */
static void check_error(const char *name, PetscErrorCode expected,
                        PetscErrorCode received, FILE *csv, TestCount *count)
{
    int passed = received == expected;
    fprintf(csv, "%s,%d,%d,%d\n", name, (int)expected, (int)received, passed);
    printf("Parametros %-30s %s\n", name, passed ? "OK" : "FALHOU");
    register_test(count, passed);
}

/* TESTE C: verificando o tratamento de parametros invalidos
 * Todos esses erros devem ser detectados antes de criar objetos PETSc.
 */
static PetscErrorCode test_invalid_parameters(const CSR *A, FILE *csv,
                                              TestCount *count)
{
    PetscFunctionBeginUser;

    PetscCheck(A != NULL, PETSC_COMM_SELF, PETSC_ERR_MEM,
               "Could not allocate test matrix!");

    const real b[] = {1.0, 10.0, 100.0};
    real x[] = {0.0, 0.0, 0.0};
    PetscSolverInfo info;
    Mat B = NULL;
    PetscErrorCode ierr;
    CSR invalid = *A;
    invalid.m = 0;

    // Evitando que erros esperados interrompam ou poluam a saida dos testes
    PetscCall(PetscPushErrorHandler(PetscReturnErrorHandler, NULL));

    ierr = csr_to_petsc(NULL, &B);
    check_error("csr_null_matrix", PETSC_ERR_ARG_NULL, ierr, csv, count);
    ierr = csr_to_petsc(A, NULL);
    check_error("csr_null_output", PETSC_ERR_ARG_NULL, ierr, csv, count);
    ierr = csr_to_petsc(&invalid, &B);
    check_error("csr_invalid_dimension", PETSC_ERR_ARG_OUTOFRANGE, ierr, csv, count);

    ierr = petsc_solve(NULL, b, x, 1e-8, 20000, 30,
                       PETSC_SOLVER_CG, PETSC_FALSE, &info);
    check_error("solve_null_matrix", PETSC_ERR_ARG_NULL, ierr, csv, count);
    ierr = petsc_solve(A, b, x, 1e-8, 20000, 30,
                       PETSC_SOLVER_CG, PETSC_FALSE, NULL);
    check_error("solve_null_info", PETSC_ERR_ARG_NULL, ierr, csv, count);
    ierr = petsc_solve(&invalid, b, x, 1e-8, 20000, 30,
                       PETSC_SOLVER_CG, PETSC_FALSE, &info);
    check_error("solve_invalid_dimension", PETSC_ERR_ARG_WRONG, ierr, csv, count);
    ierr = petsc_solve(A, b, x, NAN, 20000, 30,
                       PETSC_SOLVER_CG, PETSC_FALSE, &info);
    check_error("solve_invalid_tol", PETSC_ERR_ARG_OUTOFRANGE, ierr, csv, count);
    ierr = petsc_solve(A, b, x, 1e-8, 0, 30,
                       PETSC_SOLVER_CG, PETSC_FALSE, &info);
    check_error("solve_invalid_max_iter", PETSC_ERR_ARG_OUTOFRANGE, ierr, csv, count);
    ierr = petsc_solve(A, b, x, 1e-8, 20000, 0,
                       PETSC_SOLVER_GMRES, PETSC_FALSE, &info);
    check_error("solve_invalid_restart", PETSC_ERR_ARG_OUTOFRANGE, ierr, csv, count);
    ierr = petsc_solve(A, b, x, 1e-8, 20000, 30,
                       (PetscSolverMethod)99, PETSC_FALSE, &info);
    check_error("solve_invalid_method", PETSC_ERR_ARG_WRONG, ierr, csv, count);

    PetscCall(PetscPopErrorHandler());
    PetscFunctionReturn(PETSC_SUCCESS);
}


PetscErrorCode test_petsc(const char *output_dir)
{
    PetscFunctionBeginUser;

    PetscCheck(output_dir != NULL && output_dir[0] != '\0',
               PETSC_COMM_SELF, PETSC_ERR_ARG_NULL,
               "Error: output directory must be informed!");

    // A suite e sequencial: evita que varios processos escrevam nos mesmos CSVs
    PetscMPIInt size;
    PetscCallMPI(MPI_Comm_size(PETSC_COMM_WORLD, &size));
    PetscCheck(size == 1, PETSC_COMM_WORLD, PETSC_ERR_SUP,
               "Run the test suite with one MPI process!");

    PetscCheck(create_output_directory(output_dir) == 0,
               PETSC_COMM_SELF, PETSC_ERR_FILE_OPEN,
               "Could not create output directory: %s", output_dir);

    char version[256];
    PetscCall(PetscGetVersion(version, sizeof(version)));

    // Abrindo os arquivos de resultados
    FILE *matvec_csv = open_output(output_dir, "csr_matvec.csv");
    FILE *solvers_csv = open_output(output_dir, "ksp_comparison.csv");
    FILE *history_csv = open_output(output_dir, "solver_history.csv");
    FILE *errors_csv = open_output(output_dir, "invalid_parameters.csv");
    FILE *summary = open_output(output_dir, "summary.txt");

    if (matvec_csv == NULL || solvers_csv == NULL || history_csv == NULL ||
        errors_csv == NULL || summary == NULL)
    {
        close_output(matvec_csv);
        close_output(solvers_csv);
        close_output(history_csv);
        close_output(errors_csv);
        close_output(summary);
        SETERRQ(PETSC_COMM_SELF, PETSC_ERR_FILE_OPEN, "Error opening result files!");
    }

    fprintf(matvec_csv, "problem,N,gamma,rows,cols,nnz,relative_error,"
                        "max_abs_error,petsc_error,passed\n");
    fprintf(solvers_csv, "test_id,problem,N,gamma,m,nnz,method,preconditioner,restart,"
                         "rhs,x0,tol,max_iter,our_status,our_iterations,our_matvecs,"
                         "our_true_residual,our_recomputed_residual,petsc_error,"
                         "petsc_reason,petsc_iterations,petsc_true_residual,"
                         "petsc_recomputed_residual,solution_difference,"
                         "our_known_solution_error,petsc_known_solution_error,history_ok,passed\n");
    fprintf(history_csv, "test_id,iteration,relative_residual\n");
    fprintf(errors_csv, "test,expected_error,received_error,passed\n");

    fprintf(summary, "PETSc / KSP validation\n%s\n", version);
    fprintf(summary, "MPI processes: %d\n", (int)size);
    fprintf(summary, "tol = 1e-8; max_iter = 20000; gamma = 20\n");
    fprintf(summary, "Validation, not a performance benchmark.\n");
    fprintf(summary, "KSP options may override the wrapper configuration.\n\n");

    TestCount matvec_count = {0, 0};
    TestCount solver_count = {0, 0};
    TestCount error_count = {0, 0};
    PetscErrorCode invalid_test_error = PETSC_SUCCESS;

    const int sizes[] = {1, 2, 4, 8, 32, 64, 128, 256};
    const size_t num_sizes = sizeof(sizes) / sizeof(sizes[0]);
    const real gamma = 20.0;

    /* TESTE A: repetindo os 16 testes originais de conversao */
    printf("\n========================================\n");
    printf("       CSR / PETSc - MATVEC\n");
    printf("========================================\n");

    for (int problem = 0; problem < 2; ++problem)
    {
        for (size_t i = 0; i < num_sizes; ++i)
        {
            int N = sizes[i];
            CSR *A = problem == 0 ? poisson2D(N) : convectionDiffusion2D(N, gamma);
            register_test(&matvec_count, test_matvec(
                A, problem == 0 ? "poisson" : "convection_diffusion",
                N, problem == 0 ? 0.0 : gamma, matvec_csv));
            csr_free(A);
        }
    }

    // Verificando tambem uma matriz retangular
    CSR *A = rectangular_matrix();
    register_test(&matvec_count, test_matvec(A, "rectangular", 0, 0.0, matvec_csv));
    csr_free(A);

    /* TESTE B: repetindo as 10 comparacoes originais (N = 8) */
    printf("\n========================================\n");
    printf("       SOLVERS / PETSc - KSP\n");
    printf("========================================\n");

    const int N = 8;
    const PetscSolverMethod methods[] = {
        PETSC_SOLVER_CG, PETSC_SOLVER_BICGSTAB, PETSC_SOLVER_GMRES
    };
    for (int problem = 0; problem < 2; ++problem)
    {
        const char *name = problem == 0 ? "poisson" : "convection_diffusion";
        real g = problem == 0 ? 0.0 : gamma;
        A = problem == 0 ? poisson2D(N) : convectionDiffusion2D(N, gamma);

        // CG e PCG apenas para o problema SPD
        for (size_t i = problem == 0 ? 0 : 1; i < 3; ++i)
        {
            for (int jacobi = 0; jacobi <= 1; ++jacobi)
            {
                register_test(&solver_count, compare_solvers(
                    A, name, N, g, methods[i], jacobi ? PETSC_TRUE : PETSC_FALSE,
                    30, RHS_ONES, -1, 0, solver_count.total + 1, solvers_csv, history_csv));
            }
        }

        // Forcando reinicializacoes do GMRES com restart menor do que a dimensao
        for (int jacobi = 0; jacobi <= 1; ++jacobi)
        {
            register_test(&solver_count, compare_solvers(
                A, name, N, g, PETSC_SOLVER_GMRES, jacobi ? PETSC_TRUE : PETSC_FALSE,
                5, RHS_ONES, -1, 6, solver_count.total + 1, solvers_csv, history_csv));
        }
        csr_free(A);
    }

    // Jacobi deve produzir convergencia em uma iteracao para A diagonal nao constante
    A = diagonal_matrix();
    for (size_t i = 0; i < 3; ++i)
    {
        for (int jacobi = 0; jacobi <= 1; ++jacobi)
        {
            register_test(&solver_count, compare_solvers(
                A, "diagonal_variable", 0, 0.0, methods[i],
                jacobi ? PETSC_TRUE : PETSC_FALSE, 3, KNOWN_SOLUTION,
                jacobi ? 1 : -1, jacobi ? 0 : 2, solver_count.total + 1,
                solvers_csv, history_csv));
        }
    }

    // Aproximacao inicial exata e sistema homogeneo com aproximacao inicial nao nula
    register_test(&solver_count, compare_solvers(
        A, "exact_initial_guess", 0, 0.0, PETSC_SOLVER_GMRES, PETSC_TRUE,
        3, EXACT_GUESS, 0, 0, solver_count.total + 1, solvers_csv, history_csv));
    register_test(&solver_count, compare_solvers(
        A, "homogeneous", 0, 0.0, PETSC_SOLVER_GMRES, PETSC_TRUE,
        3, HOMOGENEOUS, -1, 0, solver_count.total + 1, solvers_csv, history_csv));

    /* TESTE C: parametros invalidos */
    printf("\n========================================\n");
    printf("         PARAMETROS INVALIDOS\n");
    printf("========================================\n");
    invalid_test_error = test_invalid_parameters(A, errors_csv, &error_count);
    csr_free(A);

    /* RESULTADO FINAL */
    int passed = matvec_count.passed + solver_count.passed + error_count.passed;
    int total = matvec_count.total + solver_count.total + error_count.total;
    int all_passed = passed == total && invalid_test_error == PETSC_SUCCESS && total == 49;

    fprintf(summary, "CSR/MatVec: %d/%d\n", matvec_count.passed, matvec_count.total);
    fprintf(summary, "KSP comparisons: %d/%d\n", solver_count.passed, solver_count.total);
    fprintf(summary, "Invalid parameters: %d/%d\n", error_count.passed, error_count.total);
    fprintf(summary, "Invalid-parameter suite error: %d\n", (int)invalid_test_error);
    fprintf(summary, "Total: %d/%d (expected 49 tests)\n", passed, total);
    fprintf(summary, "Numerical validation: %s\n", all_passed ? "PASS" : "FAIL");
    fprintf(summary, "PETSc residual history is not exposed by petsc_solve().\n");
    fprintf(summary, "Use -ksp_monitor_true_residual for the PETSc iteration log.\n");

    // Verificando se a gravacao dos arquivos foi bem-sucedida
    int io_error = 0;
    io_error |= close_output(matvec_csv);
    io_error |= close_output(solvers_csv);
    io_error |= close_output(history_csv);
    io_error |= close_output(errors_csv);
    io_error |= close_output(summary);

    printf("\n========================================\n");
    printf("            RESULTADO FINAL\n");
    printf("========================================\n");
    printf("CSR/MatVec: %d/%d\n", matvec_count.passed, matvec_count.total);
    printf("KSP: %d/%d\n", solver_count.passed, solver_count.total);
    printf("Parametros invalidos: %d/%d\n", error_count.passed, error_count.total);
    printf("Total: %d/%d (esperado: 49)\n", passed, total);
    printf("Diretorio de saida: %s\n", output_dir);

    PetscCheck(!io_error, PETSC_COMM_SELF, PETSC_ERR_FILE_WRITE,
               "Error writing result files!");
    PetscCheck(all_passed, PETSC_COMM_SELF, PETSC_ERR_PLIB,
               "One or more tests failed; see the result files.");

    printf("Todos os testes passaram.\n");
    PetscFunctionReturn(PETSC_SUCCESS);
}
