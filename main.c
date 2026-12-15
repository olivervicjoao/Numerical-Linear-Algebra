#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "test_petsc.h"
#include "test_model_problems.h"
#include "test_suitesparse.h"

/* Matrizes externas da campanha experimental.
 * A classificacao SPD foi obtida na SuiteSparse.
 * A ordem de execucao privilegia as matrizes menores.
 */
typedef struct
{
    const char *name;
    PetscBool spd;
} ExternalMatrix;

static const ExternalMatrix matrices[] = {
    {"epb1", PETSC_FALSE},
    {"Pres_Poisson", PETSC_TRUE},
    {"epb2", PETSC_FALSE},
    {"apache1", PETSC_TRUE},
    {"epb3", PETSC_FALSE},
    {"boneS01", PETSC_TRUE},
    {"scircuit", PETSC_FALSE},
    {"apache2", PETSC_TRUE}
};

static void usage(void)
{
    fprintf(stderr,
        "Usage: ./nla -output_dir <directory> [-test all|validation|model|external]\n"
        "       [-suite core|full|smoke] [-matrix_dir <directory>] [-matrix <name>]\n"
        "Default: -test all -suite full -matrix_dir resources/matrix\n"
        "-matrix can only be used with -test external.\n");
}

/* Montando caminhos e verificando se o buffer e suficiente. */
static int make_path(char *dest, size_t capacity,
                     const char *base, const char *suffix)
{
    int n = snprintf(dest, capacity, "%s/%s", base, suffix);
    return n < 0 || (size_t)n >= capacity;
}

/* Registrando o primeiro erro, mas permitindo executar os outros grupos. */
static void record_result(const char *name, PetscErrorCode code,
                          PetscErrorCode *first_error)
{
    printf("\n%s: %s (code=%d)\n", name,
           code == PETSC_SUCCESS ? "COMPLETED" : "ERROR", (int)code);
    fflush(stdout);
    if (code != PETSC_SUCCESS && *first_error == PETSC_SUCCESS)
        *first_error = code;
}

int main(int argc, char **argv)
{
    PetscErrorCode ierr = PetscInitialize(&argc, &argv, NULL, NULL);
    if (ierr != PETSC_SUCCESS) return EXIT_FAILURE;

    char output_dir[PETSC_MAX_PATH_LEN] = {0};
    char matrix_dir[PETSC_MAX_PATH_LEN] = {0};
    char test[32] = {0}, suite[32] = {0}, selected[100] = {0};
    PetscBool informed = PETSC_FALSE;
    PetscBool set = PETSC_FALSE;

    // Obtendo os parametros da linha de comando
    ierr = PetscOptionsGetString(NULL, NULL, "-output_dir", output_dir,
                                 sizeof(output_dir), &informed);
    if (ierr == PETSC_SUCCESS)
    {
        ierr = PetscOptionsGetString(NULL, NULL, "-test", test, sizeof(test), &set);
        if (!set) strcpy(test, "all");
    }
    if (ierr == PETSC_SUCCESS)
    {
        ierr = PetscOptionsGetString(NULL, NULL, "-suite", suite, sizeof(suite), &set);
        if (!set) strcpy(suite, "full");
    }
    if (ierr == PETSC_SUCCESS)
    {
        ierr = PetscOptionsGetString(NULL, NULL, "-matrix_dir", matrix_dir,
                                     sizeof(matrix_dir), &set);
        if (!set) strcpy(matrix_dir, "resources/matrix");
    }
    if (ierr == PETSC_SUCCESS)
        ierr = PetscOptionsGetString(NULL, NULL, "-matrix", selected,
                                     sizeof(selected), &set);

    if (ierr != PETSC_SUCCESS) goto finish;

    int all = strcmp(test, "all") == 0;
    int validation = strcmp(test, "validation") == 0;
    int model = strcmp(test, "model") == 0;
    int external = strcmp(test, "external") == 0;
    int full = strcmp(suite, "full") == 0;
    int smoke = strcmp(suite, "smoke") == 0;
    size_t count = sizeof(matrices) / sizeof(matrices[0]);

    if (!informed || !output_dir[0] || !matrix_dir[0] ||
        !(all || validation || model || external) ||
        !(full || smoke || strcmp(suite, "core") == 0) ||
        (selected[0] && !external))
    {
        usage();
        ierr = PETSC_ERR_ARG_WRONG;
        goto finish;
    }

    // Verificando se a matriz selecionada existe na lista
    if (selected[0])
    {
        size_t i;
        for (i = 0; i < count; ++i)
            if (strcmp(matrices[i].name, selected) == 0) break;
        if (i == count)
        {
            fprintf(stderr, "Error: unknown matrix %s\n", selected);
            ierr = PETSC_ERR_ARG_WRONG;
            goto finish;
        }
    }

    PetscMPIInt mpi_size;
    if (MPI_Comm_size(PETSC_COMM_WORLD, &mpi_size) != 0 || mpi_size != 1)
    {
        fprintf(stderr, "Error: run with one MPI process!\n");
        ierr = PETSC_ERR_SUP;
        goto finish;
    }

    // Verificando todos os arquivos de entrada antes de iniciar a campanha
    if (all || external)
    {
        for (size_t i = 0; i < count; ++i)
        {
            if (selected[0] && strcmp(selected, matrices[i].name) != 0) continue;
            char suffix[128], path[PETSC_MAX_PATH_LEN];
            snprintf(suffix, sizeof(suffix), "%s/%s.mtx",
                     matrices[i].spd ? "SPD" : "NSPD", matrices[i].name);
            if (make_path(path, sizeof(path), matrix_dir, suffix))
            {
                ierr = PETSC_ERR_ARG_WRONG;
                goto finish;
            }
            FILE *input = fopen(path, "r");
            if (!input)
            {
                fprintf(stderr, "Error opening matrix: %s\n", path);
                ierr = PETSC_ERR_FILE_OPEN;
                goto finish;
            }
            fclose(input);
        }
    }

    char dir[PETSC_MAX_PATH_LEN];
    PetscErrorCode code;

    // Executando a suite de validacao do modulo KSP
    if (all || validation)
    {
        if (make_path(dir, sizeof(dir), output_dir, "ksp/validation"))
        { ierr = PETSC_ERR_ARG_WRONG; goto finish; }
        code = test_petsc(dir);
        record_result("KSP validation", code, &ierr);
    }

    // Executando os problemas modelo
    if (all || model)
    {
        if (make_path(dir, sizeof(dir), output_dir, smoke ? "model/smoke" : (full ? "model/full" : "model/core")))
        { ierr = PETSC_ERR_ARG_WRONG; goto finish; }
        code = smoke ? test_model_smoke(dir) : test_model_problems(dir, full ? PETSC_TRUE : PETSC_FALSE);
        record_result("Model experiments", code, &ierr);
    }

    // Executando todas as matrizes externas, uma por vez
    if (all || external)
    {
        for (size_t i = 0; i < count; ++i)
        {
            if (selected[0] && strcmp(selected, matrices[i].name) != 0) continue;
            char suffix[128], path[PETSC_MAX_PATH_LEN];
            const char *kind = matrices[i].spd ? "SPD" : "NSPD";
            snprintf(suffix, sizeof(suffix), "%s/%s.mtx", kind, matrices[i].name);
            if (make_path(path, sizeof(path), matrix_dir, suffix))
            { ierr = PETSC_ERR_ARG_WRONG; goto finish; }
            snprintf(suffix, sizeof(suffix), "suitesparse/%s/%s", kind, matrices[i].name);
            if (make_path(dir, sizeof(dir), output_dir, suffix))
            { ierr = PETSC_ERR_ARG_WRONG; goto finish; }
            code = test_suitesparse_matrix(matrices[i].name, path, matrices[i].spd, dir);
            record_result(matrices[i].name, code, &ierr);
        }
    }

finish:
    {
        PetscErrorCode finalize_error = PetscFinalize();
        return (ierr == PETSC_SUCCESS && finalize_error == PETSC_SUCCESS) ?
               EXIT_SUCCESS : EXIT_FAILURE;
    }
}
