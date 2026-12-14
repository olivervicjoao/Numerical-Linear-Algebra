#ifndef TEST_SUITESPARSE_H
#define TEST_SUITESPARSE_H

#include <petscksp.h>

/* Executa os experimentos seriais da SuiteSparse (Partes 1, 4 e 5).
 * O PETSc deve estar inicializado. spd_path deve identificar uma matriz
 * sabidamente SPD; nonsym_path deve identificar uma matriz nao simetrica.
 * Nao convergencia e um resultado experimental, nao um erro de execucao.
 */
PetscErrorCode test_suitesparse(const char *spd_path,
                               const char *nonsym_path,
                               const char *output_dir);

/* Executa uma unica matriz, com nome proprio nos arquivos de saida. */
PetscErrorCode test_suitesparse_matrix(const char *name, const char *path,
                                     PetscBool spd, const char *output_dir);

#endif  // TEST_SUITESPARSE_H
