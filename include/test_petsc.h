#ifndef TEST_PETSC_H
#define TEST_PETSC_H

#include <petscksp.h>

/* Executa a suite de validacao sequencial do modulo petsc_wrapper.
 * O PETSc deve estar inicializado. A funcao cria o diretorio de saida
 * e sobrescreve apenas os arquivos de resultados desta suite.
 * Retorna PETSC_SUCCESS se todos os testes e gravacoes forem aprovados.
 */
PetscErrorCode test_petsc(const char *output_dir);

#endif  // TEST_PETSC_H
