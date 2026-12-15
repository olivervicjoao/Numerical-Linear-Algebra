#ifndef TEST_MODEL_PROBLEMS_H
#define TEST_MODEL_PROBLEMS_H

#include <petscksp.h>

/* PETSc deve estar inicializado; extended ativa experimentos complementares. */
PetscErrorCode test_model_problems(const char *output_dir, PetscBool extended);

/* Validacao da exportacao, com N=8. */
PetscErrorCode test_model_smoke(const char *output_dir);

#endif  // TEST_MODEL_PROBLEMS_H
