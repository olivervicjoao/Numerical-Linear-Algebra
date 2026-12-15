#include <math.h>
#include <petsclog.h>

#include "../include/petsc_wrapper.h"

PetscErrorCode csr_to_petsc(const CSR *A, Mat *B)
{
    PetscFunctionBeginUser;

    /*
     * Verifica os parâmetros de entrada
     *      Os ponteiros devem ser válidos
     *      A deve possuir dimensões positivas
     *      A estrutura CSR deve ser válida
    */

    PetscCheck(A != NULL && B != NULL, PETSC_COMM_SELF, PETSC_ERR_ARG_NULL, "Error: pointers must be valid!");

    PetscCheck(A->m > 0 && A->n > 0, PETSC_COMM_SELF, PETSC_ERR_ARG_OUTOFRANGE, "Error: invalid matrix dimensions!");

    PetscCheck(csr_check(A) == 0, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, "Error: invalid CSR matrix!");

    /*
     * Criando a matriz do PETSc utilizando os arrays
     * da nossa estrutura CSR.
     *
     * Os arrays não são copiados, portanto A deve
     * permanecer válida enquanto B estiver sendo utilizada.
    */

    PetscCall(MatCreateSeqAIJWithArrays(PETSC_COMM_SELF, A->m, A->n, A->rowptr, A->colind, A->val, B));

    PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode
petsc_solve(const CSR *A, const real *b, real *x, real tol, int max_iter, int restart, PetscSolverMethod method, PetscBool use_jacobi, PetscSolverInfo *info)
{
    PetscFunctionBeginUser;

    /*
     * Verifica os parâmetros de entrada
     *      A deve ser quadrada e possuir dimensão positiva
     *      tol deve pertencer ao intervalo (0, 1)
     *      max_iter deve ser positivo
     *      restart deve ser positivo para o GMRES
     *      Os ponteiros devem ser válidos
    */

    PetscCheck(A != NULL && b != NULL && x != NULL && info != NULL, PETSC_COMM_SELF, PETSC_ERR_ARG_NULL, "Error: pointers must be valid!");

    PetscCheck(A->m == A->n && A->m > 0, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, "Error: A must be a square matrix!");

    PetscCheck(tol > 0.0 && tol < 1.0 && isfinite(tol), PETSC_COMM_SELF, PETSC_ERR_ARG_OUTOFRANGE, "Error: tol must be finite and between 0 and 1!");

    PetscCheck(max_iter > 0, PETSC_COMM_SELF, PETSC_ERR_ARG_OUTOFRANGE, "Error: max iter must be positive!");

    PetscCheck(method == PETSC_SOLVER_CG || method == PETSC_SOLVER_BICGSTAB || method == PETSC_SOLVER_GMRES,
               PETSC_COMM_SELF,
               PETSC_ERR_ARG_WRONG,
               "Error: invalid solver method!");

    if (method == PETSC_SOLVER_GMRES)
    {
        PetscCheck(restart > 0, PETSC_COMM_SELF, PETSC_ERR_ARG_OUTOFRANGE, "Error: restart must be positive!");
    }

    // Inicialização das informações da execução
    info->iterations    = 0;
    info->reason        = KSP_CONVERGED_ITERATING;
    info->true_residual = NAN;
    info->matvecs       = -1;
    info->matvec_seconds = NAN;

    // Calculando a norma do lado direito
    real norm_b = vector_norm2((size_t)A->m, b);

    PetscCheck(isfinite(norm_b), PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, "Error: invalid norm of b!");

    // Inicializando as tolerâncias
    real rel_tol = tol;
    real abs_tol = 0.0;
    real div_tol = 1e30;

    /*
     * Tratamento de sistemas homogêneos
     *
     * Quando b = 0, utilizamos o resíduo absoluto
     * como critério de parada, assim como nos
     * nossos métodos iterativos.
    */

    if (norm_b == 0.0)
    {
        norm_b = 1.0;

        rel_tol = 0.0;
        abs_tol = tol;
    }

    /*
     * Declarando as estruturas do PETSc
     *      B: matriz no formato AIJ
     *      rhs: lado direito do sistema
     *      sol: aproximação inicial e solução
     *      r: resíduo verdadeiro
     *      ksp: contexto do método iterativo
     *      pc: contexto do pre-condicionador
    */

    Mat B;
    Vec rhs, sol, r;
    KSP ksp;
    PC  pc;

    // Ativando o profiler nativo. Chamadas repetidas sao permitidas.
    // O projeto executa sequencialmente, com um unico processo MPI.
#if defined(PETSC_USE_LOG)
    PetscCall(PetscLogDefaultBegin());
#endif

    // Criando a matriz do PETSc (registra os eventos da classe Mat)
    PetscCall(csr_to_petsc(A, &B));

    // Criando os vetores utilizando nossos arrays
    PetscCall(VecCreateSeqWithArray(PETSC_COMM_SELF, 1, A->m, b, &rhs));

    PetscCall(VecCreateSeqWithArray(PETSC_COMM_SELF, 1, A->m, x, &sol));

    // Criando um vetor auxiliar para o resíduo verdadeiro
    PetscCall(VecDuplicate(rhs, &r));

    // Criando o contexto do método iterativo
    PetscCall(KSPCreate(PETSC_COMM_SELF, &ksp));

    // Associando a matriz ao método iterativo
    PetscCall(KSPSetOperators(ksp, B, B));

    /*
     * Selecionando o método iterativo
     *
     * Para o CG utilizamos PC_LEFT.
     * Para BiCGSTAB e GMRES utilizamos PC_RIGHT.
    */

    switch (method)
    {
        case PETSC_SOLVER_CG:
        {
            PetscCall(KSPSetType(ksp, KSPCG));
            PetscCall(KSPSetPCSide(ksp, PC_LEFT));

            break;
        }

        case PETSC_SOLVER_BICGSTAB:
        {
            PetscCall(KSPSetType(ksp, KSPBCGS));
            PetscCall(KSPSetPCSide(ksp, PC_RIGHT));

            break;
        }

        case PETSC_SOLVER_GMRES:
        {
            PetscCall(KSPSetType(ksp, KSPGMRES));
            PetscCall(KSPSetPCSide(ksp, PC_RIGHT));

            // Limitando a dimensão do espaço de Krylov
            PetscInt ell = restart;

            if (ell > A->m)
            {
                ell = A->m;
            }

            if (ell > max_iter)
            {
                ell = max_iter;
            }

            // Configurando a reinicialização
            PetscCall(KSPGMRESSetRestart(ksp, ell));

            // Utilizando Gram-Schmidt modificado
#if PETSC_VERSION_GE(3, 26, 0)
            PetscCall(KSPOrthogonalizationSet(ksp, KSPOrthogonalizationModifiedGramSchmidt));
#else
            PetscCall(KSPGMRESSetOrthogonalization(ksp, KSPGMRESModifiedGramSchmidtOrthogonalization));
#endif

            break;
        }
    }

    // Obtendo o contexto do pre-condicionador
    PetscCall(KSPGetPC(ksp, &pc));

    // Selecionando o pre-condicionador
    if (use_jacobi)
    {
        PetscCall(PCSetType(pc, PCJACOBI));

        PetscCall(PCJacobiSetType(pc, PC_JACOBI_DIAGONAL));
    }
    else
    {
        PetscCall(PCSetType(pc, PCNONE));
    }

    // Utilizando a norma do resíduo não pre-condicionado
    PetscCall(KSPSetNormType(ksp, KSP_NORM_UNPRECONDITIONED));

    /*
     * Configurando as tolerâncias do método iterativo
     *
     * Para os experimentos do trabalho:
     *      rtol   = 1e-8
     *      atol   = 0
     *      divtol = 1e30
     *      max_it = 20000
     *
     * Utilizando o mesmo critério de resíduo relativo
     * dos nossos métodos iterativos:
     *
     *      ||r|| / ||b|| < tol
     *
     * Para sistemas homogêneos utilizamos
     * a tolerância absoluta.
    */

    PetscCall(KSPSetTolerances(ksp, rel_tol, abs_tol, div_tol, max_iter));

    // Utilizando a aproximação inicial fornecida pelo usuário
    PetscCall(KSPSetInitialGuessNonzero(ksp, PETSC_TRUE));

    /*
     * Permitindo configurar o PETSc pela linha de comando
     *
     * Algumas opções úteis:
     *      -ksp_view
     *      -ksp_converged_reason
     *      -ksp_monitor
     *      -ksp_monitor_true_residual
     *
     * As opções fornecidas pela linha de comando
     * podem sobrescrever as configurações anteriores.
    */

    PetscCall(KSPSetFromOptions(ksp));

    // Estatisticas acumuladas antes da resolucao.
    // PETSC_DETERMINE seleciona o estagio de logging atual.
#if defined(PETSC_USE_LOG)
    PetscLogEvent matmult_event = -1;
    PetscEventPerfInfo before = {0}, after = {0};

    PetscCall(PetscLogEventGetId("MatMult", &matmult_event));
    if (matmult_event >= 0)
    {
        PetscCall(PetscLogEventGetPerfInfo(PETSC_DETERMINE, matmult_event, &before));
    }
#endif

    // Resolvendo o sistema linear
    PetscCall(KSPSolve(ksp, rhs, sol));

    // Obtendo o número de iterações
    PetscCall(KSPGetIterationNumber(ksp, &info->iterations));

    // Obtendo o motivo da finalização do método iterativo
    PetscCall(KSPGetConvergedReason(ksp, &info->reason));

    /*
     * Calculando o resíduo verdadeiro ao final
     *
     *      r = b - A * x
    */

    PetscCall(MatMult(B, sol, r));

    PetscCall(VecAYPX(r, -1.0, rhs));

    PetscReal residual;

    PetscCall(VecNorm(r, NORM_2, &residual));

    info->true_residual = residual / norm_b;

    // Incluindo o MatMult utilizado para verificar o residuo verdadeiro.
    // A diferenca exclui os eventos das resolucoes anteriores.
#if defined(PETSC_USE_LOG)
    if (matmult_event >= 0)
    {
        PetscCall(PetscLogEventGetPerfInfo(PETSC_DETERMINE, matmult_event, &after));

        // Deve haver pelo menos um evento: o MatMult final acima.
        // Se o logging estiver desativado, mantemos -1 e NAN.
        if (after.count > before.count)
        {
            real elapsed = (real)(after.time - before.time);
            if (isfinite(elapsed) && elapsed >= 0.0)
            {
                info->matvecs = (PetscInt)(after.count - before.count);
                info->matvec_seconds = elapsed;
            }
        }
    }
#endif

    /*
     * A solução já está armazenada em x, pois sol
     * utiliza diretamente a memória fornecida pelo usuário.
    */

    // Destruindo as estruturas do PETSc
    PetscCall(KSPDestroy(&ksp));

    PetscCall(VecDestroy(&r));
    PetscCall(VecDestroy(&rhs));
    PetscCall(VecDestroy(&sol));

    PetscCall(MatDestroy(&B));

    PetscFunctionReturn(PETSC_SUCCESS);
}
