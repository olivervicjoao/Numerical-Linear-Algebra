# Numerical Linear Algebra — TP2 (ALC)

Implementação em C17 de métodos de Krylov para sistemas esparsos. O módulo CSR (`csr.c`, `csr.h`) é fornecido pelo professor. PETSc é usado como referência, não como implementação própria. A parte de autovalores ainda será implementada; ILU(0) e SLEPc são extensões opcionais.

## Dependências e compilação

CMake >= 3.18, compilador C17 (Apple Clang no macOS e GCC no Linux, conforme `scripts/CMakeLists.txt`), pkg-config, PETSc >= 3.19 com escalares reais double e índices int, MPI compatível, BLAS/LAPACK/LAPACKE LP64. No macOS o CMake procura OpenBLAS via Homebrew; no Linux procura `lapacke`, `lapack` e `blas` via pkg-config. O código atual não exige SLEPc. Python 3 (biblioteca padrão) para consolidação dos CSVs.

Na raiz do repositório:

```sh
cmake -S scripts -B build-release -DCMAKE_BUILD_TYPE=Release -DUSE_SLEPC=OFF
cmake --build build-release -j
```

## Testes

```sh
mkdir -p results/krylov_check
./build-release/test_matvec_timing > results/krylov_check/matvec_timing.csv
./build-release/test_petsc_timing > results/krylov_check/petsc_timing.csv
./build-release/nla -test validation -output_dir results/krylov_check
./build-release/regression_krylov > results/krylov_check/regression.log 2>&1
```

A regressão completa usa as matrizes Pres_Poisson e apache1; execute da raiz com os arquivos de entrada nos caminhos esperados por `tests/regression_krylov.c`. Veja [as instruções de download](resources/matrix/README.md).

## Verificação rápida da exportação (smoke)

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 ./build-release/nla -test model -suite smoke -output_dir results/krylov_check
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 ./build-release/nla -test external -matrix epb1 -output_dir results/krylov_check
python3 scripts/compare_model.py results/krylov_check/model/smoke
python3 scripts/compare_external.py results/krylov_check/suitesparse
```

O modo smoke usa N=8, com 18 comparações, 180 execuções registradas e 36 aquecimentos excluídos. epb1 produz 4 comparações, 40 execuções registradas e 8 aquecimentos. O script externo avisa que as outras sete matrizes não foram executadas e retorna 1, mas gera o CSV parcial normalmente. O modo smoke se aplica apenas aos problemas modelo: `-test all -suite smoke` ainda executaria todas as matrizes externas. Não há ajuste de crescimento no smoke, pois há apenas uma malha.

## Campanha de desempenho (Linux ao final do trabalho)

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 ./build-release/nla -test all -suite full -output_dir results/campanha_final
python3 scripts/compare_model.py results/campanha_final/model/full
python3 scripts/compare_external.py results/campanha_final/suitesparse
```

Use um processo MPI e não ative monitores nem sobrescreva as opções de KSP durante o benchmark. `-suite core` contém os casos obrigatórios de modelo e `-suite full` inclui os complementares. `-test external -matrix <nome>` executa uma matriz; `-matrix_dir <caminho>` muda o diretório de entrada. O programa cria os diretórios de saída e sobrescreve arquivos da mesma campanha, portanto preserve os resultados anteriores em diretórios distintos.

## Metodologia e CSVs

- Tolerância relativa 1e-8, limite de 20000 iterações. Modelos: b=1; externas: b=A*1, x0=0. GMRES usa MGS com uma segunda passagem; BiCGSTAB verifica o resíduo verdadeiro quando a recorrência indica convergência e reinicia se necessário. Essas verificações adicionais são contabilizadas e devem ser explicadas diante do critério do enunciado (resíduo disponível no método, sem matvec adicional por iteração).
- Uma resolução de aquecimento por configuração e implementação, seguida de cinco resoluções registradas. A linha de mediana corresponde à execução com tempo total mediano. Os campos `median_matvec_seconds` e `median_matvec_percentage` são medianas independentes das cinco repetições (NA se alguma medição for indisponível).
- `matvecs` e `matvec_seconds`: contagem e tempo acumulado de produtos dentro do solver, inclusive verificações de resíduo; excluem verificação independente do experimento e preparação de b. PETSc usa o delta do evento MatMult. `matvec_percentage = 100 * matvec_seconds / seconds`.
- `seconds` mede a chamada completa; o setup do Jacobi próprio é medido separadamente, e o setup do PETSc entra no seu tempo total. Esta assimetria deve ser explicitada ao comparar desempenho. A instrumentação tem overhead; valores muito pequenos podem ser zero pela resolução do relógio.
- `iterations` mantém a contagem nativa; `bicgstab_full_iterations` conta os ciclos completos da implementação própria, `residual_restarts` conta reinicializações. Os campos não medidos/não aplicáveis (incluindo ciclos completos do PETSc) usam NA. `RESIDUAL_CHECK_FAILED`, `MAX_ITER` e `PETSC_NOT_CONVERGED` são resultados experimentais, não necessariamente falhas de execução.
- `*_runs.csv`: repetições; `*_medians.csv`: medianas; `*_history.csv`: histórico próprio; `*_matrices.csv`: caracterização; `*_summary.txt`: metodologia. Os scripts geram comparações e, para a campanha completa de modelos, `model_growth.csv`. Os gráficos e tabelas definitivos serão elaborados a partir dos dados da campanha Linux.

## Organização e Git

Versione `src/`, `include/`, `scripts/`, `tests/`, `main.c`, `README.md`, `.gitignore`, `.clang-format`, documentação do trabalho e a pequena matriz sintética de teste. Não versione builds, logs, resultados brutos, ZIPs locais nem matrizes externas. Os scripts, testes e configurações tornam os dados reproduzíveis. Preserve os resultados preliminares e definitivos localmente ou em um arquivo separado. Não exclua arquivos já rastreados sem conferir `git ls-files`.
