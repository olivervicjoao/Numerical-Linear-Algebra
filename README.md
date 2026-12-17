# Numerical Linear Algebra — Trabalho Prático 2

**Álgebra Linear Computacional — UFJF**
**Autor:** João Víctor Costa de Oliveira

Implementação em C17 de métodos iterativos para sistemas lineares esparsos e problemas de autovalores. O módulo CSR tem origem no material fornecido pelo professor. PETSc e LAPACK são utilizados como referências de validação e comparação; os algoritmos iterativos são implementações próprias. A comparação opcional com SLEPc e os pré-condicionadores ILU/IC não integram a campanha.

## Estrutura

| Caminho | Conteúdo |
|---|---|
| `src/`, `include/`, `main.c` | CSR, operações vetoriais, problemas modelo, resolvedores e interface de execução |
| `tests/` | Testes de regressão, instrumentação, validação espectral e experimentos de autovalores |
| `scripts/` | CMake, validação, campanhas e consolidação de CSVs |
| `resources/matrix/` | Inventário e instruções de download das matrizes externas |
| `validation/` | Evidências selecionadas da validação original e complementar |
| `relatorio/` | Scripts de reprodução de tabelas e figuras, dependências e material suplementar |
| `verificar_ambiente.sh` | Conferência complementar de LAPACK e PETSc no macOS |

## Métodos implementados

- GC e GC pré-condicionado; GMRES reiniciado, com duas passagens de Gram–Schmidt modificado; BiCGSTAB com recorrência curta.
- Pré-condicionamento identidade ou Jacobi, à direita no GMRES e BiCGSTAB; GC pré-condicionado para operadores SPD.
- Potência normalizada, potência inversa com deslocamento (GC ou GMRES próprios na resolução interna), Lanczos com reortogonalização completa em duas passagens de MGS. LAPACK `dstev` resolve o problema tridiagonal projetado; `dsyevd` fornece a referência densa.
- Comparação com PETSc KSP (`KSPCG`, `KSPBCGS`, `KSPGMRES`) e com o espectro analítico de Poisson.

## Dependências e compilação

CMake >= 3.18, compilador C17 (Apple Clang no macOS, GCC no Linux), pkg-config, PETSc >= 3.19 com escalares `double` reais e índices `int`, MPI compatível e BLAS/LAPACK/LAPACKE LP64. Recomenda-se PETSc 3.26.1, versão efetivamente usada na campanha. No macOS o CMake procura OpenBLAS via Homebrew; no Linux procura `lapacke`, `lapack` e `blas` via pkg-config. Python 3 é necessário para os scripts de consolidação. A configuração abaixo reproduz as flags da campanha, sem `-ffast-math`.

```sh
cmake -S scripts -B build-o3 -DCMAKE_BUILD_TYPE=Release -DTP_RELEASE_OPT=-O3 -DUSE_SLEPC=OFF
cmake --build build-o3 -j
```

Os executáveis são gerados em `build-o3/`. Executar os comandos deste README a partir da raiz do repositório. O build padrão sem `TP_RELEASE_OPT` usa `-O2`; não combinar resultados de otimizações distintas.

## Matrizes externas

Consultar [resources/matrix/README.md](resources/matrix/README.md) e [inventory.csv](resources/matrix/inventory.csv) para os oito nomes, links de download da SuiteSparse e caminhos exatos. As matrizes **não são distribuídas** no repositório ou no ZIP de código. Os problemas modelo são gerados diretamente em CSR. Pres_Poisson é a matriz externa escolhida para a investigação espectral; a campanha linear usa todas as oito matrizes.

## Validação rápida

Sem matrizes externas, após compilar:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 GOTO_NUM_THREADS=1 OMP_DYNAMIC=FALSE
./build-o3/test_matvec_timing
./build-o3/test_petsc_timing
./build-o3/test_eigenvalues
./build-o3/test_lapack
./build-o3/nla -test validation -output_dir results/validacao_rapida
./build-o3/experiment_eigenvalues results/espectral_smoke smoke
./build-o3/nla -test model -suite smoke -output_dir results/modelo_smoke
```

A regressão `./build-o3/regression_krylov` requer Pres_Poisson e apache1 nos caminhos indicados no inventário. A validação pequena registra 17 testes CSR/MatVec, 22 comparações KSP e 10 testes de parâmetros inválidos. A opção `-ksp_view` deve ser usada na validação, não nos benchmarks. No macOS, com o build disponível, `bash verificar_ambiente.sh` registra a versão LAPACK e a configuração efetiva de KSP em um novo diretório `results/verificacao_relatorio.*`.

A verificação independente de todos os coeficientes dos estênceis para N=4 pode ser repetida com:

```sh
cc -std=c17 -O3 -Iinclude validation/estencil/verificar_estencil.c src/problems.c src/csr.c src/vector.c -lm -o /tmp/tp2_estencil
/tmp/tp2_estencil
```

## Reprodução integral dos experimentos

Com as oito matrizes instaladas, executar em um diretório de trabalho sem resultados anteriores com os mesmos nomes:

```sh
bash scripts/validate_o3.sh
bash scripts/probe_o3.sh 4096
bash scripts/run_final_o3.sh
```

No macOS, a última linha pode ser substituída por `caffeinate -dis /usr/bin/time -p bash scripts/run_final_o3.sh`. Não é necessário executar o comando de compilação separadamente quando se usa `validate_o3.sh`, que também configura e compila. A validação exige Pres_Poisson e apache1; o probe determina a viabilidade do limite de 4096 vetores para o menor extremo de Pres_Poisson. A execução final verifica as flags, os hashes do build e dos arquivos de código e a identidade da matriz do probe. Os scripts recusam reutilizar diretórios existentes: preservar os resultados originais, sem apagar ou editar os arquivos de controle. Uma nova máquina exige nova validação e novo probe, não a reutilização de `PASS.json` do MacBook original.

A execução integral cria `results/validation_o3`, `results/eigenvalues/probe_o3_4096`, `results/eigenvalues/campanha_final_o3` e `results/campanha_final_o3`. A campanha espectral é executada primeiro. A campanha original exigiu aproximadamente 7 h 07 min; o tempo em outros computadores pode diferir substancialmente. Para executar apenas uma etapa, com validação e probe já realizados:

```sh
bash scripts/run_final_o3.sh results/eigenvalues/probe_o3_4096 spectral
# ou, em outra invocação:
bash scripts/run_final_o3.sh results/eigenvalues/probe_o3_4096 krylov
```

A interface `nla` permite também `-test validation|model|external|all`, `-suite core|full|smoke`, `-matrix <nome>` (somente external), `-matrix_dir <caminho>` e `-output_dir <diretorio>`. O modo smoke limita somente os problemas modelo; `-test all -suite smoke` ainda executa todas as matrizes externas. Evitar monitores e alterações de opções KSP durante a medição. Os programas executados diretamente podem sobrescrever CSVs; usar diretórios distintos. Os scripts da campanha já executam `compare_model.py`, `compare_external.py`, `compare_eigenvalues.py` e o verificador espectral.

## Protocolo experimental e resultados

Ambiente original: Apple M5 (10 núcleos), 16 GiB, ARM64; macOS 27.3; AppleClang 21.0.0.21000503; PETSc 3.26.1, Open MPI 5.0.11, OpenBLAS 0.3.34 e LAPACK 3.12.0 (consulta `ilaver`). A execução utiliza um processo e threads BLAS/OpenMP limitadas a uma. Cinco repetições cronometradas e um aquecimento descartado por configuração; utiliza-se a mediana dos tempos. Os registros em `validation/` permitem conferir as versões, a configuração KSP e os hashes da campanha.

- Sistemas modelo: `b=1`, `x0=0`; externas: `b=A*1`, `x0=0`. Tolerância relativa `1e-8` e limite 20000. O resíduo verdadeiro é verificado independentemente ao final. Jacobi não é aplicável em scircuit devido às 84 posições diagonais ausentes; zeros explícitos de boneS01 são preservados.
- O GMRES confirma o resíduo ao fim de cada ciclo; BiCGSTAB confirma candidatos à convergência e reinicia se necessário. Trata-se de uma diferença deliberada em relação ao protocolo literal de parada sem produtos adicionais; os matvecs e tempos associados são contabilizados. PETSc usa MGS sem impor a segunda passagem da implementação própria.
- O tempo de matvec é instrumentado no CSR próprio e obtido pelo delta do evento `MatMult` no PETSc. O preparo do Jacobi próprio é medido separadamente; o do PETSc integra sua chamada. A verificação independente posterior do resíduo não integra o tempo do resolvedor. A instrumentação afeta especialmente ensaios muito curtos.
- `iterations` mantém a contagem nativa; `bicgstab_full_iterations` registra ciclos completos próprios. `residual_restarts` conta reinicializações. Históricos próprios podem conter resíduos recursivos, estimados ou recalculados nos pontos de confirmação. Ciclos completos, históricos e vetores auxiliares internos do PETSc não são inferidos quando indisponíveis.
- Autovalores: resíduo relativo de autopar inferior a `1e-8`; semente fixa 123456789; potência inversa com deslocamento nulo na campanha. Limite geral da base Lanczos 1024, ampliado a 4096 para o extremo inferior de Pres_Poisson original. O escalonamento SPD usa D^(-1/2) A D^(-1/2). Um vetor inicial não recupera todas as multiplicidades.

| Campanha | Execuções | Convergentes | Outros estados |
|---|---:|---:|---|
| Krylov próprio | 640 | 590 | 50 limites |
| PETSc | 640 | 560 | 50 não convergências, 30 falhas na verificação residual |
| Espectral | 165 | 145 | 20 limites esperados no estudo da tolerância interna |

Não convergência é um resultado experimental e não equivale automaticamente a erro de infraestrutura. Os arquivos `*_runs.csv`, `*_medians.csv`, `*_history.csv`, `*_matrices.csv` e `spectral_pairs.csv` preservam os dados individuais. `median_matvec_seconds` e `median_matvec_percentage` são medianas independentes; as demais métricas das tabelas correspondem à repetição de tempo mediano.

## Reprodução das tabelas e figuras do relatório

O relatório PDF é entregue separadamente. Os dados originais encontram-se na pasta `results/` quando fornecida no pacote de entrega, ou podem ser extraídos do backup `campanha_final_o3_resultados.zip` ou regenerados pelo protocolo acima. Não é necessário repetir os ensaios para produzir gráficos. O arquivo `results/` não integra o histórico Git. Para a reprodução gráfica, instalar Python 3.12 e as dependências registradas em `relatorio/requirements.txt`:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r relatorio/requirements.txt
python relatorio/gerar_tabelas.py --results results --output relatorio/reproduzido/tabelas
python relatorio/gerar_figuras.py --results results --matrices resources/matrix --output relatorio/reproduzido/figuras
```

O script de figuras requer as oito matrizes para os padrões de esparsidade. A Figura 1 (estênceis) possui fonte TikZ e PDF em `relatorio/figuras/00_estenceis.*`; para recompilar, usar `(cd relatorio/figuras && pdflatex 00_estenceis.tex)` com TikZ instalado. A figura suplementar de tolerância interna e os CSVs completos também acompanham o código. A tabela de caracterização dos modelos utiliza m=N², nnz=5N²−4N e diagonal 4(N+1)²; a tabela de ambiente usa os registros de validação. O mapeamento das demais tabelas e figuras é o seguinte:

| Elemento do relatório | Fonte/saída |
|---|---|
| Tabelas I e III | Fórmulas do modelo; `validation/campanha_o3/environment.txt` e verificação complementar |
| Tabela II | `matrizes.tex` |
| Tabelas IV–V | `poisson.tex`, `cd.tex` |
| Tabela VI | `crescimento_completo.csv` (ciclos completos próprios do BiCGSTAB) |
| Tabela VII | `restart.tex` |
| Tabela VIII | `krylov_completo.csv`, casos PETSc `RESIDUAL_CHECK_FAILED` e respectivas configurações próprias |
| Tabelas IX–X | `spd.tex`, `nspd.tex` |
| Tabelas XI–XVII | `e1.tex`, `e1_values.tex`, `e2.tex`, `e3.tex`, `e3_values.tex`, `p8.tex`, `p8_values.tex` |
| Figuras 2–5 | `01_esparsidade.pdf`, `02_convergencia_modelos.pdf`, `03_crescimento_iteracoes.pdf`, `04_convergencia_externas.pdf` |
| Figura suplementar | `05_tolerancia_interna.pdf` |

As tabelas foram arredondadas apenas para apresentação; os CSVs preservam a precisão original. Os gráficos de crescimento e os ajustes próprios do BiCGSTAB usam ciclos completos, enquanto os históricos exibem os índices registrados pelo resolvedor.

## Rastreabilidade e versionamento

`validation/campanha_o3/PASS.json` preserva o manifesto original do build e das fontes; os binários e os caminhos absolutos referem-se à máquina original, não a uma nova compilação. `validation/verificacao_relatorio.UZAOMO/` preserva a saída complementar `-ksp_view`, a consulta LAPACK e os CSVs da validação. `validation/estencil/` contém a verificação independente do estêncil. A versão de entrega não distribui matrizes externas, caches de editor, builds, arquivos temporários ou campanhas preliminares. Os dados brutos definitivos podem acompanhar o ZIP de entrega como evidência suplementar, separados do conteúdo versionado. Não substituir os resultados originais por dados de outra campanha.
