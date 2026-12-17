#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/o3_common.sh"
require_file "$MATRIX"
require_file resources/matrix/SPD/apache1.mtx
new_dir "$VALIDATION"
run_logged "$VALIDATION/configure.log" cmake -S scripts -B "$BUILD" \
    -DCMAKE_BUILD_TYPE=Release -DTP_RELEASE_OPT=-O3 -DUSE_SLEPC=OFF
run_logged "$VALIDATION/build.log" cmake --build "$BUILD" -j
python3 scripts/check_o3.py flags "$BUILD" | tee "$VALIDATION/flags.log"
cp "$BUILD/compile_commands.json" "$VALIDATION/compile_commands.json"
# Dados para a metodologia do relatorio (sem numero de serie).
{
    date -u
    uname -srm
    if [[ $(uname -s) == Darwin ]]; then
        sw_vers
        sysctl hw.model hw.memsize hw.ncpu machdep.cpu.brand_string 2>/dev/null || true
        if command -v brew >/dev/null; then brew list --versions petsc openblas open-mpi || true; fi
    elif command -v lscpu >/dev/null; then
        lscpu
        grep MemTotal /proc/meminfo || true
    fi
    cmake --version
    python3 --version
    printf 'OPENBLAS_NUM_THREADS=%s OMP_NUM_THREADS=%s GOTO_NUM_THREADS=%s OMP_DYNAMIC=%s\n' \
        "$OPENBLAS_NUM_THREADS" "$OMP_NUM_THREADS" "$GOTO_NUM_THREADS" "$OMP_DYNAMIC"
    git rev-parse HEAD 2>/dev/null || true
    git status --short 2>/dev/null || true
} > "$VALIDATION/environment.txt"
for test in test_matvec_timing test_petsc_timing regression_krylov test_eigenvalues test_lapack; do
    run_logged "$VALIDATION/$test.log" "./$BUILD/$test"
done
run_logged "$VALIDATION/ksp_validation.log" "./$BUILD/nla" -test validation -output_dir "$VALIDATION"
mkdir "$VALIDATION/smoke"
run_logged "$VALIDATION/smoke/console.log" "./$BUILD/experiment_eigenvalues" "$VALIDATION/smoke" smoke
python3 scripts/compare_eigenvalues.py "$VALIDATION/smoke" | tee "$VALIDATION/smoke/compare.log"
python3 scripts/check_o3.py smoke "$VALIDATION/smoke" | tee "$VALIDATION/smoke/check.log"
python3 scripts/check_o3.py fingerprint "$BUILD" > "$VALIDATION/PASS.tmp"
mv "$VALIDATION/PASS.tmp" "$VALIDATION/PASS.json"
printf '\nValidation -O3: PASS\n'
