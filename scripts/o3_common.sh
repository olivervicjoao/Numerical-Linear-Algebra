#!/usr/bin/env bash
# Funcoes compartilhadas pelos scripts de validacao e campanha.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
BUILD=build-o3
VALIDATION=results/validation_o3
MATRIX=resources/matrix/SPD/Pres_Poisson.mtx
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export GOTO_NUM_THREADS=1
export OMP_DYNAMIC=FALSE

fail() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
new_dir() {
    [[ ! -e "$1" ]] || fail "Diretorio ja existe: $1. Preserve ou renomeie antes de repetir."
    mkdir -p "$1"
}
require_file() { [[ -s "$1" ]] || fail "Arquivo ausente ou vazio: $1"; }
run_logged() {
    local log=$1
    shift
    printf '\n>>> %s\n' "$*" | tee -a "$log"
    /usr/bin/time -p "$@" 2>&1 | tee -a "$log"
}
check_build() {
    require_file "$VALIDATION/PASS.json"
    python3 scripts/check_o3.py flags "$BUILD"
    cmp -s "$VALIDATION/PASS.json" <(python3 scripts/check_o3.py fingerprint "$BUILD") ||
        fail 'Build/fontes mudaram desde a validacao; refaca a validacao.'
}
