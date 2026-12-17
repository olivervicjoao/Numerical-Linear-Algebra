#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/o3_common.sh"
probe=${1:-results/eigenvalues/probe_o3_4096}
mode=${2:-all}
[[ "$mode" == all || "$mode" == spectral || "$mode" == krylov ]] || fail 'Modo: all|spectral|krylov'
check_build
require_file "$probe/PASS.basis"
require_file "$MATRIX"
cmp -s "$probe/build.json" "$VALIDATION/PASS.json" || fail 'Probe pertence a outro build.'
cmp -s "$probe/matrix.sha256" <(python3 scripts/check_o3.py matrix-hash "$MATRIX") || fail 'Matriz mudou desde o probe.'
basis=$(python3 scripts/check_o3.py probe "$probe")
[[ "$basis" == "$(cat "$probe/PASS.basis")" ]] || fail 'Limite do probe inconsistente.'
KSP=results/campanha_final_o3
EIGEN=results/eigenvalues/campanha_final_o3
if [[ "$mode" != spectral ]]; then
    for name in Pres_Poisson apache1 apache2 boneS01; do require_file "resources/matrix/SPD/$name.mtx"; done
    for name in epb1 epb2 epb3 scircuit; do require_file "resources/matrix/NSPD/$name.mtx"; done
    [[ ! -e "$KSP" ]] || fail "Diretorio ja existe: $KSP"
fi
if [[ "$mode" != krylov ]]; then
    [[ ! -e "$EIGEN" ]] || fail "Diretorio ja existe: $EIGEN"
fi
# Primeiro a campanha espectral: evita gastar horas em Krylov se houver
# alguma pendencia numerica adicional nas configuracoes espectrais.
if [[ "$mode" != krylov ]]; then
    new_dir "$EIGEN"
    cp "$VALIDATION/PASS.json" "$EIGEN/build.json"
    cp "$probe/matrix.sha256" "$EIGEN/matrix.sha256"
    cp "$probe/PASS.basis" "$EIGEN/external_min_basis.txt"
    run_logged "$EIGEN/console.log" "./$BUILD/experiment_eigenvalues" "$EIGEN" full "$MATRIX" 1024 5 "$basis"
    python3 scripts/compare_eigenvalues.py "$EIGEN" | tee "$EIGEN/compare.log"
    python3 scripts/check_o3.py full "$EIGEN" | tee "$EIGEN/check.log"
    touch "$EIGEN/PASS"
fi
if [[ "$mode" != spectral ]]; then
    new_dir "$KSP"
    cp "$VALIDATION/PASS.json" "$KSP/build.json"
    run_logged "$KSP/console.log" "./$BUILD/nla" -test all -suite full -output_dir "$KSP"
    python3 scripts/compare_model.py "$KSP/model/full" | tee "$KSP/compare_model.log"
    python3 scripts/compare_external.py "$KSP/suitesparse" | tee "$KSP/compare_external.log"
    touch "$KSP/COMPLETED"
fi
printf '\nCampanha solicitada: concluida. Preserve os CSVs e logs.\n'
