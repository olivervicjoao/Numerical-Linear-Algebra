#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/o3_common.sh"
basis=${1:-4096}
[[ "$basis" =~ ^[0-9]+$ ]] || fail 'Informe um limite inteiro positivo.'
[[ ${#basis} -le 5 ]] && (( 10#$basis >= 5 && 10#$basis <= 14822 )) || fail 'Limite permitido: 5 a 14822.'
basis=$((10#$basis))
out=${2:-results/eigenvalues/probe_o3_${basis}}
check_build
require_file "$MATRIX"
new_dir "$out"
python3 scripts/check_o3.py matrix-hash "$MATRIX" > "$out/matrix.sha256"
cp "$VALIDATION/PASS.json" "$out/build.json"
# Uma unica execucao, sem aquecimento: nao e benchmark definitivo.
run_logged "$out/console.log" "./$BUILD/experiment_eigenvalues" "$out" probe "$MATRIX" "$basis" 1
python3 scripts/compare_eigenvalues.py "$out" | tee "$out/compare.log"
if python3 scripts/check_o3.py probe "$out" > "$out/basis.tmp"; then
    mv "$out/basis.tmp" "$out/PASS.basis"
    printf '\nProbe -O3: PASS (base maxima %s)\n' "$(cat "$out/PASS.basis")"
else
    rm -f "$out/basis.tmp"
    fail "Probe sem convergencia; os CSVs foram preservados em $out. Nao inicie a campanha final."
fi
