#!/usr/bin/env bash
# Executar na raiz do repositório da campanha original (MacBook).
# Não recompila e não repete a campanha; somente validação pequena e consulta de versão.
set -euo pipefail
cd "${1:-.}"
[[ -x build-o3/nla && -x build-o3/test_lapack ]] || { echo 'Execute na raiz do repositório com build-o3 preservado.' >&2; exit 1; }
mkdir -p results
out=$(mktemp -d results/verificacao_relatorio.XXXXXX)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 GOTO_NUM_THREADS=1 OMP_DYNAMIC=FALSE
{
  echo '=== BIBLIOTECAS VINCULADAS ==='
  otool -L build-o3/test_lapack
  echo '=== VERSAO LAPACK (ILAVER) ==='
  lib=$(otool -L build-o3/test_lapack | awk '/libopenblas.*\.dylib/{print $1; exit}')
  if [[ -z "$lib" || "$lib" == @* || ! -f "$lib" ]]; then
    lib="$(brew --prefix openblas)/lib/libopenblas.dylib"
    echo 'Caminho alternativo do provedor OpenBLAS; comparar com o vínculo acima.'
  fi
  python3 - "$lib" <<'PY'
import ctypes as c, sys
lib=c.CDLL(sys.argv[1]); v=[c.c_int() for _ in range(3)]
f=lib.ilaver_; f.argtypes=[c.POINTER(c.c_int)]*3; f.restype=None
f(*(c.byref(i) for i in v))
print('Provedor:',sys.argv[1]); print('LAPACK:', '.'.join(str(i.value) for i in v))
PY
  echo '=== CONFIGURACAO KSP ==='
  ./build-o3/nla -test validation -output_dir "$out" -ksp_view -ksp_converged_reason
} 2>&1 | tee "$out/verificacao_relatorio.log"
echo "Envie $out/verificacao_relatorio.log"
