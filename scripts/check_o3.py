#!/usr/bin/env python3
"""Verifica flags, identidade do build e resultados espectrais da campanha."""
import csv
import hashlib
import json
import math
import shlex
import sys
from collections import defaultdict
from pathlib import Path

TARGETS = ("nla", "test_matvec_timing", "test_petsc_timing", "regression_krylov",
           "test_eigenvalues", "test_lapack", "experiment_eigenvalues")
ROOT = Path(__file__).resolve().parent.parent
TOL = 1e-8


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def flags(build):
    commands = json.loads((build / "compile_commands.json").read_text())
    require(commands, "compile_commands.json vazio")
    for entry in commands:
        args = entry.get("arguments") or shlex.split(entry["command"])
        opt = [a for a in args if a in ("-O", "-O0", "-O1", "-O2", "-O3", "-Os", "-Oz", "-Og", "-Ofast")]
        require(opt and opt[-1] == "-O3", f"Flag efetiva diferente de -O3: {entry['file']}: {opt}")
        require(not any(a in ("-Ofast", "-ffast-math", "-funsafe-math-optimizations", "-ffinite-math-only", "-fno-signed-zeros") for a in args),
                f"Flag de aritmetica nao permitida: {entry['file']}")
    print(f"Flags: {len(commands)} comandos com -O3 efetivo; sem fast-math.")


def fingerprint(build):
    # A validacao nao pode ser reutilizada apos mudar fontes ou binarios.
    paths = [build / t for t in TARGETS] + [build / "compile_commands.json", ROOT / "main.c"]
    for directory, pattern in (("src", "*.c"), ("include", "*.h"), ("tests", "*.c")):
        paths.extend(sorted((ROOT / directory).rglob(pattern)))
    paths.extend(sorted((ROOT / "scripts").glob("*.py")))
    paths.extend(sorted((ROOT / "scripts").glob("*.sh")))
    paths.append(ROOT / "scripts/CMakeLists.txt")
    return {str(p.relative_to(ROOT)): digest(p) for p in paths}


def rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def spectral(directory, mode):
    runs = rows(directory / "spectral_runs.csv")
    pairs = rows(directory / "spectral_pairs.csv")
    expected_runs = {"probe": 1, "smoke": 17, "full": 165}[mode]
    expected_reps = 5 if mode == "full" else 1
    require(len(runs) == expected_runs, f"Execucoes: {len(runs)}/{expected_runs}")
    ids = {r["run_id"] for r in runs}
    require(len(ids) == len(runs), "run_id duplicado")
    grouped_pairs = defaultdict(list)
    for p in pairs:
        require(p["run_id"] in ids, "Autopar sem execucao")
        grouped_pairs[p["run_id"]].append(p)
    groups = defaultdict(list)
    allowed_limits = 0
    for r in runs:
        rid = r["run_id"]
        ps = grouped_pairs[rid]
        require(math.isfinite(float(r["seconds"])) and float(r["seconds"]) > 0, f"Tempo invalido: {rid}")
        require(int(r["returned_pairs"]) == len(ps), f"Contagem incorreta: {rid}")
        require(int(r["lapack_info"]) == 0, f"Falha LAPACK: {rid}")
        require(len(ps) == int(r["nev"]), f"Autopares incompletos: {rid}")
        require({int(p["rank"]) for p in ps} == set(range(1, len(ps) + 1)), f"Ranks invalidos: {rid}")
        good = 0
        for p in ps:
            residual = float(p["true_residual"])
            require(math.isfinite(float(p["theta"])) and math.isfinite(residual) and residual >= 0,
                    f"Autopar invalido: {rid}")
            converged = residual < TOL
            require(int(p["converged"]) == int(converged), f"Flag de convergencia incoerente: {rid}")
            good += converged
        require(good == int(r["converged_pairs"]), f"Contagem de convergencia incorreta: {rid}")
        require(math.isclose(float(r["max_residual"]), max(float(p["true_residual"]) for p in ps), rel_tol=1e-12),
                f"Residuo maximo incoerente: {rid}")
        loose_e2 = r["experiment"] == "E2" and float(r["tau"]) > TOL
        if r["status"] == "MAX_ITER" and loose_e2:
            require(good < len(ps) and int(r["iterations"]) == 100, f"Limite E2 incoerente: {rid}")
            allowed_limits += 1
        else:
            require(r["status"] == "CONVERGED" and good == len(ps),
                    f"Nao convergiu: {r['experiment']} {r['matrix']} {r['method']} {r['target']} scaled={r['scaled']} "
                    f"it={r['iterations']} residual={r['max_residual']} ({good}/{len(ps)} pares)")
        key = tuple(r[k] for k in ("experiment", "matrix", "N", "scaled", "method", "target", "tau", "nev", "limit"))
        groups[key].append(int(r["repetition"]))
    require(all(sorted(v) == list(range(1, expected_reps + 1)) for v in groups.values()), "Repeticoes incompletas")
    if mode == "probe":
        r = runs[0]
        require(r["experiment"] == "Probe" and r["matrix"] == "Pres_Poisson.mtx" and r["N"] == "0"
                and r["scaled"] == "0" and r["method"] == "lanczos" and r["target"] == "smallest" and r["nev"] == "5",
                "Probe nao corresponde aos cinco menores autovalores da Pres_Poisson original")
        require(int(r["n"]) == 14822 and int(r["nnz"]) == 715804, "Dimensao/nnz inesperados da Pres_Poisson")
        print(r["limit"])
    else:
        print(f"{mode}: {len(runs)} execucoes; {len(groups)} configuracoes; {allowed_limits} limites esperados no E2; PASS")


def main():
    mode, *args = sys.argv[1:]
    if mode == "flags":
        flags(Path(args[0]))
    elif mode == "fingerprint":
        print(json.dumps(fingerprint(Path(args[0]).resolve()), sort_keys=True, indent=2))
    elif mode == "matrix-hash":
        print(digest(Path(args[0])))
    elif mode in ("probe", "smoke", "full"):
        spectral(Path(args[0]), mode)
    else:
        raise ValueError(f"Modo invalido: {mode}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, IndexError) as e:
        sys.exit(f"FAIL: {e}")
