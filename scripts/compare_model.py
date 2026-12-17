#!/usr/bin/env python3
"""Gera comparacoes e ajustes de crescimento a partir das medianas do modulo.
Nao utiliza dados de terceiros nem requer bibliotecas Python externas.
"""
import csv
import math
import sys
from pathlib import Path
from collections import defaultdict


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"Nenhuma linha para {path}")
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(directory):
    with (directory / "model_medians.csv").open(newline="", encoding="utf-8") as f:
        records = list(csv.DictReader(f))
    keys = ("matrix", "N", "gamma", "method", "preconditioner", "restart", "group")
    pairs = defaultdict(dict)
    for r in records:
        key = tuple(r[k] for k in keys)
        impl = r["implementation"]
        if impl not in ("Own", "PETSc") or impl in pairs[key]:
            raise ValueError(f"Implementacao invalida ou duplicada: {key}, {impl}")
        pairs[key][impl] = r
    comparisons = []
    for key, pair in pairs.items():
        if set(pair) != {"Own", "PETSc"}:
            raise ValueError(f"Comparacao incompleta: {key}")
        row = dict(zip(keys, key))
        for impl, suffix in (("Own", "own"), ("PETSc", "petsc")):
            r = pair[impl]
            for field in ("status", "iterations", "true_residual", "verified_residual", "seconds", "seconds_per_iteration", "repetition", "matvecs", "matvec_seconds", "matvec_percentage", "median_matvec_seconds", "median_matvec_percentage", "residual_restarts"):
                row[f"{field}_{suffix}"] = r.get(field, "NA")
        row["bicgstab_full_iterations_own"] = pair["Own"]["bicgstab_full_iterations"]
        row["seconds_per_full_iteration_own"] = pair["Own"]["seconds_per_full_iteration"]
        row["work_vectors_own"] = pair["Own"]["work_vectors"]
        comparisons.append(row)
    write_csv(directory / "model_comparison.csv", comparisons)

    # Ajuste log(k) = log(C) + p log(N), somente casos convergidos.
    # Usando as quatro malhas obrigatorias e a contagem nativa de cada solver.
    groups = defaultdict(list)
    for r in records:
        if r["group"] != "baseline" or r["status"] != "CONVERGED":
            continue
        k = int(r["iterations"])
        if k > 0:
            key = tuple(r[f] for f in ("matrix", "implementation", "method", "preconditioner", "restart"))
            groups[key].append((int(r["N"]), k))
    growth = []
    for key, points in groups.items():
        if len(points) < 2:
            continue
        x = [math.log(n) for n, _ in points]
        y = [math.log(k) for _, k in points]
        xm, ym = sum(x)/len(x), sum(y)/len(y)
        sxx = sum((a-xm)**2 for a in x)
        if sxx == 0:
            continue
        p = sum((a-xm)*(b-ym) for a,b in zip(x,y))/sxx
        sst = sum((b-ym)**2 for b in y)
        sse = sum((b-(ym+p*(a-xm)))**2 for a,b in zip(x,y))
        row = dict(zip(("matrix", "implementation", "method", "preconditioner", "restart"), key))
        row.update(points=len(points), N_values=";".join(str(n) for n,_ in sorted(points)), exponent=p, r_squared=1-sse/sst if sst else "NA")
        growth.append(row)
    if growth:
        write_csv(directory / "model_growth.csv", growth)
    print(f"{len(comparisons)} comparacoes; {len(growth)} ajustes de crescimento.")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python3 compare_model.py <output_dir>")
    main(Path(sys.argv[1]))
