#!/usr/bin/env python3
"""Consolida a campanha espectral, sem confundir residuo com erro de ordenacao."""
import csv
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, fields, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main(directory):
    runs = read_csv(directory / "spectral_runs.csv")
    pairs = read_csv(directory / "spectral_pairs.csv")
    if not runs:
        raise ValueError("No spectral runs found")
    by_id = {r["run_id"]: r for r in runs}
    if len(by_id) != len(runs):
        raise ValueError("Duplicate run_id")
    groups = defaultdict(list)
    pair_groups = defaultdict(list)
    for p in pairs:
        if p["run_id"] not in by_id:
            raise ValueError("Pair without matching run")
        pair_groups[p["run_id"]].append(p)
    keys = ["experiment", "matrix", "N", "n", "nnz", "scaled", "method", "target", "tau", "nev", "limit"]
    for r in runs:
        if int(r["returned_pairs"]) != len(pair_groups[r["run_id"]]):
            raise ValueError(f"Inconsistent pair count for run {r['run_id']}")
        if not math.isfinite(float(r["seconds"])) or float(r["seconds"]) < 0:
            raise ValueError(f"Invalid time in run {r['run_id']}")
        groups[tuple(r[k] for k in keys)].append(r)
    medians = []
    selected = []
    for key, rows in groups.items():
        seconds = statistics.median(float(r["seconds"]) for r in rows)
        # Keep a real execution for iteration counts and residuals; time is the actual median.
        mid = min(rows, key=lambda r: abs(float(r["seconds"]) - seconds))
        selected.append(mid)
        medians.append(dict(zip(keys, key)) | {
            "repetitions": len(rows), "median_seconds": seconds,
            "median_run_id": mid["run_id"], "status": mid["status"],
            "converged_runs": sum(r["status"] == "CONVERGED" for r in rows),
            "iterations": mid["iterations"], "matvecs": mid["matvecs"],
            "inner_iterations": mid["inner_iterations"],
            "converged_pairs": mid["converged_pairs"], "max_residual": mid["max_residual"],
            "predicted_updates": mid["predicted_updates"],
        })
    write_csv(directory / "spectral_medians.csv", keys + [
        "repetitions", "median_seconds", "median_run_id", "status", "converged_runs", "iterations",
        "matvecs", "inner_iterations", "converged_pairs", "max_residual", "predicted_updates"], medians)

    # E3: use the extreme pairs only if their actual residuals satisfy tolerance.
    # This is an estimate, not proof of the global spectral extremum.
    cond = defaultdict(dict)
    for r in selected:
        if r["experiment"] != "E3":
            continue
        ps = pair_groups[r["run_id"]]
        first = next((p for p in ps if p["rank"] == "1"), None)
        val = float(first["theta"]) if first and first["converged"] == "1" else math.nan
        cond[(r["matrix"], r["N"], r["scaled"])][r["target"]] = val
    conditions = []
    for (matrix, N, scaled), v in cond.items():
        lo, hi = v.get("smallest", math.nan), v.get("largest", math.nan)
        kappa = hi / lo if math.isfinite(lo) and math.isfinite(hi) and 0 < lo <= hi else math.nan
        conditions.append(dict(matrix=matrix, N=N, scaled=scaled, lambda_min=lo, lambda_max=hi, kappa2_est=kappa))
    write_csv(directory / "spectral_condition.csv", ["matrix", "N", "scaled", "lambda_min", "lambda_max", "kappa2_est"], conditions)

    # Group converged Ritz vectors by nearest analytical eigenvalue, not by rank.
    # Only counts with a nearest relative error <= 1e-7 are considered matches.
    multiplicities = []
    for r in selected:
        if r["method"] != "lanczos" or int(r["N"]) <= 0:
            continue
        matched = []
        for p in pair_groups[r["run_id"]]:
            theta = float(p["nearest_theta"])
            if p["converged"] != "1" or not math.isfinite(theta) or float(p["nearest_relative_error"]) > 1e-7:
                continue
            cluster = next((c for c in matched if abs(c[0] - theta) <= 1e-12 * max(1, abs(theta))), None)
            if cluster is None:
                matched.append([theta, int(p["analytic_multiplicity"]), 1])
            else:
                cluster[2] += 1
        for theta, exact, found in matched:
            multiplicities.append(dict(run_id=r["run_id"], experiment=r["experiment"], N=r["N"], scaled=r["scaled"],
                                       target=r["target"], analytic_theta=theta, analytic_multiplicity=exact,
                                       copies_found=found))
    write_csv(directory / "spectral_multiplicities.csv", ["run_id", "experiment", "N", "scaled", "target", "analytic_theta", "analytic_multiplicity", "copies_found"], multiplicities)
    print(f"{len(runs)} runs; {len(groups)} configurations; {len(pairs)} eigenpairs; {len(conditions)} condition estimates")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: compare_eigenvalues.py <output_dir>")
    main(Path(sys.argv[1]))
