#!/usr/bin/env python3
"""Consolida os resultados medianos das matrizes externas, sem dependencias externas."""
import csv
import sys
from pathlib import Path

EXPECTED = {
    'SPD': ('Pres_Poisson', 'apache1', 'boneS01', 'apache2'),
    'NSPD': ('epb1', 'epb2', 'epb3', 'scircuit'),
}
KEYS = ('matrix', 'method', 'preconditioner', 'restart')
FIELDS = ('status', 'code', 'iterations', 'bicgstab_full_iterations', 'matvecs',
          'work_vectors', 'seconds', 'seconds_per_iteration', 'true_residual',
          'error_inf', 'verified_residual', 'seconds_per_full_iteration', 'repetition',
          'residual_restarts', 'matvec_seconds', 'matvec_percentage',
          'median_matvec_seconds', 'median_matvec_percentage')


def main(root):
    pairs = {}
    missing = []
    metadata = []
    for kind, names in EXPECTED.items():
        for name in names:
            directory = root / kind / name
            path = directory / 'external_medians.csv'
            if not path.is_file():
                missing.append(name)
                continue
            with path.open(newline='', encoding='utf-8') as f:
                rows = list(csv.DictReader(f))
            expected_count = 12 if kind == 'SPD' else 8
            if len(rows) != expected_count:
                missing.append(f'{name} (incomplete: {len(rows)}/{expected_count})')
            for row in rows:
                if row['matrix'] != name:
                    raise ValueError(f'Unexpected matrix name in {path}')
                key = tuple(row[k] for k in KEYS)
                impl = row['implementation']
                group = pairs.setdefault(key, {})
                if impl not in ('Own', 'PETSc') or impl in group:
                    raise ValueError(f'Duplicate or invalid implementation: {key}, {impl}')
                group[impl] = row
            path = directory / 'external_matrices.csv'
            if path.is_file():
                with path.open(newline='', encoding='utf-8') as f:
                    metadata.extend(csv.DictReader(f))
    if not pairs:
        raise ValueError('No external median results found')
    fields = [*KEYS, *(f'{field}_{suffix}' for suffix in ('own', 'petsc') for field in FIELDS)]
    out = root / 'external_comparison.csv'
    with out.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for key, group in sorted(pairs.items()):
            if set(group) != {'Own', 'PETSc'}:
                missing.append(f'incomplete pair {key}')
            row = dict(zip(KEYS, key))
            for impl, suffix in (('Own', 'own'), ('PETSc', 'petsc')):
                for field in FIELDS:
                    row[f'{field}_{suffix}'] = group.get(impl, {}).get(field, 'NA')
            writer.writerow(row)
    if metadata:
        with (root / 'external_matrices_all.csv').open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(metadata[0]))
            writer.writeheader()
            writer.writerows(metadata)
    print(f'{len(pairs)} comparison rows: {out}')
    if missing:
        print('WARNING: missing/incomplete results: ' + '; '.join(missing), file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    if len(sys.argv) != 2:
        sys.exit('Usage: python3 compare_external.py <suitesparse_output_dir>')
    sys.exit(main(Path(sys.argv[1])))
