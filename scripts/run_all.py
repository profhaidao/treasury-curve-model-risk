#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run the full pipeline: raw Treasury CSVs -> validation run -> paper experiments (M1-M4)
-> every table and figure of the paper -> comparison with the reference results.

  python scripts/run_all.py                      # uses data/raw, writes outputs/
  python scripts/run_all.py --data-dir <dir> --out <dir>

Steps
  1. src/curve_validation.py      original validation run (V0-V9, E1, E3), three methods
  2. src/paper_experiments.py     --include-m4: four methods, X1-X5, extended truths and hedges
  3. src/make_paper_assets.py     figures/*.pdf and tables/*.tex used in the paper
  4. tools/compare_to_reference.py  numerical comparison with reference_results/
Takes about two minutes on two CPU cores.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(cmd):
    print('\n$ ' + ' '.join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True)


def newest(folder, prefix):
    runs = sorted(Path(folder).glob(prefix + '*'))
    if not runs:
        raise SystemExit(f'No {prefix}* folder in {folder}')
    return runs[-1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data-dir', type=Path, default=ROOT / 'data' / 'raw')
    ap.add_argument('--out', type=Path, default=ROOT / 'outputs')
    ap.add_argument('--skip-compare', action='store_true')
    a = ap.parse_args()
    data, out = a.data_dir.resolve(), a.out.resolve()
    py = sys.executable
    run([py, ROOT / 'src' / 'curve_validation.py', '--data-dir', data,
         '--output-dir', out / 'validation', '--skip-curves-export'])
    base = newest(out / 'validation', 'run_')
    run([py, ROOT / 'src' / 'paper_experiments.py', '--data-dir', data,
         '--output-dir', out / 'experiments', '--include-m4'])
    full = newest(out / 'experiments', 'ext_')
    run([py, ROOT / 'src' / 'make_paper_assets.py', '--base-run', base, '--full-run', full,
         '--data-dir', data, '--out', out / 'paper'])
    if not a.skip_compare:
        run([py, ROOT / 'tools' / 'compare_to_reference.py', '--run', full,
             '--reference', ROOT / 'reference_results'])
    print(f'\nValidation run : {base}\nExperiments run: {full}\nPaper assets   : {out / "paper"}')


if __name__ == '__main__':
    main()
