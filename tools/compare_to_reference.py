#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compare a paper_experiments.py run with the frozen reference summaries.

  python tools/compare_to_reference.py --run outputs/experiments/ext_<stamp> --reference reference_results

Every CSV in reference_results/ (same relative path as in the run) is compared column by
column. Numeric columns must agree within --atol (absolute) or --rtol (relative); text columns
must match exactly. Exits with status 1 on any mismatch.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', type=Path, required=True)
    ap.add_argument('--reference', type=Path, required=True)
    ap.add_argument('--atol', type=float, default=1e-8)
    ap.add_argument('--rtol', type=float, default=1e-7)
    a = ap.parse_args()
    bad = 0
    files = sorted(a.reference.rglob('*.csv'))
    if not files:
        sys.exit(f'No reference CSV files under {a.reference}')
    for ref in files:
        rel = ref.relative_to(a.reference)
        new = a.run / rel
        if not new.exists():
            print(f'MISSING  {rel}'); bad += 1; continue
        x = pd.read_csv(ref, encoding='utf-8-sig'); y = pd.read_csv(new, encoding='utf-8-sig')
        if list(x.columns) != list(y.columns) or len(x) != len(y):
            print(f'SHAPE    {rel}: {x.shape} vs {y.shape}'); bad += 1; continue
        worst = 0.0; ok = True
        for c in x.columns:
            if pd.api.types.is_numeric_dtype(x[c]) and not pd.api.types.is_bool_dtype(x[c]):
                u, v = x[c].to_numpy(float), y[c].to_numpy(float)
                both = np.isfinite(u) & np.isfinite(v)
                if (np.isfinite(u) != np.isfinite(v)).any():
                    ok = False
                d = np.abs(u[both] - v[both])
                if len(d):
                    worst = max(worst, float(d.max()))
                    if not np.all(d <= a.atol + a.rtol * np.abs(u[both])):
                        ok = False
            elif not (x[c].astype(str).fillna('') == y[c].astype(str).fillna('')).all():
                ok = False
        print(f'{"OK      " if ok else "DIFFER  "} {rel}  (max abs diff {worst:.1e})')
        bad += not ok
    print(f'\n{len(files) - bad}/{len(files)} reference tables reproduced.')
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
