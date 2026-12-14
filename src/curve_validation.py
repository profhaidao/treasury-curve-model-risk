#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""MH6806 Topic 11: independent curve validation (V0--V9, optional extensions).

Put this .py and the four Treasury CSVs in the SAME folder, then run it.
Default filenames (Windows may hide .csv):
  par-yield-curve-rates-1990-2023.csv
  daily-treasury-rates-2024.csv
  daily-treasury-rates-2025.csv
  daily-treasury-rates-2026.csv

All calculations use your raw CSVs. No teammate notebook/Parquet is required.
Prices/PV01/P&L: USD per 100 face. Stored rates: decimals. Differences: bp.
Real-data model disagreement is NOT a known true error or executable arbitrage.
Synthetic truth and simulated bid/ask are explicitly labelled.
"""
from __future__ import annotations

import argparse
import calendar
import hashlib
import itertools
import json
import platform
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.interpolate import PchipInterpolator
from scipy.linalg import null_space
from scipy.special import erf
from scipy.stats import norm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

NODES = np.array([.5, 1, 2, 3, 5, 7, 10, 20, 30.])
GRID = np.arange(.5, 30.01, .5)
NODE_INDEX = (2 * NODES - 1).astype(int)
BP = 1e-4
FACE = 100.0
PRICE_TOL = 1e-8
BASE_METHODS = ('par_linear', 'par_pchip', 'log_discount_linear')
LABELS = {'par_linear': 'Par linear', 'par_pchip': 'Par PCHIP',
          'log_discount_linear': 'Log-D linear', 'zero_linear': 'Zero linear',
          'oracle': 'Oracle', 'unhedged': 'Unhedged'}
COLORS = {'par_linear': '#2463a5', 'par_pchip': '#dd6a34',
          'log_discount_linear': '#28907b', 'zero_linear': '#9467bd',
          'oracle': '#222222', 'unhedged': '#888888'}
SCENARIOS = ('flat', 'upward', 'step10')
CASE_DATES = ('1992-10-06', '2009-01-22')
SCRIPT_DIR = Path(__file__).resolve().parent


def log(message):
    print(datetime.now().strftime('%H:%M:%S') + ' | ' + message, flush=True)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def json_default(value):
    if isinstance(value, (np.integer,)): return int(value)
    if isinstance(value, (np.floating,)): return float(value)
    if isinstance(value, (pd.Timestamp, Path)): return str(value)
    if isinstance(value, np.ndarray): return value.tolist()
    raise TypeError(type(value).__name__)


@dataclass
class Output:
    root: Path
    failures: list
    checks: list

    def csv(self, name, frame, index=False):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=index, encoding='utf-8-sig')
        return path

    def js(self, name, obj):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(obj, ensure_ascii=False, indent=2,
                                   default=json_default), encoding='utf-8')

    def figure(self, name, fig):
        path = self.root / 'figures' / name
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=160, bbox_inches='tight')
        plt.close(fig)

    def check(self, name, error, tolerance):
        passed = bool(np.isfinite(error) and error <= tolerance)
        self.checks.append({'check': name, 'max_error': float(error),
                            'tolerance': tolerance, 'passed': passed})
        if not passed:
            raise ValueError(f'Financial invariant failed: {name}: {error} > {tolerance}')

    def fail(self, stage, identifier, method, reason):
        self.failures.append({'stage': stage, 'identifier': str(identifier),
                              'method': method, 'reason': str(reason)})


def find_inputs(data_dir):
    """Recognize .csv, .CSV, or a CSV file saved without an extension."""
    choices = [('1990_2023', ['par-yield-curve-rates-1990-2023']),
               ('2024', ['daily-treasury-rates-2024', 'daily-treasury-rates_2024']),
               ('2025', ['daily-treasury-rates-2025', 'daily-treasury-rates_2025']),
               ('2026', ['daily-treasury-rates-2026', 'daily-treasury-rates_2026'])]
    files = [p for p in data_dir.iterdir() if p.is_file()]
    selected = []
    for label, stems in choices:
        names = {s.lower() for s in stems} | {s.lower() + '.csv' for s in stems}
        found = [p for p in files if p.name.lower() in names]
        if len(found) != 1:
            expected = stems[0] + '.csv'
            raise ValueError(f'Expected exactly one {expected} in {data_dir}; found {len(found)}. '
                             'Remove duplicate versions or check the filename/extension.')
        selected.append((label, found[0]))
    return selected


def parse_dates(series):
    dates = pd.Series(pd.NaT, index=series.index, dtype='datetime64[ns]')
    for fmt in ('%m/%d/%Y', '%Y-%m-%d', '%m/%d/%y'):
        missing = dates.isna()
        dates.loc[missing] = pd.to_datetime(series.loc[missing].str.strip(),
                                           format=fmt, errors='coerce')
    if dates.isna().any():
        raise ValueError('Unrecognized/missing dates: ' + str(series[dates.isna()].head().tolist()))
    return dates


def load_inputs(data_dir, cutoff, out):
    records, inventory = [], []
    for label, path in find_inputs(data_dir):
        # 只读输入；不改文件、不从组员的加工结果提取输入。
        raw = pd.read_csv(path, dtype=str, encoding='utf-8-sig')
        raw.columns = raw.columns.str.strip().str.lower()
        if raw.columns.duplicated().any() or 'date' not in raw:
            raise ValueError('Duplicate columns or missing Date in ' + path.name)
        dates = parse_dates(raw['date'])
        inventory.append({'file': path.name, 'absolute_path': str(path.resolve()),
                          'sha256': sha256(path), 'bytes': path.stat().st_size,
                          'raw_rows': len(raw), 'first_date': dates.min(),
                          'last_date': dates.max()})
        for column in raw.columns:
            match = re.fullmatch(r'(\d+(?:\.\d+)?)\s+(mo|month|yr|year)', column)
            if not match: continue
            maturity = float(match[1]) / (12 if match[2] in ('mo', 'month') else 1)
            if maturity not in NODES: continue
            text = raw[column].str.strip()
            missing = text.isna() | text.str.upper().isin(['', 'N/A', 'NA', 'NAN', '.'])
            number = pd.to_numeric(text.where(~missing), errors='coerce')
            if ((~missing) & number.isna()).any():
                raise ValueError('Invalid rate: ' + path.name + ' / ' + column)
            if np.isinf(number.to_numpy(float)).any():
                raise ValueError('Infinite rate: ' + path.name + ' / ' + column)
            records.append(pd.DataFrame({'date': dates, 'maturity': maturity,
                                         'par': number / 100, 'source': path.name}))
    if not records: raise ValueError('No candidate maturity columns found.')
    raw_long = pd.concat(records, ignore_index=True)
    keep = raw_long.date.between(pd.Timestamp('1990-01-02'), pd.Timestamp(cutoff))
    excluded = raw_long.loc[~keep, ['date', 'source']].drop_duplicates()
    out.csv('00_data/excluded_by_date.csv', excluded)
    data = raw_long.loc[keep].copy()
    observed = data.dropna(subset=['par'])
    bounds = observed.groupby(['date', 'maturity']).par.agg(['min', 'max', 'size'])
    conflict_keys = bounds.index[(bounds['max'] - bounds['min']).abs() > 1e-12]
    conflicts = observed[pd.MultiIndex.from_frame(observed[['date', 'maturity']]).isin(conflict_keys)]
    out.csv('00_data/source_conflicts.csv', conflicts)
    if len(conflicts): raise ValueError('Conflicting source quotes; see source_conflicts.csv.')
    all_dates = pd.DatetimeIndex(sorted(data.date.unique()), name='date')
    wide = observed.groupby(['date', 'maturity']).par.first().unstack('maturity')
    wide = wide.reindex(index=all_dates, columns=NODES)
    empty = wide.isna().all(axis=1)
    out.csv('00_data/dropped_all_empty_dates.csv', pd.DataFrame({
        'date': wide.index[empty], 'reason': 'all candidate Treasury nodes missing'}))
    wide = wide.loc[~empty].sort_index()
    if wide.empty: raise ValueError('No usable dates on/before cutoff.')
    out.csv('00_data/input_inventory.csv', pd.DataFrame(inventory))
    out.csv('00_data/independent_nodes.csv', wide, index=True)
    provenance = observed.groupby(['date', 'maturity']).source.agg(lambda x: ' | '.join(sorted(set(x))))
    out.csv('00_data/quote_provenance.csv', provenance.reset_index())
    coverage = pd.DataFrame({'date': wide.index, 'node_count': wide.notna().sum(axis=1).to_numpy(),
                            'has_6mo': wide[.5].notna().to_numpy(),
                            'has_20y': wide[20].notna().to_numpy(),
                            'has_30y': wide[30].notna().to_numpy()})
    out.csv('00_data/coverage.csv', coverage)
    return wide, inventory


@dataclass
class Batch:
    method: str
    dates: pd.DatetimeIndex
    original: np.ndarray
    cap: np.ndarray
    par: np.ndarray
    discount: np.ndarray
    spot: np.ndarray
    forward: np.ndarray
    price_error: np.ndarray
    status: np.ndarray

    @property
    def ok(self): return self.status == 'ok'

    def price(self, cashflows):
        used = np.flatnonzero(cashflows != 0)
        if not len(used): return np.zeros(len(self.dates))
        valid = self.ok & (self.cap >= GRID[used[-1]])
        prices = np.nan_to_num(self.discount) @ cashflows
        return np.where(valid, prices, np.nan)

    def frame(self):
        observed = np.full_like(self.par, np.nan)
        observed[:, NODE_INDEX] = self.original
        valid = np.isfinite(self.discount)
        status = np.repeat(self.status, len(GRID)).astype(object)
        tail = (np.tile(GRID, len(self.dates)) > np.repeat(self.cap, len(GRID)))
        status[tail & np.repeat(self.ok, len(GRID))] = 'beyond_last_observation'
        return pd.DataFrame({'date': np.repeat(self.dates.to_numpy(), len(GRID)),
            'method': self.method, 'maturity': np.tile(GRID, len(self.dates)),
            'forward_start': np.tile(GRID - .5, len(self.dates)),
            'observed_par': observed.ravel(), 'is_observed': np.isfinite(observed).ravel(),
            'max_observed_maturity': np.repeat(self.cap, len(GRID)),
            'par': self.par.ravel(), 'discount': self.discount.ravel(),
            'spot': self.spot.ravel(), 'forward': self.forward.ravel(),
            'price_error': self.price_error.ravel(), 'is_valid': valid.ravel(), 'status': status})


def bootstrap_matrix(par):
    """逐个半年时点递推；各日期向量化，不会跨日期补数据。"""
    discount = np.full_like(par, np.nan)
    earlier_sum = np.zeros(len(par))
    for j in range(par.shape[1]):
        discount[:, j] = (1 - par[:, j] / 2 * earlier_sum) / (1 + par[:, j] / 2)
        earlier_sum += np.nan_to_num(discount[:, j])
    return discount


def solve_segments(x, coupons, zero_space=False):
    """Joint calibration, with batched bracketed bisection (not a zero/par substitution).
    log-D linear: unknown segment continuous forward q.
    zero linear: unknown endpoint continuous zero rate R(T).
    No negative-forward clipping or artificial nonnegative-rate constraint.
    """
    n = len(coupons)
    grid = GRID[GRID <= x[-1]]
    d = np.full((n, len(grid)), np.nan)
    d[:, 0] = 1 / (1 + coupons[:, 0] / 2)
    good = np.isfinite(d[:, 0]) & (d[:, 0] > 0)
    previous_sum = d[:, 0].copy()
    previous_d = d[:, 0].copy()
    previous_t = .5
    for k in range(1, len(x)):
        end = x[k]
        slots = np.flatnonzero((grid > previous_t) & (grid <= end))
        times = grid[slots]
        period = times - previous_t
        c = coupons[:, k]
        log_prev = np.log(np.where(previous_d > 0, previous_d, np.nan))
        r_prev = -log_prev / previous_t
        u = (times - previous_t) / (end - previous_t)

        def discounts(value):
            with np.errstate(over='ignore', invalid='ignore'):
                if zero_space:
                    r = r_prev[:, None] * (1 - u) + value[:, None] * u
                    return np.exp(-times * r)
                return np.exp(log_prev[:, None] - value[:, None] * period)

        def residual(value):
            segment = discounts(value)
            return c / 2 * (previous_sum + segment.sum(axis=1)) + segment[:, -1] - 1

        lo = np.full(n, -.25); hi = np.full(n, .25)
        flo = residual(lo); fhi = residual(hi)
        for _ in range(6):
            bracket = np.isfinite(flo) & np.isfinite(fhi) & (np.signbit(flo) != np.signbit(fhi))
            bracket |= (flo == 0) | (fhi == 0)
            need = good & ~bracket
            if not need.any(): break
            lo[need] *= 2; hi[need] *= 2
            flo = residual(lo); fhi = residual(hi)
        bracket = np.isfinite(flo) & np.isfinite(fhi) & ((np.signbit(flo) != np.signbit(fhi)) | (flo == 0) | (fhi == 0))
        active = good & bracket
        for _ in range(55):
            mid = (lo + hi) / 2
            fm = residual(mid)
            # Preserve a sign-changing bracket; bisection only needs continuity.
            same_as_left = np.signbit(fm) == np.signbit(flo)
            lo = np.where(active & same_as_left, mid, lo)
            flo = np.where(active & same_as_left, fm, flo)
            hi = np.where(active & ~same_as_left, mid, hi)
        q = (lo + hi) / 2
        segment = discounts(q)
        error = np.abs(residual(q)) * FACE
        good = active & np.isfinite(segment).all(axis=1) & (segment > 0).all(axis=1) & (error <= PRICE_TOL)
        segment[~good] = np.nan
        d[:, slots] = segment
        previous_sum += np.nan_to_num(segment).sum(axis=1)
        previous_d = segment[:, -1]
        previous_t = end
    d[~good] = np.nan
    return d


def fit_batch(wide, method):
    y = wide.reindex(columns=NODES).to_numpy(float)
    masks = np.isfinite(y)
    par = np.full((len(wide), len(GRID)), np.nan)
    d = np.full_like(par, np.nan)
    cap = np.array([NODES[m][-1] if m.any() else np.nan for m in masks])
    status = np.full(len(wide), 'missing_short_anchor_or_insufficient_nodes', dtype=object)
    usable = masks[:, 0] & (masks.sum(axis=1) >= 2)
    for pattern in np.unique(masks[usable], axis=0):
        rows = np.flatnonzero(usable & np.all(masks == pattern, axis=1))
        x = NODES[pattern]; values = y[rows][:, pattern]
        target = GRID[GRID <= x[-1]]
        if method in ('par_linear', 'par_pchip'):
            if method == 'par_pchip':
                c = PchipInterpolator(x, values, axis=1, extrapolate=False)(target)
            else:
                j = np.minimum(np.searchsorted(x, target, side='right') - 1, len(x) - 2)
                u = (target - x[j]) / (x[j + 1] - x[j])
                c = values[:, j] * (1 - u) + values[:, j + 1] * u
            par[np.ix_(rows, np.arange(len(target)))] = c
            d[np.ix_(rows, np.arange(len(target)))] = bootstrap_matrix(c)
        else:
            ds = solve_segments(x, values, zero_space=(method == 'zero_linear'))
            d[np.ix_(rows, np.arange(len(target)))] = ds
        status[rows] = 'ok'
    coverage = GRID[None, :] <= cap[:, None]
    good = usable & np.all(np.where(coverage, np.isfinite(d) & (d > 0), True), axis=1)
    status[usable & ~good] = 'calculation_failed: discount calibration'
    d[~good] = np.nan
    if method in ('log_discount_linear', 'zero_linear'):
        par = 2 * (1 - d) / np.cumsum(np.nan_to_num(d), axis=1)
    with np.errstate(divide='ignore', invalid='ignore'):
        spot = 2 * np.expm1(-np.log(d) / (2 * GRID))
        prior = np.c_[np.ones(len(wide)), d[:, :-1]]
        forward = 2 * np.expm1(np.log(prior / d))
    sums = np.cumsum(np.nan_to_num(d), axis=1)
    price_error = FACE * (par / 2 * sums + d) - FACE
    original_prices = FACE * (y / 2 * sums[:, NODE_INDEX] + d[:, NODE_INDEX])
    bad_price = good & (np.nanmax(np.abs(np.where(masks, original_prices - FACE, 0)), axis=1) > PRICE_TOL)
    bad_rate = good & np.any(coverage & (~np.isfinite(spot) | ~np.isfinite(forward)), axis=1)
    failed = bad_price | bad_rate
    status[failed] = 'calculation_failed: repricing or rates'
    for array in (par, d, spot, forward, price_error): array[(~good) | failed] = np.nan
    return Batch(method, pd.DatetimeIndex(wide.index), y, cap, par, d, spot, forward, price_error, status)


def fit_one(series, method, out=None, stage='single_fit', identifier=''):
    batch = fit_batch(pd.DataFrame([series.reindex(NODES).to_numpy()],
                      index=pd.to_datetime(['2000-01-03']), columns=NODES), method)
    if not batch.ok[0]:
        if out: out.fail(stage, identifier, method, batch.status[0])
        return None
    return batch


def cashflows(maturity=15., coupon=.04):
    if maturity < .5 or maturity > 30 or not np.isclose(2 * maturity, round(2 * maturity)):
        raise ValueError('Cash flow maturity must be on the .5--30Y half-year grid.')
    cf = np.zeros(len(GRID)); n = int(round(2 * maturity))
    cf[:n] = FACE * coupon / 2; cf[n - 1] += FACE
    return cf


def price_one(batch, cf):
    return float(batch.price(cf)[0]) if batch is not None else np.nan


def truth_discount(scenario, theta=(0., 0.), parallel=0.):
    t = GRID
    if scenario == 'flat': integral = .04 * t
    elif scenario == 'upward': integral = .02 * t + .0006 * t**2
    elif scenario == 'step10': integral = .025 * np.minimum(t, 10) + .055 * np.maximum(t - 10, 0)
    elif scenario == 'inverted': integral = .015 * t + .14 * (1 - np.exp(-t / 4))
    elif scenario == 'hump': integral = .02 * t + 1 - (1 + t / 5) * np.exp(-t / 5)
    else: raise ValueError(scenario)
    sigma = 2.
    for amplitude, center in zip(theta, (10., 20.)):
        gaussian_integral = sigma * np.sqrt(np.pi / 2) * (
            erf((t - center) / (np.sqrt(2) * sigma)) - erf(-center / (np.sqrt(2) * sigma)))
        integral = integral + amplitude * gaussian_integral
    return np.exp(-(integral + parallel * t))


def par_from_discount(d):
    return 2 * (1 - d) / np.cumsum(d)


def truth_nodes(d):
    return pd.Series(par_from_discount(d)[NODE_INDEX], index=NODES)


def rate_arrays(d):
    return (2 * np.expm1(-np.log(d) / (2 * GRID)),
            2 * (np.r_[1., d[:-1]] / d - 1))


def basic_checks(methods, out):
    log('V1: hand calculation, flat curve, known truth and no-extrapolation checks')
    flat = pd.DataFrame(.04, index=pd.to_datetime(['2024-01-02']), columns=NODES)
    for method in methods:
        b = fit_batch(flat, method)
        out.check(method + ': flat spot', np.max(abs(b.spot - .04)), 1e-10)
        out.check(method + ': flat forward', np.max(abs(b.forward - .04)), 1e-10)
        # Zero/negative flat rates must remain valid: a negative forward alone is
        # not a reason to clip values or to label a calculation as an arbitrage.
        for rate, label in ((0., 'zero'), (-.01, 'negative')):
            edge = fit_batch(pd.DataFrame(rate, index=flat.index, columns=NODES), method)
            out.check(method + ': ' + label + ' flat spot', np.max(abs(edge.spot - rate)), 1e-10)
            out.check(method + ': ' + label + ' flat forward', np.max(abs(edge.forward - rate)), 1e-10)
        short = flat.copy(); short[[20., 30.]] = np.nan
        s = fit_batch(short, method)
        out.check(method + ': missing tail preserved', float(np.isfinite(s.discount[:, GRID > 10]).sum()), 0)
        absent = flat.copy(); absent[.5] = np.nan
        out.check(method + ': absent short node invalid', float(fit_batch(absent, method).ok.sum()), 0)
    td = truth_discount('upward'); cp = par_from_discount(td)
    out.check('nonflat full-grid bootstrap recovers truth', np.max(abs(bootstrap_matrix(cp[None])[0] - td)), 1e-12)
    z, f = rate_arrays(td)
    out.check('discount-spot round trip', np.max(abs((1 + z / 2)**(-2 * GRID) - td)), 1e-12)
    out.check('forward products', abs(np.prod(1 + f / 2) - 1 / td[-1]), 1e-10)
    # Independent two-step hand example: coupon of EACH bond is fixed.
    ds = bootstrap_matrix(np.array([[.043, .0444]]))[0]
    hand_d1 = 100 / 102.15
    hand_d2 = (100 - 2.22 * hand_d1) / 102.22
    out.check('hand example', max(abs(ds[0] - hand_d1), abs(ds[1] - hand_d2)), 1e-12)
    out.csv('01_checks/financial_invariants.csv', pd.DataFrame(out.checks))


def historical_curves(wide, methods, out, export=True):
    batches, summaries = {}, []
    for method in methods:
        log('V0/V1: full-history reconstruction: ' + LABELS[method])
        b = fit_batch(wide, method); batches[method] = b
        for date, status in zip(b.dates[~b.ok], b.status[~b.ok]): out.fail('historical', date, method, status)
        valid = np.isfinite(b.discount)
        sums = np.cumsum(np.nan_to_num(b.discount), axis=1)
        errors = FACE * (b.original / 2 * sums[:, NODE_INDEX] + b.discount[:, NODE_INDEX]) - FACE
        summaries.append({'method': method, 'dates': len(wide), 'valid_dates': int(b.ok.sum()),
                          'failed_dates': int((~b.ok).sum()), 'valid_grid_rows': int(valid.sum()),
                          'negative_forward_intervals': int((b.forward < 0).sum()),
                          'negative_forward_dates': int(np.any(b.forward < 0, axis=1).sum()),
                          'minimum_forward_percent': float(np.nanmin(b.forward) * 100),
                          'max_original_price_error': float(np.nanmax(abs(errors))),
                          'max_self_price_error': float(np.nanmax(abs(b.price_error)))})
        if export:
            frame = b.frame()
            p = out.root / '02_curves' / (method + '.parquet'); p.parent.mkdir(parents=True, exist_ok=True)
            frame.to_parquet(p, index=False)
        else:
            out.csv('02_curves/status_' + method + '.csv', pd.DataFrame({'date': b.dates, 'status': b.status}))
    out.csv('02_curves/reconstruction_summary.csv', pd.DataFrame(summaries))
    return batches


def uniqueness_experiment(out):
    log('V2: null-space demonstration of non-uniqueness')
    d = truth_discount('flat'); coupons = par_from_discount(d)[NODE_INDEX]
    a = np.zeros((len(NODES), len(GRID)))
    for j, (t, coupon) in enumerate(zip(NODES, coupons)):
        n = int(2 * t); a[j, :n] = FACE * coupon / 2; a[j, n - 1] += FACE
    basis = null_space(a)
    if not basis.shape[1]: raise ValueError('Unexpected empty null space.')
    v = basis[:, -1]  # deterministic direction, not optimized for a dramatic plot
    scale = .001 / np.max(abs(v) / d)
    reductions = 0
    while not (np.all(d + scale * v > 0) and np.all(np.diff(d + scale * v) < 0)):
        scale *= .5; reductions += 1
        if reductions > 80: raise ValueError('Unable to preserve discount shape.')
    changed = d + scale * v
    z0, f0 = rate_arrays(d); z1, f1 = rate_arrays(changed)
    original_error = np.max(abs(a @ d - FACE))
    changed_error = np.max(abs(a @ changed - FACE))
    out.check('null-space original prices', original_error, PRICE_TOL)
    out.check('null-space changed prices', changed_error, PRICE_TOL)
    out.csv('03_mechanism/nullspace_curves.csv', pd.DataFrame({'maturity': GRID,
        'discount_base': d, 'discount_changed': changed, 'spot_base': z0, 'spot_changed': z1,
        'forward_base': f0, 'forward_changed': f1,
        'spot_change_bp': (z1 - z0) / BP, 'forward_change_bp': (f1 - f0) / BP}))
    out.js('03_mechanism/nullspace_summary.json', {'rank': int(np.linalg.matrix_rank(a)),
        'constraints': len(NODES), 'discount_unknowns': len(GRID), 'nullity': basis.shape[1],
        'scale_reductions': reductions, 'max_original_price_error': original_error,
        'max_changed_price_error': changed_error, 'interpretation': 'Same fixed calibration cashflows/prices; different intermediate discounts. No numerical integration is used.'})
    fig, axs = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
    axs[0].plot(GRID, (changed - d) / d * 100); axs[0].set_ylabel('Discount change (%)')
    axs[1].plot(GRID, (f1 - f0) / BP); axs[1].set_ylabel('Half-year forward change (bp)')
    for ax in axs: ax.set_xlabel('Maturity / interval end (years)'); ax.grid(alpha=.2)
    fig.suptitle('Null-space perturbation: original bond prices remain unchanged')
    out.figure('01_nullspace.png', fig)


def differentiation_experiment(out):
    log('V3: analytic differentiation and half-year averaging')
    summaries, numerical, selected = [], [], None
    dense = np.linspace(.5, 30, 1500)
    for epsilon_bp in (.1, .5, 1.):
        epsilon = epsilon_bp * BP
        for omega in (1., 5., 10.):
            r = .04 + epsilon * np.sin(omega * dense)
            instantaneous = r + dense * epsilon * omega * np.cos(omega * dense)
            rg = .04 + epsilon * np.sin(omega * GRID)
            d = np.exp(-GRID * rg)
            avg = np.log(np.r_[1., d[:-1]] / d) / .5
            nominal = 2 * np.expm1(avg / 2)
            summaries.append({'epsilon_bp': epsilon_bp, 'omega_per_year': omega,
                'spot_max_change_bp': np.max(abs(r - .04)) / BP,
                'instant_forward_max_change_bp': np.max(abs(instantaneous - .04)) / BP,
                'halfyear_avg_cont_max_change_bp': np.max(abs(avg - .04)) / BP,
                'label': 'analytic synthetic perturbation; original prices need not stay fixed'})
            for h in (.05, .025, .0125):
                deriv = epsilon * (np.sin(omega * (dense + h)) - np.sin(omega * (dense - h))) / (2 * h)
                approximated = r + dense * deriv
                numerical.append({'epsilon_bp': epsilon_bp, 'omega_per_year': omega,
                    'difference_step_years': h, 'max_derivative_forward_error_bp': np.max(abs(approximated - instantaneous)) / BP})
            if epsilon_bp == 1 and omega == 10:
                selected = (r, instantaneous, avg)
                out.csv('03_mechanism/analytic_dense_example.csv', pd.DataFrame({'maturity': dense, 'spot_cont': r, 'instant_forward_cont': instantaneous}))
                out.csv('03_mechanism/analytic_halfyear_example.csv', pd.DataFrame({'maturity': GRID, 'spot_cont': rg, 'avg_forward_cont': avg, 'forward_nominal_semiannual': nominal}))
    out.csv('03_mechanism/differentiation_summary.csv', pd.DataFrame(summaries))
    out.csv('03_mechanism/numerical_derivative_convergence.csv', pd.DataFrame(numerical))
    fig, ax = plt.subplots(figsize=(10, 4), layout='constrained')
    ax.plot(dense, selected[0] * 100, label='Continuous spot')
    ax.plot(dense, selected[1] * 100, label='Instantaneous forward', alpha=.7)
    ax.plot(GRID, selected[2] * 100, label='Half-year average continuous forward', lw=1)
    ax.set_xlabel('Maturity / interval end (years)'); ax.set_ylabel('Continuous annual rate (%)')
    ax.set_title('Analytic example: 1 bp spot ripple, frequency 10/year'); ax.legend(fontsize=8)
    ax.grid(alpha=.2); out.figure('02_differentiation.png', fig)


def heldout_experiment(wide, methods, batches, out):
    log('V4: same-date 20Y node removal and withheld-quote checks')
    complete_mask = wide.notna().all(axis=1).to_numpy()
    positions = np.flatnonzero(complete_mask); complete = wide.iloc[positions].copy()
    if complete.empty:
        out.js('04_heldout/status.json', {'status': 'no complete nine-node dates in selected sample'})
        return
    hidden = complete.copy(); hidden[20.] = np.nan
    hidden_batches = {m: fit_batch(hidden, m) for m in methods}
    common = np.logical_and.reduce([batches[m].ok[positions] & hidden_batches[m].ok for m in methods])
    rows, summaries, pair_rows = [], [], []
    for method in methods:
        b = hidden_batches[method]; actual = complete[20.].to_numpy()
        sums = np.cumsum(np.nan_to_num(b.discount), axis=1)
        price20 = FACE * (actual / 2 * sums[:, 39] + b.discount[:, 39])
        error = (b.par[:, 39] - actual) / BP
        for i, date in enumerate(complete.index):
            rows.append({'date': date, 'method': method, 'valid': bool(b.ok[i]),
                         'common_valid': bool(common[i]), 'status': b.status[i],
                         'observed_par20': actual[i], 'estimated_par20': b.par[i, 39],
                         'par20_error_bp': error[i], 'price20_error_per100': price20[i] - FACE,
                         'full_forward30': batches[method].forward[positions[i], 59],
                         'hidden_forward30': b.forward[i, 59],
                         'full_negative_intervals': int((batches[method].forward[positions[i]] < 0).sum()),
                         'hidden_negative_intervals': int((b.forward[i] < 0).sum()) if b.ok[i] else np.nan})
            if not b.ok[i]: out.fail('heldout20', date, method, b.status[i])
        e = error[common]; pe = (price20 - FACE)[common]
        summaries.append({'method': method, 'sample_dates': len(complete), 'common_valid_dates': int(common.sum()),
            'failed_hidden_dates': int((~b.ok).sum()),
            'par20_MAE_bp': np.mean(abs(e)) if len(e) else np.nan,
            'par20_RMSE_bp': np.sqrt(np.mean(e**2)) if len(e) else np.nan,
            'par20_P95_abs_bp': np.quantile(abs(e), .95) if len(e) else np.nan,
            'price20_MAE_per100': np.mean(abs(pe)) if len(pe) else np.nan,
            'full_negative_dates': int(np.any(batches[method].forward[positions][common] < 0, axis=1).sum()),
            'hidden_negative_dates': int(np.any(b.forward[common] < 0, axis=1).sum())})
    pair_summaries = []
    for left, right in itertools.combinations(methods, 2):
        full_diff = (batches[right].forward[positions] - batches[left].forward[positions]) / BP
        hidden_diff = (hidden_batches[right].forward - hidden_batches[left].forward) / BP
        change = abs(hidden_diff[:, 59]) - abs(full_diff[:, 59])
        for i, date in enumerate(complete.index):
            pair_rows.append({'date': date, 'left_method': left, 'right_method': right,
                              'common_valid': bool(common[i]),
                              'full_abs_forward30_difference_bp': abs(full_diff[i, 59]),
                              'hidden_abs_forward30_difference_bp': abs(hidden_diff[i, 59]),
                              'paired_change_bp': change[i],
                              'full_tail_RMSE_bp': np.sqrt(np.mean(full_diff[i, 20:]**2)),
                              'hidden_tail_RMSE_bp': np.sqrt(np.mean(hidden_diff[i, 20:]**2))})
        pair_summaries.append({'left_method': left, 'right_method': right, 'n': int(common.sum()),
            'full_forward30_MAE_difference_bp': np.mean(abs(full_diff[common, 59])) if common.any() else np.nan,
            'hidden_forward30_MAE_difference_bp': np.mean(abs(hidden_diff[common, 59])) if common.any() else np.nan,
            'mean_paired_change_bp': np.mean(change[common]) if common.any() else np.nan,
            'median_paired_change_bp': np.median(change[common]) if common.any() else np.nan,
            'fraction_increased': np.mean(change[common] > 1e-8) if common.any() else np.nan})
    out.csv('04_heldout/heldout20_per_date.csv', pd.DataFrame(rows))
    out.csv('04_heldout/heldout20_summary.csv', pd.DataFrame(summaries))
    out.csv('04_heldout/method_pairs_per_date.csv', pd.DataFrame(pair_rows))
    out.csv('04_heldout/method_pairs_summary.csv', pd.DataFrame(pair_summaries))
    fig, axs = plt.subplots(1, 2, figsize=(11, 4), layout='constrained')
    names = [LABELS[r['method']] for r in summaries]
    axs[0].bar(names, [r['par20_MAE_bp'] for r in summaries], color=[COLORS[m] for m in methods])
    axs[0].set_ylabel('Withheld 20Y par MAE (bp)'); axs[0].set_title('Independent held-out quote')
    axs[1].bar(names, [r['price20_MAE_per100'] for r in summaries], color=[COLORS[m] for m in methods])
    axs[1].set_ylabel('Price MAE per 100 face'); axs[1].set_title('Fixed observed-coupon 20Y bond')
    for ax in axs: ax.tick_params(axis='x', labelrotation=15); ax.grid(axis='y', alpha=.2)
    out.figure('03_heldout20.png', fig)


def synthetic_experiment(scenarios, methods, out):
    log('V5/V7: known-truth recovery and off-node pricing')
    metrics, curves, prices, source_nodes = [], [], [], []
    targets = [('zero15', 15., 0.), ('coupon15_4pct', 15., .04),
               ('coupon15_8pct', 15., .08), ('coupon25_4pct', 25., .04)]
    cols = 3; nrows = int(np.ceil(len(scenarios) / cols))
    fig, axs = plt.subplots(nrows, cols, figsize=(13, 3.8 * nrows), layout='constrained', squeeze=False)
    for ax, scenario in zip(axs.flat, scenarios):
        d = truth_discount(scenario); z, f = rate_arrays(d); nodes = truth_nodes(d)
        source_nodes.append(pd.DataFrame({'scenario': scenario, 'maturity': NODES, 'observed_par': nodes.to_numpy(), 'label': 'synthetic quote'}))
        ax.plot(GRID, f * 100, 'k--', label='Known truth')
        for method in methods:
            b = fit_one(nodes, method, out, 'synthetic', scenario)
            if b is None:
                metrics.append({'scenario': scenario, 'method': method, 'valid': False}); continue
            zd = (b.spot[0] - z) / BP; fd = (b.forward[0] - f) / BP
            metrics.append({'scenario': scenario, 'method': method, 'valid': True,
                'spot_MAE_bp': np.mean(abs(zd)), 'spot_RMSE_bp': np.sqrt(np.mean(zd**2)),
                'forward_MAE_bp': np.mean(abs(fd)), 'forward_RMSE_bp': np.sqrt(np.mean(fd**2)),
                'forward_short_RMSE_bp': np.sqrt(np.mean(fd[GRID <= 10]**2)),
                'forward_long_RMSE_bp': np.sqrt(np.mean(fd[GRID > 10]**2)),
                'max_D_abs_error': np.max(abs(b.discount[0] - d)),
                'max_D_relative_error': np.max(abs(b.discount[0] / d - 1))})
            curves.append(pd.DataFrame({'scenario': scenario, 'method': method, 'maturity': GRID,
                'true_discount': d, 'estimated_discount': b.discount[0], 'true_spot': z,
                'estimated_spot': b.spot[0], 'true_halfyear_forward': f, 'estimated_halfyear_forward': b.forward[0]}))
            ax.plot(GRID, b.forward[0] * 100, color=COLORS[method], label=LABELS[method])
            for name, t, coupon in targets:
                cf = cashflows(t, coupon); truth_price = float(d @ cf); model_price = price_one(b, cf)
                prices.append({'scenario': scenario, 'method': method, 'instrument': name,
                    'true_price': truth_price, 'model_price': model_price,
                    'price_error_per100': model_price - truth_price, 'label': 'synthetic truth error'})
        ax.set_title('Synthetic: ' + scenario); ax.set_xlabel('Half-year interval end (years)'); ax.set_ylabel('Nominal annual forward (%)')
        ax.ticklabel_format(axis='y', style='plain', useOffset=False); ax.grid(alpha=.2)
        if scenario == 'flat': ax.set_ylim(3.8, 4.3)
    for ax in list(axs.flat)[len(scenarios):]: ax.set_visible(False)
    axs.flat[0].legend(fontsize=8); out.figure('04_known_truth.png', fig)
    out.csv('05_truth/synthetic_metrics.csv', pd.DataFrame(metrics))
    out.csv('05_truth/synthetic_curves.csv', pd.concat(curves, ignore_index=True))
    out.csv('05_truth/synthetic_input_nodes.csv', pd.concat(source_nodes, ignore_index=True))
    out.csv('05_truth/synthetic_pricing.csv', pd.DataFrame(prices))
    fig, axs = plt.subplots(1, len(scenarios), figsize=(4 * len(scenarios), 3.8), layout='constrained', squeeze=False)
    pf = pd.DataFrame(prices)
    for ax, scenario in zip(axs.flat, scenarios):
        g = pf[pf.scenario.eq(scenario) & pf.instrument.eq('coupon15_4pct')]
        ax.bar([LABELS[m] for m in g.method], g.price_error_per100, color=[COLORS[m] for m in g.method])
        ax.axhline(0, color='black', lw=.8); ax.set_title(scenario); ax.set_ylabel('15Y fixed 4% bond price error'); ax.tick_params(axis='x', labelrotation=25)
    out.figure('05_synthetic_pricing.png', fig)


def historical_pricing(batches, methods, out):
    log('V7: real-data fixed-cashflow model disagreement (no true-price labels)')
    rows = []
    for name, t, coupon in [('zero15', 15., 0.), ('coupon15_4pct', 15., .04),
                            ('coupon15_8pct', 15., .08), ('coupon25_4pct', 25., .04)]:
        cf = cashflows(t, coupon)
        for method in methods:
            b = batches[method]
            rows.append(pd.DataFrame({'date': b.dates, 'method': method, 'instrument': name,
                'maturity': t, 'coupon': coupon, 'price_per100': b.price(cf),
                'label': 'hypothetical instrument; model value only'}))
    frame = pd.concat(rows, ignore_index=True)
    out.csv('06_pricing/real_model_prices.csv', frame)
    table = frame.pivot(index=['date', 'instrument'], columns='method', values='price_per100')
    table['common_valid'] = table[list(methods)].notna().all(axis=1)
    table['price_range_per100'] = table[list(methods)].max(axis=1) - table[list(methods)].min(axis=1)
    table.loc[~table.common_valid, 'price_range_per100'] = np.nan
    out.csv('06_pricing/real_model_disagreement.csv', table, index=True)
    summary = []
    for name, g in table.reset_index().groupby('instrument'):
        values = g.loc[g.common_valid, 'price_range_per100']
        summary.append({'instrument': name, 'common_valid_dates': len(values),
                        'mean_model_range_per100': values.mean(),
                        'P95_model_range_per100': values.quantile(.95),
                        'max_model_range_per100': values.max(),
                        'label': 'range is model disagreement, not a confidence interval or known error'})
    out.csv('06_pricing/real_pricing_summary.csv', pd.DataFrame(summary))


def real_cases_and_greeks(wide, methods, out):
    log('V6/V8: real cases, quote perturbations and fixed-contract PV01')
    dates = [pd.Timestamp(d) for d in CASE_DATES if pd.Timestamp(d) in wide.index]
    dates += [wide.index[-1]]; dates = sorted(set(dates))
    case_curves, perturbations, greeks, totals, contracts = [], [], [], [], []
    fig, axs = plt.subplots(len(dates), 2, figsize=(11, 3.5 * len(dates)), layout='constrained', squeeze=False)
    for axes, date in zip(axs, dates):
        series = wide.loc[date].dropna(); original = wide.loc[date]
        instruments = {'target15_4pct': cashflows(15, .04)}
        if pd.notna(original[10.]): instruments['hedge10_fixed'] = cashflows(10, original[10.])
        if pd.notna(original[20.]): instruments['hedge20_fixed'] = cashflows(20, original[20.])
        for name, cf in instruments.items():
            for t, amount in zip(GRID[cf != 0], cf[cf != 0]):
                contracts.append({'date': date, 'instrument': name, 'payment_time': t, 'cashflow': amount})
        for method in methods:
            base = fit_one(original, method, out, 'case', date)
            if base is None: continue
            cf_prices = {name: price_one(base, cf) for name, cf in instruments.items()}
            case_curves.append(base.frame().assign(case_date=date).drop(columns='date'))
            valid = np.isfinite(base.discount[0]); axes[0].plot(GRID[valid], base.par[0, valid] * 100, label=LABELS[method], color=COLORS[method])
            axes[1].plot(GRID[valid], base.forward[0, valid] * 100, color=COLORS[method], label=LABELS[method])
            one_bp_buckets = {name: [] for name in instruments}
            for h_bp in (.5, 1., 2.):
                h = h_bp * BP
                for node in series.index:
                    changed = {}
                    for sign in (-1, 1):
                        shifted = original.copy(); shifted[node] += sign * h
                        changed[sign] = fit_one(shifted, method, out, 'quote_bump', f'{date}/{node}/{sign*h_bp}bp')
                        if h_bp == .5 and changed[sign] is not None:
                            b = changed[sign]
                            perturbations.append({'date': date, 'method': method, 'node': node,
                                'bump_bp': sign * h_bp, 'forward30_change_bp': (b.forward[0, -1] - base.forward[0, -1]) / BP,
                                'max_halfyear_forward_change_bp': np.nanmax(abs(b.forward[0] - base.forward[0])) / BP,
                                'target15_price_change_per100': price_one(b, instruments['target15_4pct']) - cf_prices['target15_4pct'],
                                'negative_intervals': int((b.forward[0] < 0).sum())})
                    for name, cf in instruments.items():
                        down = price_one(changed[-1], cf); up = price_one(changed[1], cf)
                        pv01 = (down - up) / (2 * h) * BP
                        greeks.append({'date': date, 'method': method, 'instrument': name,
                                       'quote_node': node, 'step_bp': h_bp, 'PV01_per100_per1bp': pv01,
                                       'risk_space': 'raw par quote; recalibrated; fixed contract'})
                        if h_bp == 1: one_bp_buckets[name].append(pv01)
                # Parallel quote shifts are distinct from continuous-forward shifts in V9.
                down_series = original.copy(); up_series = original.copy()
                down_series.loc[series.index] -= h; up_series.loc[series.index] += h
                down = fit_one(down_series, method, out, 'parallel_quote', date)
                up = fit_one(up_series, method, out, 'parallel_quote', date)
                for name, cf in instruments.items():
                    pv01 = (price_one(down, cf) - price_one(up, cf)) / (2 * h) * BP
                    totals.append({'date': date, 'method': method, 'instrument': name, 'step_bp': h_bp,
                        'parallel_quote_PV01_per100': pv01,
                        'bucket_sum_PV01_per100': sum(one_bp_buckets[name]) if h_bp == 1 else np.nan,
                        'parallel_minus_bucket_sum': pv01 - sum(one_bp_buckets[name]) if h_bp == 1 else np.nan})
            for tag in ('all_plus_0.5bp', 'short_up_long_down_0.5bp', 'long_plus_0.5bp'):
                shifted = original.copy()
                if tag == 'all_plus_0.5bp': shifted.loc[series.index] += .5 * BP
                elif tag == 'long_plus_0.5bp': shifted.loc[series.index[series.index >= 10]] += .5 * BP
                else:
                    shifted.loc[series.index[series.index <= 3]] += .5 * BP
                    shifted.loc[series.index[series.index >= 10]] -= .5 * BP
                joint = fit_one(shifted, method, out, 'joint_quote', f'{date}/{tag}')
                if joint is not None:
                    perturbations.append({'date': date, 'method': method, 'node': tag, 'bump_bp': np.nan,
                        'forward30_change_bp': (joint.forward[0, -1] - base.forward[0, -1]) / BP,
                        'max_halfyear_forward_change_bp': np.nanmax(abs(joint.forward[0] - base.forward[0])) / BP,
                        'target15_price_change_per100': price_one(joint, instruments['target15_4pct']) - cf_prices['target15_4pct'],
                        'negative_intervals': int((joint.forward[0] < 0).sum())})
        axes[0].scatter(series.index, series.values * 100, c='black', s=12, label='Observed nodes')
        axes[0].set_title(str(date.date()) + ' | Par'); axes[1].set_title(str(date.date()) + ' | Half-year forward')
        axes[1].axhline(0, color='gray', lw=.7)
        for ax in axes: ax.set_xlabel('Maturity / interval end (years)'); ax.set_ylabel('Nominal annual rate (%)'); ax.grid(alpha=.15)
    axs[0, 0].legend(fontsize=8); out.figure('06_real_cases.png', fig)
    out.csv('07_risk/case_curves.csv', pd.concat(case_curves, ignore_index=True))
    out.csv('07_risk/fixed_cashflow_contracts.csv', pd.DataFrame(contracts))
    out.csv('07_risk/quote_perturbations.csv', pd.DataFrame(perturbations))
    gf = pd.DataFrame(greeks); out.csv('07_risk/bucketed_par_quote_PV01.csv', gf)
    out.csv('07_risk/parallel_quote_PV01.csv', pd.DataFrame(totals))
    # Check/report step changes; do not assert differentiability at PCHIP branch changes.
    st = gf.pivot(index=['date', 'method', 'instrument', 'quote_node'], columns='step_bp', values='PV01_per100_per1bp')
    st['max_step_difference_per100'] = st.max(axis=1) - st.min(axis=1)
    out.csv('07_risk/PV01_step_stability.csv', st, index=True)
    latest = dates[-1]
    fig, ax = plt.subplots(figsize=(10, 4), layout='constrained'); width = .8 / len(methods)
    for i, method in enumerate(methods):
        g = gf[gf.date.eq(latest) & gf.method.eq(method) & gf.instrument.eq('target15_4pct') & gf.step_bp.eq(1)].sort_values('quote_node')
        ax.bar(np.arange(len(g)) + (i - (len(methods) - 1) / 2) * width,
               g.PV01_per100_per1bp, width, color=COLORS[method], label=LABELS[method])
    nodes = wide.loc[latest].dropna().index
    ax.set_xticks(np.arange(len(nodes)), [str(t) for t in nodes]); ax.set_xlabel('Raw par quote node (years)')
    ax.set_ylabel('PV01 per 100 face / 1 bp'); ax.set_title('Fixed 15Y 4% bond: ' + str(latest.date()))
    ax.legend(fontsize=8); ax.grid(axis='y', alpha=.2); out.figure('07_quote_PV01.png', fig)


def hedge_experiment(scenarios, methods, out):
    log('V9: matched-factor hedges, oracle and common truth-based P&L')
    weights_rows, pnl_rows, input_rows, truth_greek_rows, signal_rows = [], [], [], [], []
    small = [(s, 0) for s in (-5, -1, 1, 5)] + [(0, s) for s in (-5, -1, 1, 5)]
    stress = [(s, 0) for s in (-25, -10, 10, 25)] + [(0, s) for s in (-25, -10, 10, 25)]
    stress += [(10, 10), (10, -10), (-10, 10), (-10, -10)]
    shocks = [('small', f'({a},{b})bp', np.array([a, b]) * BP, 0.) for a, b in small]
    shocks += [('stress', f'({a},{b})bp', np.array([a, b]) * BP, 0.) for a, b in stress]
    shocks += [('basis_stress', f'parallel_{a}bp', np.zeros(2), a * BP) for a in (-25, 25)]
    for scenario in scenarios:
        d0 = truth_discount(scenario); nodes0 = truth_nodes(d0)
        fixed = [cashflows(15, .04), cashflows(10, nodes0[10]), cashflows(20, nodes0[20])]
        cf_matrix = np.column_stack(fixed)
        truth0 = d0 @ cf_matrix
        base_models, model_greeks = {}, {}
        truth_greeks = np.zeros((2, 3))
        h = BP
        # EVERY model receives the SAME nine quotes from each truth shock.
        for j in range(2):
            theta = np.zeros(2); theta[j] = h
            dm = truth_discount(scenario, -theta); dp = truth_discount(scenario, theta)
            qm = truth_nodes(dm); qp = truth_nodes(dp)
            truth_greeks[j] = (dm @ cf_matrix - dp @ cf_matrix) / (2 * h) * BP
            for sign, nodes in [(-1, qm), (1, qp)]:
                for node, value in nodes.items():
                    input_rows.append({'scenario': scenario, 'factor': j, 'sign': sign,
                        'step_bp': 1, 'quote_node': node, 'par_quote': value, 'label': 'synthetic observed quote'})
            for method in methods:
                model_greeks.setdefault(method, np.full((2, 3), np.nan))
                bm = fit_one(qm, method, out, 'hedge_greek', f'{scenario}/{j}/minus')
                bp = fit_one(qp, method, out, 'hedge_greek', f'{scenario}/{j}/plus')
                if bm is not None and bp is not None:
                    model_greeks[method][j] = (bm.discount[0] @ cf_matrix - bp.discount[0] @ cf_matrix) / (2 * h) * BP
        for j in range(2):
            for k, name in enumerate(('target15', 'H10', 'H20')):
                truth_greek_rows.append({'scenario': scenario, 'factor': ('theta10', 'theta20')[j],
                    'instrument': name, 'PV01_per100_per_factor_bp': truth_greeks[j, k]})
        truth_matrix = truth_greeks[:, 1:]
        oracle_w = np.linalg.solve(truth_matrix, truth_greeks[:, 0])
        out.check(scenario + ': oracle first-order hedge', np.max(abs(truth_matrix @ oracle_w - truth_greeks[:, 0])), 1e-10)
        holdings = {'oracle': oracle_w, 'unhedged': np.zeros(2)}
        for method in methods:
            b = fit_one(nodes0, method, out, 'hedge_base', scenario); base_models[method] = b
            greek = model_greeks[method]
            if b is None or not np.isfinite(greek).all():
                out.fail('hedge_weights', scenario, method, 'base or sensitivity unavailable'); continue
            matrix = greek[:, 1:]; condition = np.linalg.cond(matrix)
            if not np.isfinite(condition) or np.linalg.matrix_rank(matrix) < 2:
                out.fail('hedge_weights', scenario, method, 'singular factor matrix'); continue
            w = np.linalg.solve(matrix, greek[:, 0]); holdings[method] = w
            residual = matrix @ w - greek[:, 0]
            out.check(scenario + '/' + method + ': own factor solve', np.max(abs(residual)) / max(1., np.max(abs(greek[:, 0]))), 1e-8)
            true_residual = truth_greeks[:, 0] - truth_matrix @ w
            weights_rows.append({'scenario': scenario, 'method': method, 'w10': w[0], 'w20': w[1],
                'gross_hedge_units': np.sum(abs(w)), 'condition_number': condition,
                'status': 'ill_conditioned' if condition > 1e8 else 'ok',
                'true_theta10_residual_PV01': true_residual[0],
                'true_theta20_residual_PV01': true_residual[1],
                'true_residual_norm': np.linalg.norm(true_residual),
                'initial_cash_truth_financed': w @ truth0[1:] - truth0[0],
                'initial_target_model_price_error': price_one(b, fixed[0]) - truth0[0]})
            if condition > 1e8: out.fail('hedge_condition', scenario, method, condition)
        for name in ('oracle', 'unhedged'):
            w = holdings[name]; residual = truth_greeks[:, 0] - truth_matrix @ w
            weights_rows.append({'scenario': scenario, 'method': name, 'w10': w[0], 'w20': w[1],
                'gross_hedge_units': np.sum(abs(w)), 'condition_number': np.linalg.cond(truth_matrix) if name == 'oracle' else np.nan,
                'status': 'reference', 'true_theta10_residual_PV01': residual[0],
                'true_theta20_residual_PV01': residual[1], 'true_residual_norm': np.linalg.norm(residual),
                'initial_cash_truth_financed': w @ truth0[1:] - truth0[0], 'initial_target_model_price_error': 0.})
        for family, tag, theta, parallel in shocks:
            ds = truth_discount(scenario, theta, parallel); qs = truth_nodes(ds)
            true_change = (ds - d0) @ cf_matrix
            oracle_pnl = true_change[0] - oracle_w @ true_change[1:]
            for name, w in holdings.items():
                pnl = true_change[0] - w @ true_change[1:]
                predicted = np.nan
                if name in methods:
                    shocked = fit_one(qs, name, out, 'hedge_shock', f'{scenario}/{tag}')
                    base = base_models[name]
                    if shocked is not None:
                        estimated_change = (shocked.discount[0] - base.discount[0]) @ cf_matrix
                        predicted = estimated_change[0] - w @ estimated_change[1:]
                elif name == 'oracle': predicted = pnl
                pnl_rows.append({'scenario': scenario, 'method': name, 'family': family,
                    'shock': tag, 'theta10_bp': theta[0] / BP, 'theta20_bp': theta[1] / BP,
                    'parallel_cont_forward_bp': parallel / BP,
                    'true_PnL_per100_target': pnl, 'oracle_true_PnL': oracle_pnl,
                    'PnL_difference_from_oracle': pnl - oracle_pnl,
                    'own_model_predicted_PnL': predicted,
                    'label': 'synthetic instantaneous revaluation; fixed contracts/holdings; cash unchanged'})
        # E3 is a fair-price synthetic market, not an empirical trading strategy.
        for method, b in base_models.items():
            if b is None: continue
            value = price_one(b, fixed[0]); true_value = truth0[0]
            for halfspread in (0., .01, .05):
                bid, ask = true_value - halfspread, true_value + halfspread
                side = 1 if value > ask + PRICE_TOL else (-1 if value < bid - PRICE_TOL else 0)
                fill = ask if side == 1 else (bid if side == -1 else true_value)
                true_immediate = side * (true_value - fill)
                gap = side * (value - fill)
                out.check(scenario + '/' + method + ': no invented immediate profit', max(0., true_immediate), PRICE_TOL)
                signal_rows.append({'scenario': scenario, 'method': method, 'halfspread_per100': halfspread,
                    'true_mid_price': true_value, 'model_value': value, 'signal_side': side,
                    'model_valuation_gap': gap, 'true_immediate_mark_PnL': true_immediate,
                    'label': 'hypothetical fair-price market; spread is an assumption; not alpha'})
    wf = pd.DataFrame(weights_rows); pf = pd.DataFrame(pnl_rows)
    out.csv('08_hedge/fixed_factor_hedge_weights.csv', wf)
    out.csv('08_hedge/true_factor_sensitivities.csv', pd.DataFrame(truth_greek_rows))
    out.csv('08_hedge/shocked_input_quotes.csv', pd.DataFrame(input_rows))
    out.csv('08_hedge/truth_evaluated_PnL.csv', pf)
    out.csv('08_hedge/valuation_signals_not_alpha.csv', pd.DataFrame(signal_rows))
    summaries = []
    for (scenario, method, family), g in pf.groupby(['scenario', 'method', 'family']):
        summaries.append({'scenario': scenario, 'method': method, 'family': family, 'scenario_count': len(g),
            'max_abs_true_PnL': g.true_PnL_per100_target.abs().max(),
            'scenario_RMS_true_PnL': np.sqrt(np.mean(g.true_PnL_per100_target**2)),
            'max_abs_difference_from_oracle': g.PnL_difference_from_oracle.abs().max(),
            'label': 'equal-weight scenario summary, not a probability estimate'})
    out.csv('08_hedge/hedge_scenario_summary.csv', pd.DataFrame(summaries))
    fig, axs = plt.subplots(1, len(scenarios), figsize=(4 * len(scenarios), 3.8), layout='constrained', squeeze=False)
    order = list(methods) + ['oracle']
    for ax, scenario in zip(axs.flat, scenarios):
        g = wf[wf.scenario.eq(scenario)].set_index('method').reindex(order)
        ax.bar([LABELS[m] for m in order], g.true_residual_norm, color=[COLORS[m] for m in order])
        ax.set_title(scenario); ax.set_ylabel('True residual factor PV01 norm'); ax.tick_params(axis='x', labelrotation=25)
    out.figure('08_true_hedge_exposure.png', fig)
    selected = ['(10,0)bp', '(0,10)bp', '(10,-10)bp', '(25,0)bp', '(0,25)bp']
    fig, axs = plt.subplots(len(scenarios), 1, figsize=(11, 3 * len(scenarios)), layout='constrained', squeeze=False)
    width = .8 / len(order)
    for ax, scenario in zip(axs.flat, scenarios):
        for i, method in enumerate(order):
            g = pf[pf.scenario.eq(scenario) & pf.method.eq(method)].set_index('shock').reindex(selected)
            ax.bar(np.arange(len(selected)) + (i - (len(order) - 1) / 2) * width,
                   g.true_PnL_per100_target, width, label=LABELS[method], color=COLORS[method])
        ax.set_xticks(np.arange(len(selected)), selected); ax.set_ylabel('True hedged P&L / 100 target')
        ax.set_title('Synthetic truth: ' + scenario); ax.axhline(0, c='black', lw=.7); ax.grid(axis='y', alpha=.15)
    axs.flat[0].legend(fontsize=8); out.figure('09_hedge_stress_PnL.png', fig)


def anniversary(date, years):
    year = date.year + years
    return pd.Timestamp(year, date.month, min(date.day, calendar.monthrange(year, date.month)[1]))


def forecast_experiment(batches, methods, out, inference=False):
    log('E1: same-calendar-interval forward comparison and persistence baseline')
    first = batches[methods[0]]; common = np.logical_and.reduce([batches[m].ok for m in methods])
    all_dates = first.dates; dates = all_dates[common]
    columns = ['date', 'past_date', 'end_date', 'method', 'shift_days', 'wait_years', 'horizon_years',
               'past_forward', 'later_spot', 'past_spot_baseline', 'error_bp', 'baseline_error_bp']
    if not len(dates):
        out.csv('09_forecast/forecast_errors.csv', pd.DataFrame(columns=columns)); return
    targets = pd.DatetimeIndex([anniversary(d, -1) for d in dates])
    indices = dates.searchsorted(targets, side='right') - 1
    safe = np.maximum(indices, 0); shift = (targets - dates[safe]).days.to_numpy()
    eligible = (indices >= 0) & (shift <= 7)
    current = dates[eligible]; past = dates[indices[eligible]]
    if not len(current):
        out.csv('09_forecast/forecast_errors.csv', pd.DataFrame(columns=columns)); return
    end = pd.DatetimeIndex([anniversary(d, 1) for d in current])
    a = (current - past).days.to_numpy() / 365.25; horizon = (end - current).days.to_numpy() / 365.25
    old_rows = all_dates.get_indexer(past); new_rows = all_dates.get_indexer(current)
    within = np.logical_and.reduce([((a + horizon) <= batches[m].cap[old_rows]) & (horizon <= batches[m].cap[new_rows]) for m in methods])
    current, past, end = current[within], past[within], end[within]
    a, horizon = a[within], horizon[within]; old_rows, new_rows = old_rows[within], new_rows[within]
    records = []
    for method in methods:
        b = batches[method]
        logs = np.c_[np.zeros(len(all_dates)), np.log(b.discount)]
        def at(rows, t):
            position = t / .5; j = np.floor(position).astype(int); u = position - j
            return logs[rows, j] * (1 - u) + logs[rows, j + 1] * u
        f = 2 * np.expm1((at(old_rows, a) - at(old_rows, a + horizon)) / (2 * horizon))
        z = 2 * np.expm1(-at(new_rows, horizon) / (2 * horizon))
        baseline = 2 * np.expm1(-at(old_rows, horizon) / (2 * horizon))
        records.append(pd.DataFrame({'date': current, 'past_date': past, 'end_date': end,
            'method': method, 'shift_days': (pd.DatetimeIndex([anniversary(d, -1) for d in current]) - past).days,
            'wait_years': a, 'horizon_years': horizon, 'past_forward': f, 'later_spot': z,
            'past_spot_baseline': baseline, 'error_bp': (f - z) / BP, 'baseline_error_bp': (baseline - z) / BP}))
    frame = pd.concat(records, ignore_index=True); out.csv('09_forecast/forecast_errors.csv', frame)
    summary = []
    for method, g in frame.groupby('method'):
        for period, h in [('all', g)] + [(label, g[g.date.dt.year.between(lo, hi)]) for label, lo, hi in
                    [('1991-1999', 1991, 1999), ('2000-2009', 2000, 2009), ('2010-2019', 2010, 2019), ('2020-2026', 2020, 2026)]]:
            if h.empty: continue
            summary.append({'method': method, 'period': period, 'n': len(h), 'bias_bp': h.error_bp.mean(),
                'MAE_bp': h.error_bp.abs().mean(), 'RMSE_bp': np.sqrt(np.mean(h.error_bp**2)),
                'baseline_MAE_bp': h.baseline_error_bp.abs().mean(), 'baseline_RMSE_bp': np.sqrt(np.mean(h.baseline_error_bp**2))})
    out.csv('09_forecast/forecast_summary.csv', pd.DataFrame(summary))
    if inference:
        rows = []
        for method, g in frame.groupby('method'):
            for loss_name in ('absolute', 'squared'):
                loss = ((g.error_bp.abs() - g.baseline_error_bp.abs()) if loss_name == 'absolute' else
                        (g.error_bp**2 - g.baseline_error_bp**2)).to_numpy()
                n = len(loss); centered = loss - np.mean(loss)
                for lag in (126, 252, 504):
                    if n < 2 * lag:
                        rows.append({'method': method, 'loss': loss_name, 'lag': lag, 'status': 'sample_too_short'}); continue
                    long_var = np.dot(centered, centered) / n
                    for k in range(1, lag + 1):
                        long_var += 2 * (1 - k / (lag + 1)) * np.dot(centered[:-k], centered[k:]) / n
                    if long_var < -1e-8:
                        out.fail('HAC', loss_name, method, 'negative long-run variance'); continue
                    se = np.sqrt(max(0., long_var) / n)
                    zstat = np.mean(loss) / se if se > 0 else np.nan
                    rows.append({'method': method, 'loss': loss_name, 'lag': lag, 'status': 'approximate_HAC',
                        'mean_forward_minus_baseline_loss': np.mean(loss), 'standard_error': se,
                        'approximate_z': zstat, 'approximate_two_sided_p': 2 * norm.sf(abs(zstat)),
                        'label': 'overlapping outcomes; report bandwidth sensitivity; not independent samples'})
        out.csv('09_forecast/optional_HAC_loss_comparison.csv', pd.DataFrame(rows))
    g = frame[frame.method.eq(methods[0])].sort_values('date').groupby(frame[frame.method.eq(methods[0])].date.dt.year, sort=True).first()
    fig, axs = plt.subplots(2, 1, figsize=(10, 6), layout='constrained')
    axs[0].plot(g.index, g.past_forward * 100, label='Past forward'); axs[0].plot(g.index, g.later_spot * 100, label='Later spot')
    axs[0].set_ylabel('Nominal annual rate (%)'); axs[0].legend()
    axs[1].plot(g.index, g.error_bp.abs(), label='Forward absolute error'); axs[1].plot(g.index, g.baseline_error_bp.abs(), label='Persistence absolute error')
    axs[1].set_ylabel('Absolute error (bp)'); axs[1].set_xlabel('Result year: first valid observation day'); axs[1].legend()
    fig.suptitle('One-year quote comparison | ' + LABELS[methods[0]])
    out.figure('10_forecast_annual_sample.png', fig)


def compare_after_freezing(wide, batches, peer_dir, out, frozen_hashes):
    """Explicit optional read-only comparison. It NEVER feeds calibration/experiments."""
    for relative, expected in frozen_hashes.items():
        if sha256(out.root / relative) != expected: raise ValueError('Frozen independent output changed.')
    path = peer_dir / 'curve_results.parquet'
    if not path.exists(): raise ValueError('Optional peer directory has no curve_results.parquet.')
    peer = pd.read_parquet(path)
    comparisons = []
    mapping = {'par_linear': 'linear', 'par_pchip': 'pchip'}
    for method, name in mapping.items():
        if method not in batches: continue
        own = batches[method].frame(); own['method'] = name
        aligned = own.merge(peer, on=['date', 'method', 'maturity'], how='outer', suffixes=('_ours', '_peer'), indicator=True, validate='one_to_one')
        for variable in ('par', 'discount', 'spot', 'forward'):
            both = aligned['_merge'].eq('both')
            ours_value = aligned[variable + '_ours']; peer_value = aligned[variable + '_peer']
            both_finite = both & np.isfinite(ours_value) & np.isfinite(peer_value)
            comparisons.append({'method': method, 'variable': variable,
                'matching_keys': int(aligned['_merge'].eq('both').sum()),
                'ours_only': int(aligned['_merge'].eq('left_only').sum()), 'peer_only': int(aligned['_merge'].eq('right_only').sum()),
                'matching_finite_values': int(both_finite.sum()),
                'missing_value_mismatches': int((both & (ours_value.isna() != peer_value.isna())).sum()),
                'max_abs_difference': (ours_value[both_finite] - peer_value[both_finite]).abs().max()})
    out.csv('10_optional_peer/curve_comparison.csv', pd.DataFrame(comparisons))


def write_summary(wide, methods, scenarios, out, config, elapsed):
    text = ['# MH6806 Topic 11 execution summary', '',
            'This report records execution and numerical diagnostics. It is not a trading recommendation.', '',
            f'- Data cutoff: {config["cutoff"]}', f'- Selected historical dates: {len(wide):,}',
            f'- Methods: {", ".join(LABELS[m] for m in methods)}',
            f'- Synthetic structures: {", ".join(scenarios)}', f'- Elapsed seconds: {elapsed:.1f}',
            f'- Logged calculation/coverage failures: {len(out.failures)}',
            '- Prices, PV01 and P&L are per 100 face; rates are decimals; rate differences are bp.', '']
    if config['limit_dates']:
        text += ['**This is a sampled smoke run, not a full-history result.**', '']
    for name, title in [('02_curves/reconstruction_summary.csv', 'Curve calibration'),
                        ('04_heldout/heldout20_summary.csv', 'Withheld 20Y quote'),
                        ('05_truth/synthetic_metrics.csv', 'Known-truth recovery'),
                        ('08_hedge/fixed_factor_hedge_weights.csv', 'Truth-based hedge exposure')]:
        path = out.root / name
        if path.exists():
            frame = pd.read_csv(path)
            # Markdown rendering without requiring tabulate.
            if len(frame.columns) > 8:
                cols = [c for c in ['scenario', 'method', 'valid_dates', 'failed_dates', 'negative_forward_dates',
                    'max_original_price_error', 'spot_RMSE_bp', 'forward_RMSE_bp', 'w10', 'w20',
                    'true_residual_norm', 'condition_number'] if c in frame]
                frame = frame[cols]
            text += ['## ' + title, '', '| ' + ' | '.join(frame.columns) + ' |',
                     '| ' + ' | '.join(['---'] * len(frame.columns)) + ' |']
            for _, row in frame.iterrows():
                vals = [f'{v:.6g}' if isinstance(v, (float, np.floating)) else str(v) for v in row]
                text.append('| ' + ' | '.join(vals) + ' |')
            text.append('')
    text += ['## Interpretation boundaries', '',
        '- Exact calibration is an internal consistency check, not a unique true curve.',
        '- Withheld par quotes are official curve estimates, not executed bond prices.',
        '- Real off-node values are model disagreement; true errors require synthetic truth.',
        '- Hedge P&L is evaluated using one shared truth model, fixed contracts and fixed holdings.',
        '- Large-shock oracle P&L can be nonzero because this is a first-order hedge.',
        '- Quote PV01 and continuous-factor PV01 are different shock spaces.',
        '- Simulated valuation signals are not actual alpha or executable arbitrage.',
        '- Prediction outcomes overlap; optional HAC outputs are approximate.', '',
        'See execution_manifest.json, failure_log.csv, and the numbered output folders for full details.']
    (out.root / 'SUMMARY.md').write_text('\n'.join(text), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data-dir', type=Path, default=SCRIPT_DIR, help='Default: folder containing this .py')
    parser.add_argument('--output-dir', type=Path, default=SCRIPT_DIR / 'topic11_outputs', help='A dated run folder is created here')
    parser.add_argument('--cutoff', default='2026-10-08')
    parser.add_argument('--include-zero-linear', action='store_true', help='Add optional M4 jointly calibrated continuous-zero interpolation')
    parser.add_argument('--all-scenarios', action='store_true', help='Also include inverted and hump synthetic structures')
    parser.add_argument('--skip-forecast', action='store_true', help='Skip optional E1 forecast comparison')
    parser.add_argument('--forecast-inference', action='store_true', help='Add optional HAC bandwidth checks')
    parser.add_argument('--skip-curves-export', action='store_true', help='Save summaries but not full historical curve Parquets')
    parser.add_argument('--limit-dates', type=int, default=None, help='Sample N dates for a smoke run; default is all dates')
    parser.add_argument('--peer-dir', type=Path, default=None, help='Explicit optional peer comparison AFTER independent files are frozen')
    args = parser.parse_args()
    if args.limit_dates is not None and args.limit_dates < 1: parser.error('--limit-dates must be positive')
    args.data_dir = args.data_dir.resolve(); args.output_dir = args.output_dir.resolve()
    if not args.data_dir.is_dir(): parser.error('Data folder does not exist: ' + str(args.data_dir))
    run_dir = args.output_dir / ('run_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    run_dir.mkdir(parents=True, exist_ok=False)
    out = Output(run_dir, [], []); start = time.perf_counter()
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config['created_at_utc'] = datetime.now(timezone.utc).isoformat()
    config['script_sha256'] = sha256(Path(__file__))
    config['runtime'] = {'python': platform.python_version(), 'python_executable': sys.executable,
                          'numpy': np.__version__,
                          'pandas': pd.__version__, 'scipy': scipy.__version__, 'matplotlib': matplotlib.__version__}
    out.js('run_config.json', config)
    log('Reading CSVs from ' + str(args.data_dir))
    log('Writing a new run into ' + str(run_dir))
    try:
        wide, inventory = load_inputs(args.data_dir, args.cutoff, out)
        full_count = len(wide)
        if args.limit_dates and args.limit_dates < len(wide):
            take = np.unique(np.linspace(0, len(wide) - 1, args.limit_dates).astype(int))
            wide = wide.iloc[take]
            log('SMOKE RUN: sampled dates only; do not use as full-history evidence.')
        methods = BASE_METHODS + (('zero_linear',) if args.include_zero_linear else ())
        scenarios = SCENARIOS + (('inverted', 'hump') if args.all_scenarios else ())
        basic_checks(methods, out)
        batches = historical_curves(wide, methods, out, export=not args.skip_curves_export)
        uniqueness_experiment(out)
        differentiation_experiment(out)
        heldout_experiment(wide, methods, batches, out)
        synthetic_experiment(scenarios, methods, out)
        historical_pricing(batches, methods, out)
        real_cases_and_greeks(wide, methods, out)
        hedge_experiment(scenarios, methods, out)
        if not args.skip_forecast: forecast_experiment(batches, methods, out, args.forecast_inference)
        out.csv('01_checks/financial_invariants.csv', pd.DataFrame(out.checks))
        out.csv('failure_log.csv', pd.DataFrame(out.failures, columns=['stage', 'identifier', 'method', 'reason']))
        # Confirm that raw inputs were never modified.
        for item in inventory:
            out.check('input unchanged: ' + item['file'], float(sha256(item['absolute_path']) != item['sha256']), 0)
        out.csv('01_checks/financial_invariants.csv', pd.DataFrame(out.checks))
        frozen = {str(p.relative_to(run_dir)): sha256(p) for p in run_dir.rglob('*') if p.is_file()}
        out.js('independent_frozen_hashes.json', frozen)
        if args.peer_dir: compare_after_freezing(wide, batches, args.peer_dir.resolve(), out, frozen)
        elapsed = time.perf_counter() - start
        out.js('execution_manifest.json', {'status': 'completed', 'config': config,
            'source_date_count': full_count, 'selected_date_count': len(wide),
            'methods': methods, 'scenarios': scenarios, 'financial_checks_passed': True,
            'failure_count': len(out.failures), 'seconds': elapsed,
            'scope': 'sampled smoke run' if args.limit_dates else 'full selected history',
            'limitations': ['hypothetical fixed-coupon tools', 'synthetic truth for hedge evaluation',
                            'no actual execution/financing costs in hedge experiment']})
        write_summary(wide, methods, scenarios, out, config, elapsed)
        log(f'Completed in {elapsed:.1f} seconds. Logged failures: {len(out.failures)}')
        print('\nOpen this report:\n' + str(run_dir / 'SUMMARY.md'), flush=True)
    except Exception as error:
        out.csv('01_checks/financial_invariants.csv', pd.DataFrame(out.checks,
            columns=['check', 'max_error', 'tolerance', 'passed']))
        out.js('execution_manifest.json', {'status': 'failed', 'config': config,
               'error_type': type(error).__name__, 'message': str(error), 'seconds': time.perf_counter() - start})
        out.csv('failure_log.csv', pd.DataFrame(out.failures, columns=['stage', 'identifier', 'method', 'reason']))
        print('\nERROR: ' + str(error) + '\nDiagnostics: ' + str(run_dir), file=sys.stderr, flush=True)
        raise


if __name__ == '__main__':
    main()
