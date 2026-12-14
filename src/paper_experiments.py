#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Paper experiments built on curve_validation.py (the original validation script).

curve_validation.py is imported unchanged, so its SHA-256 matches the archived run.
Every new experiment is written to a separate run folder:

  X1  multi-maturity same-date leave-one-out (1,2,3,5,7,10,20Y), split at the
      6 Dec 2021 Treasury methodology change
  X2  extended known-truth recovery and off-node pricing: adds a 15Y step
      (break between quoted nodes) and runs the inverted/hump shapes that the
      original script implements but never ran
  X3  common-factor hedge on all six truths, reusing the original hedge code
  X4  hedge finite-difference step sensitivity (0.25--5 bp)
  X5  deterministic price-relevant null direction v = e(15) - e(15.5)
      (Proposition 2) on every historical date, compared with the daily
      cross-method model range for the same 15Y 4% contract

Usage (same four Treasury CSVs as curve_validation.py):
  python paper_experiments.py --data-dir <folder with CSVs> --output-dir <out> --include-m4
--include-m4 adds the monotone convex construction (M4) and reruns every method-dependent
experiment of curve_validation.py with four methods; this is the configuration used in the paper.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('curve_validation', HERE / 'curve_validation.py')
t = importlib.util.module_from_spec(spec)
sys.modules['curve_validation'] = t
spec.loader.exec_module(t)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

GRID, NODES, BP, FACE = t.GRID, t.NODES, t.BP, t.FACE
METHODS = t.BASE_METHODS
HOLDOUT_MATURITIES = (1., 2., 3., 5., 7., 10., 20.)
SWITCH_DATE = pd.Timestamp('2021-12-06')
SCENARIOS_EXT = ('flat', 'upward', 'step10', 'step15', 'inverted', 'hump')
HEDGE_STEPS_BP = (.25, .5, 1., 2., 5.)
# Validated categorical slots 1-3 (dataviz reference palette); reference ink for truth.
COLORS = {'par_linear': '#257de0', 'par_pchip': '#f47230', 'log_discount_linear': '#00b894',
          'monotone_convex': '#f2a600'}
STYLES = {'par_linear': '-', 'par_pchip': '--', 'log_discount_linear': ':', 'monotone_convex': '-.'}
LABELS = {'par_linear': 'M1 par linear', 'par_pchip': 'M2 par PCHIP', 'log_discount_linear': 'M3 log-D linear',
          'monotone_convex': 'M4 monotone convex'}
M4_POSITIVITY = True
INK, INK2 = '#191919', '#666666'
I145, I15, I155, I16 = 28, 29, 30, 31          # GRID indices of 14.5, 15, 15.5, 16 years

_base_truth = t.truth_discount


def truth_discount(scenario, theta=(0., 0.), parallel=0.):
    """Original truth generator plus a 15Y step (2.5% -> 5.5% at 15Y, between nodes)."""
    if scenario != 'step15':
        return _base_truth(scenario, theta, parallel)
    tt = GRID
    integral = .025 * np.minimum(tt, 15) + .055 * np.maximum(tt - 15, 0)
    sigma = 2.
    for amplitude, center in zip(theta, (10., 20.)):
        g = sigma * np.sqrt(np.pi / 2) * (t.erf((tt - center) / (np.sqrt(2) * sigma))
                                          - t.erf(-center / (np.sqrt(2) * sigma)))
        integral = integral + amplitude * g
    return np.exp(-(integral + parallel * tt))


t.truth_discount = truth_discount     # used by synthetic_experiment / hedge_experiment

_mc_spec = importlib.util.spec_from_file_location('monotone_convex', HERE / 'monotone_convex.py')
mc = importlib.util.module_from_spec(_mc_spec); sys.modules['monotone_convex'] = mc; _mc_spec.loader.exec_module(mc)
_base_fit_batch = t.fit_batch


def fit_batch(wide, method):
    """Original fit_batch plus M4 'monotone_convex'; post-processing copied from the original."""
    if method != 'monotone_convex':
        return _base_fit_batch(wide, method)
    y = wide.reindex(columns=NODES).to_numpy(float)
    masks = np.isfinite(y)
    par = np.full((len(wide), len(GRID)), np.nan); d = np.full_like(par, np.nan)
    cap = np.array([NODES[m][-1] if m.any() else np.nan for m in masks])
    status = np.full(len(wide), 'missing_short_anchor_or_insufficient_nodes', dtype=object)
    usable = masks[:, 0] & (masks.sum(axis=1) >= 2)
    for pattern in np.unique(masks[usable], axis=0):
        rows = np.flatnonzero(usable & np.all(masks == pattern, axis=1))
        x = NODES[pattern]; values = y[rows][:, pattern]
        target = GRID[GRID <= x[-1]]
        d3 = t.solve_segments(x, values)                       # M3 solution as Newton start
        idx = np.round(2 * x).astype(int) - 1
        fd0 = -np.diff(np.c_[np.zeros(len(rows)), np.log(d3[:, idx])], axis=1) / np.diff(np.r_[0., x])
        D, fd, ok, err = mc.calibrate(x, values, GRID, fd0, positivity=M4_POSITIVITY)
        D[~ok] = np.nan
        d[np.ix_(rows, np.arange(len(target)))] = D
        status[rows] = 'ok'
    coverage = GRID[None, :] <= cap[:, None]
    good = usable & np.all(np.where(coverage, np.isfinite(d) & (d > 0), True), axis=1)
    status[usable & ~good] = 'calculation_failed: discount calibration'
    d[~good] = np.nan
    par = 2 * (1 - d) / np.cumsum(np.nan_to_num(d), axis=1)
    with np.errstate(divide='ignore', invalid='ignore'):
        spot = 2 * np.expm1(-np.log(d) / (2 * GRID))
        prior = np.c_[np.ones(len(wide)), d[:, :-1]]
        forward = 2 * np.expm1(np.log(prior / d))
    sums = np.cumsum(np.nan_to_num(d), axis=1)
    price_error = FACE * (par / 2 * sums + d) - FACE
    original_prices = FACE * (y / 2 * sums[:, t.NODE_INDEX] + d[:, t.NODE_INDEX])
    bad_price = good & (np.nanmax(np.abs(np.where(masks, original_prices - FACE, 0)), axis=1) > t.PRICE_TOL)
    bad_rate = good & np.any(coverage & (~np.isfinite(spot) | ~np.isfinite(forward)), axis=1)
    failed = bad_price | bad_rate
    status[failed] = 'calculation_failed: repricing or rates'
    for array in (par, d, spot, forward, price_error):
        array[(~good) | failed] = np.nan
    return t.Batch(method, pd.DatetimeIndex(wide.index), y, cap, par, d, spot, forward, price_error, status)


def register_m4():
    t.fit_batch = fit_batch
    t.LABELS['monotone_convex'] = 'Monotone convex'
    t.COLORS['monotone_convex'] = COLORS['monotone_convex']


def m4_diagnostics(wide, out):
    """How often the positivity collar binds, and its effect on the 15Y contract value."""
    t.log('M4 diagnostics: positivity collar')
    global M4_POSITIVITY
    keep = M4_POSITIVITY
    M4_POSITIVITY = True; a = fit_batch(wide, 'monotone_convex')
    M4_POSITIVITY = False; b = fit_batch(wide, 'monotone_convex')
    M4_POSITIVITY = keep
    cf = t.cashflows(15, .04)
    dp = np.abs(a.price(cf) - b.price(cf))
    dfw = np.nanmax(np.abs(a.forward - b.forward), axis=1) / BP
    neg_a = np.any(a.forward < 0, axis=1); neg_b = np.any(b.forward < 0, axis=1)
    out.csv('M4_diagnostics/positivity_collar_per_date.csv', pd.DataFrame({
        'date': a.dates, 'collar_changes_curve': dfw > 1e-8, 'max_halfyear_forward_change_bp': dfw,
        'target15_price_change_per100': dp, 'negative_halfyear_forward_with_collar': neg_a,
        'negative_halfyear_forward_without_collar': neg_b}))
    out.js('M4_diagnostics/positivity_collar_summary.json', {
        'dates': len(a.dates), 'ok_with_collar': int(a.ok.sum()), 'ok_without_collar': int(b.ok.sum()),
        'dates_where_collar_changes_curve': int((dfw > 1e-8).sum()),
        'max_halfyear_forward_change_bp': float(np.nanmax(dfw)),
        'max_target15_price_change_per100': float(np.nanmax(dp)),
        'negative_forward_dates_with_collar': int(neg_a.sum()),
        'negative_forward_dates_without_collar': int(neg_b.sum())})


def style_axes(ax):
    ax.grid(axis='y', color='#e6e6e6', lw=.6)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color('#bdbdbd')
    ax.tick_params(colors=INK2, labelsize=8)
    ax.yaxis.label.set_color(INK); ax.xaxis.label.set_color(INK)


# ---------------------------------------------------------------- X1 holdout
def multi_holdout(wide, out):
    t.log('X1: multi-maturity same-date leave-one-out')
    complete = wide[wide.notna().all(axis=1)].copy()
    full = {m: t.fit_batch(complete, m) for m in METHODS}
    rows = []
    for T in HOLDOUT_MATURITIES:
        k = int(round(2 * T)) - 1
        hidden = complete.copy(); hidden[T] = np.nan
        fits = {m: t.fit_batch(hidden, m) for m in METHODS}
        common = np.logical_and.reduce([fits[m].ok & full[m].ok for m in METHODS])
        actual = complete[T].to_numpy()
        for m in METHODS:
            b = fits[m]
            sums = np.cumsum(np.nan_to_num(b.discount), axis=1)
            price = FACE * (actual / 2 * sums[:, k] + b.discount[:, k]) - FACE
            for i, date in enumerate(complete.index):
                if not common[i]:
                    out.fail('X1_holdout', date, m, f'{T}Y common fit unavailable'); continue
                rows.append({'date': date, 'withheld_maturity': T, 'method': m,
                             'observed_par': actual[i], 'estimated_par': b.par[i, k],
                             'error_bp': (b.par[i, k] - actual[i]) / BP,
                             'fixed_coupon_price_error_per100': price[i],
                             'period': 'pre_2021-12-06' if date < SWITCH_DATE else 'post_2021-12-06'})
    per = pd.DataFrame(rows)
    out.csv('X1_holdout/holdout_per_date.csv', per)
    summary = []
    for (T, m, period), g in pd.concat([per, per.assign(period='all')]).groupby(
            ['withheld_maturity', 'method', 'period']):
        e = g.error_bp
        summary.append({'withheld_maturity': T, 'method': m, 'period': period, 'n_dates': len(g),
                        'MAE_bp': e.abs().mean(), 'RMSE_bp': np.sqrt((e ** 2).mean()),
                        'P95_abs_bp': e.abs().quantile(.95), 'mean_signed_bp': e.mean(),
                        'price_MAE_per100': g.fixed_coupon_price_error_per100.abs().mean()})
    sm = pd.DataFrame(summary)
    rank = sm.copy(); rank['rank_by_MAE'] = rank.groupby(['withheld_maturity', 'period']).MAE_bp.rank()
    out.csv('X1_holdout/holdout_summary.csv', rank)

    fig, axs = plt.subplots(1, 2, figsize=(12, 3.9), layout='constrained', sharey=True)
    for ax, period, title in zip(axs, ('pre_2021-12-06', 'post_2021-12-06'),
                                 ('Before 6 Dec 2021', 'From 6 Dec 2021 (monotone convex)')):
        g = sm[sm.period.eq(period)]
        x = np.arange(len(HOLDOUT_MATURITIES)); w = .8 / len(METHODS)
        for j, m in enumerate(METHODS):
            v = g[g.method.eq(m)].set_index('withheld_maturity').reindex(HOLDOUT_MATURITIES).MAE_bp
            ax.bar(x + (j - (len(METHODS) - 1) / 2) * w, v, w - .02, color=COLORS[m], label=LABELS[m],
                   edgecolor='white', linewidth=1)
        n = int(g.n_dates.iloc[0])
        ax.set_xticks(x, [f'{T:g}Y' for T in HOLDOUT_MATURITIES])
        ax.set_title(f'{title}  (n = {n:,} dates)', fontsize=9, color=INK, loc='left')
        ax.set_xlabel('Withheld quotation'); style_axes(ax)
    axs[0].set_ylabel('Withheld par-yield MAE (bp)')
    axs[0].legend(fontsize=8, frameon=False, loc='upper left')
    out.figure('X1_holdout_MAE_by_maturity.png', fig)
    return sm


# -------------------------------------------------------- X4 hedge step test
def hedge_step_sensitivity(out):
    t.log('X4: hedge finite-difference step sensitivity')
    rows = []
    for scenario in SCENARIOS_EXT:
        d0 = truth_discount(scenario); nodes0 = t.truth_nodes(d0)
        cf = np.column_stack([t.cashflows(15, .04), t.cashflows(10, nodes0[10]), t.cashflows(20, nodes0[20])])
        href = .01 * BP
        truth = np.zeros((2, 3))
        for j in range(2):
            e = np.eye(2)[j] * href
            truth[j] = (truth_discount(scenario, -e) - truth_discount(scenario, e)) @ cf / (2 * href) * BP
        for step in HEDGE_STEPS_BP:
            h = step * BP
            for m in METHODS:
                g = np.zeros((2, 3))
                for j in range(2):
                    e = np.eye(2)[j] * h
                    bm = t.fit_one(t.truth_nodes(truth_discount(scenario, -e)), m)
                    bp = t.fit_one(t.truth_nodes(truth_discount(scenario, e)), m)
                    g[j] = (bm.discount[0] - bp.discount[0]) @ cf / (2 * h) * BP
                w = np.linalg.solve(g[:, 1:], g[:, 0])
                res = truth[:, 0] - truth[:, 1:] @ w
                rows.append({'scenario': scenario, 'method': m, 'step_bp': step, 'w10': w[0], 'w20': w[1],
                             'condition_number': np.linalg.cond(g[:, 1:]),
                             'true_theta10_residual_PV01': res[0], 'true_theta20_residual_PV01': res[1],
                             'true_residual_norm': np.linalg.norm(res),
                             'unhedged_norm': np.linalg.norm(truth[:, 0])})
    df = pd.DataFrame(rows)
    df['reduction_vs_unhedged_pct'] = 100 * (1 - df.true_residual_norm / df.unhedged_norm)
    out.csv('X4_hedge_steps/hedge_step_sensitivity.csv', df)
    piv = df.pivot_table(index=['scenario', 'method'], columns='step_bp', values='true_residual_norm')
    piv['max_minus_min'] = piv.max(axis=1) - piv.min(axis=1)
    out.csv('X4_hedge_steps/residual_norm_by_step.csv', piv, index=True)
    return df


# ------------------------------------------------- X5 deterministic null dir
def null_direction_history(wide, out):
    t.log('X5: deterministic null direction e(15)-e(15.5) on every date')
    cf15 = t.cashflows(15, .04)
    v = np.zeros(len(GRID)); v[I15] = 1; v[I155] = -1
    if abs(cf15 @ v - 102) > 1e-12:
        raise ValueError('target cash flow at 15Y should be 102')
    y = wide.reindex(columns=NODES).to_numpy(float)
    batches = {m: t.fit_batch(wide, m) for m in METHODS}
    frames, max_reprice = [], 0.
    for m, b in batches.items():
        D = b.discount
        eps_up = np.minimum(D[:, I145] - D[:, I15], D[:, I155] - D[:, I16])
        eps_dn = (D[:, I15] - D[:, I155]) / 2
        p = b.price(cf15)
        # Explicit check: every observed calibration bond keeps its price at eps_up.
        Dp = D + eps_up[:, None] * v[None, :]
        for D_ in (D, Dp):
            s = np.cumsum(np.nan_to_num(D_), axis=1)
            pr = FACE * (y / 2 * s[:, t.NODE_INDEX] + D_[:, t.NODE_INDEX]) - FACE
            max_reprice = max(max_reprice, float(np.nanmax(np.abs(np.where(np.isfinite(y), pr, 0)))))
        frames.append(pd.DataFrame({'date': b.dates, 'method': m, 'model_price': p,
                                    'eps_up': eps_up, 'eps_down': eps_dn,
                                    'price_up_per100': 102 * eps_up, 'price_down_per100': 102 * eps_dn,
                                    'interval_width_per100': 102 * (eps_up + eps_dn)}))
    out.check('X5: calibration prices unchanged along null direction', max_reprice, t.PRICE_TOL)
    long = pd.concat(frames, ignore_index=True)
    wide_p = long.pivot(index='date', columns='method', values='model_price')
    base3 = [m for m in t.BASE_METHODS if m in wide_p]
    model_range = (wide_p[base3].max(axis=1) - wide_p[base3].min(axis=1)).rename('three_method_range_per100')
    all_range = (wide_p.max(axis=1) - wide_p.min(axis=1)).rename('all_method_range_per100')
    long = long.merge(model_range, left_on='date', right_index=True).merge(all_range, left_on='date', right_index=True)
    out.csv('X5_null_direction/null_direction_per_date.csv', long)
    rows = []
    for m, g in long.groupby('method'):
        rows.append({'method': m, 'dates': len(g),
                     'up_mean': g.price_up_per100.mean(), 'up_P5': g.price_up_per100.quantile(.05),
                     'up_median': g.price_up_per100.median(), 'up_P95': g.price_up_per100.quantile(.95),
                     'width_mean': g.interval_width_per100.mean(),
                     'width_median': g.interval_width_per100.median(),
                     'width_min': g.interval_width_per100.min(),
                     'model_range_mean': g.three_method_range_per100.mean(),
                     'all_method_range_mean': g.all_method_range_per100.mean(),
                     'share_dates_width_ge_all_method_range': (g.interval_width_per100 >= g.all_method_range_per100).mean(),
                     'share_dates_width_ge_model_range': (g.interval_width_per100 >= g.three_method_range_per100).mean(),
                     'share_dates_up_ge_model_range': (g.price_up_per100 >= g.three_method_range_per100).mean()})
    sm = pd.DataFrame(rows); out.csv('X5_null_direction/null_direction_summary.csv', sm)

    g = long[long.method.eq('par_linear')].set_index('date').sort_index()
    monthly = g[['interval_width_per100', 'price_up_per100', 'three_method_range_per100',
                 'all_method_range_per100']].resample('ME').median()
    fig, ax = plt.subplots(figsize=(10, 3.8), layout='constrained')
    ax.plot(monthly.index, monthly.interval_width_per100, color='#257de0', lw=2,
            label='Single null direction: admissible price interval (M1 base curve)')
    rng_col, rng_lab = (('all_method_range_per100', 'Cross-method model range (M1-M4)') if len(METHODS) > 3
                        else ('three_method_range_per100', 'Cross-method model range (M1-M3)'))
    ax.plot(monthly.index, monthly[rng_col], color='#f47230', lw=2, ls='--', label=rng_lab)
    ax.axvline(SWITCH_DATE, color='#bdbdbd', lw=1)
    ax.text(SWITCH_DATE, 0.02, ' Treasury method change', fontsize=7, color=INK2, va='bottom',
            transform=ax.get_xaxis_transform())
    ax.set_ylabel('15Y 4% bond, per 100 face'); ax.set_xlabel('Monthly median of daily values')
    ax.legend(fontsize=8, frameon=False, loc='lower left', bbox_to_anchor=(0, 1.0), ncol=2)
    style_axes(ax); ax.set_ylim(bottom=0)
    out.figure('X5_null_interval_vs_model_range.png', fig)

    # worked date (last date): curve-level picture of the perturbation at eps_up
    last = wide.index[-1]; b = batches['par_linear']; i = len(b.dates) - 1
    D = b.discount[i]; eu = (np.minimum(D[I145] - D[I15], D[I155] - D[I16]))
    Dp = D + eu * v
    z0, f0 = t.rate_arrays(D); z1, f1 = t.rate_arrays(Dp)
    out.csv('X5_null_direction/worked_date_curves.csv', pd.DataFrame({
        'date': last, 'maturity': GRID, 'discount_base': D, 'discount_perturbed': Dp,
        'spot_change_bp': (z1 - z0) / BP, 'forward_change_bp': (f1 - f0) / BP}))
    return sm


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data-dir', type=Path, default=HERE)
    ap.add_argument('--output-dir', type=Path, default=HERE.parent / 'outputs' / 'experiments')
    ap.add_argument('--cutoff', default='2026-10-08')
    ap.add_argument('--include-m4', action='store_true',
                    help='Add M4 monotone convex and rerun every method-dependent experiment with four methods')
    a = ap.parse_args()
    global METHODS
    if a.include_m4:
        register_m4(); METHODS = t.BASE_METHODS + ('monotone_convex',)
    run = a.output_dir.resolve() / ('ext_' + datetime.now().strftime('%Y%m%d_%H%M%S'))
    run.mkdir(parents=True, exist_ok=False)
    out = t.Output(run, [], []); start = time.perf_counter()
    wide, inventory = t.load_inputs(a.data_dir.resolve(), a.cutoff, out)
    if a.include_m4:
        t.basic_checks(METHODS, out)
        batches = t.historical_curves(wide, METHODS, out, export=False)
        t.heldout_experiment(wide, METHODS, batches, out)
        t.historical_pricing(batches, METHODS, out)
        t.real_cases_and_greeks(wide, METHODS, out)
        t.forecast_experiment(batches, METHODS, out)
        m4_diagnostics(wide, out)
    multi_holdout(wide, out)
    t.log('X2/X3: extended known-truth recovery, pricing and hedges (original functions)')
    t.synthetic_experiment(SCENARIOS_EXT, METHODS, out)
    t.hedge_experiment(SCENARIOS_EXT, METHODS, out)
    hedge_step_sensitivity(out)
    null_direction_history(wide, out)
    for item in inventory:
        out.check('input unchanged: ' + item['file'], float(sha(item['absolute_path']) != item['sha256']), 0)
    out.csv('checks.csv', pd.DataFrame(out.checks))
    out.csv('failure_log.csv', pd.DataFrame(out.failures, columns=['stage', 'identifier', 'method', 'reason']))
    out.js('run_manifest.json', {
        'status': 'completed', 'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'seconds': time.perf_counter() - start, 'cutoff': a.cutoff, 'dates': len(wide),
        'base_script_sha256': sha(HERE / 'curve_validation.py'), 'extension_script_sha256': sha(__file__),
        'inputs': inventory, 'methods': METHODS, 'm4_positivity_collar': M4_POSITIVITY, 'scenarios': SCENARIOS_EXT, 'holdout_maturities': HOLDOUT_MATURITIES,
        'hedge_steps_bp': HEDGE_STEPS_BP, 'checks_passed': len(out.checks), 'failures': len(out.failures),
        'runtime': {'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__,
                    'scipy': t.scipy.__version__, 'matplotlib': matplotlib.__version__}})
    t.log(f'Done in {time.perf_counter() - start:.1f}s -> {run}')


if __name__ == '__main__':
    main()
