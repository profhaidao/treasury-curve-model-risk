#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build every figure (vector PDF) and table (LaTeX booktabs snippet) used in the paper
from the two frozen runs:

  --base-run  output folder of curve_validation.py                (coverage table)
  --full-run  output folder of paper_experiments.py --include-m4  (everything else)

Usage:
  python make_paper_assets.py --base-run <run_...> --full-run <ext_...> --data-dir <raw CSVs> --out <folder>
writes <out>/figures/*.pdf and <out>/tables/*.tex. No number in the tables is typed by hand.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

M = ['par_linear', 'par_pchip', 'log_discount_linear', 'monotone_convex']
SHORT = {'par_linear': 'M1', 'par_pchip': 'M2', 'log_discount_linear': 'M3', 'monotone_convex': 'M4'}
LONG = {'par_linear': 'M1 par linear', 'par_pchip': 'M2 par PCHIP',
        'log_discount_linear': 'M3 log-discount linear', 'monotone_convex': 'M4 monotone convex'}
# Categorical slots 1-4 of the validated reference palette; truth drawn in text ink.
COL = {'par_linear': '#257de0', 'par_pchip': '#f47230', 'log_discount_linear': '#00b894',
       'monotone_convex': '#f2a600'}
LS = {'par_linear': '-', 'par_pchip': '--', 'log_discount_linear': ':', 'monotone_convex': '-.'}
INK, INK2, GRID_C = '#191919', '#666666', '#e6e6e6'
SCEN = ['flat', 'upward', 'step10', 'step15', 'inverted', 'hump']
SCEN_LABEL = {'flat': 'Flat', 'upward': 'Smooth upward', 'step10': 'Step at 10Y (node)',
              'step15': 'Step at 15Y (between nodes)', 'inverted': 'Inverted', 'hump': 'Humped'}
SWITCH = pd.Timestamp('2021-12-06')

plt.rcParams.update({
    'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix', 'font.size': 9,
    'axes.titlesize': 9, 'axes.labelsize': 9, 'legend.fontsize': 8,
    'xtick.labelsize': 8, 'ytick.labelsize': 8, 'pdf.fonttype': 42,
    'axes.edgecolor': '#bdbdbd', 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
})


def style(ax, ygrid=True):
    if ygrid:
        ax.grid(axis='y', color=GRID_C, lw=.6)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.set_axisbelow(True)


def read(run, rel):
    return pd.read_csv(Path(run) / rel, encoding='utf-8-sig')


def fmt(x, nd):
    if pd.isna(x):
        return '--'
    s = f'{x:,.{nd}f}'
    return s.replace('-', '$-$') if s.startswith('-') else s


def bold_min(values, nd, absolute=True):
    """Format a row; the best (smallest, or smallest |x|) value in bold. Ties within rounding all bold."""
    v = np.array(values, float)
    key = np.abs(v) if absolute else v
    best = np.nanmin(np.round(key, nd))
    return [('\\textbf{' + fmt(x, nd) + '}') if np.round(k, nd) == best else fmt(x, nd) for x, k in zip(v, key)]


def sci(x, nd=1):
    m, e = f'{x:.{nd}e}'.split('e')
    return f'${m}\\times10^{{{int(e)}}}$'


def write_table(out, name, body, caption, label, colspec, header, note=None, size='\\small'):
    lines = ['\\begin{table}[htbp]', '\\centering', size,
             f'\\caption{{{caption}}}', f'\\label{{{label}}}',
             f'\\begin{{tabular}}{{{colspec}}}', '\\toprule', header + ' \\\\', '\\midrule']
    lines += body
    lines += ['\\bottomrule', '\\end{tabular}']
    if note:
        lines += ['\\par\\smallskip', '\\begin{minipage}{0.95\\linewidth}\\footnotesize ' + note + '\\end{minipage}']
    lines += ['\\end{table}']
    (out / 'tables' / f'{name}.tex').write_text('\n'.join(lines) + '\n', encoding='utf-8')


# ---------------------------------------------------------------- tables
def table_coverage(base, out):
    c = read(base, '00_data/coverage.csv'); c['date'] = pd.to_datetime(c.date)
    rows = []
    for (n, h20, h30), g in c.groupby(['node_count', 'has_20y', 'has_30y']):
        what = ('All nine maturities' if n == 9 else ('20Y missing' if not h20 else '30Y missing'))
        rule = ('Curve to 30Y' if h30 else 'Curve to 20Y; no extrapolation')
        rows.append((g.date.min(), f'{what} & {len(g):,} & {g.date.min():%Y-%m-%d} & {g.date.max():%Y-%m-%d} & {rule} \\\\'))
    body = [r for _, r in sorted(rows)]
    body += ['\\midrule', f'Total & {len(c):,} & {c.date.min():%Y-%m-%d} & {c.date.max():%Y-%m-%d} & \\\\']
    write_table(out, 'tab_coverage', body, 'Sample coverage of the nine par-yield maturities',
                'tab:coverage', 'lrccl',
                'Quoted maturities & Dates & First & Last & Construction horizon',
                'Maturities 0.5, 1, 2, 3, 5, 7, 10, 20 and 30 years. One date with no quotation '
                '(11 October 2010) and dates after the 8 October 2026 cutoff are excluded. Missing '
                'quotations are not filled from other dates.')


def table_calibration(full, out):
    r = read(full, '02_curves/reconstruction_summary.csv').set_index('method').loc[M]
    body = []
    for m, x in r.iterrows():
        res = f'{x.max_original_price_error:.1e}'.replace('e-', '\\times10^{-') + '}'
        body.append(f'{LONG[m]} & {int(x.valid_dates):,} & ${res}$ & {int(x.negative_forward_dates):,} & '
                    f'{int(x.negative_forward_intervals):,} & {fmt(x.minimum_forward_percent, 3)} \\\\')
    write_table(out, 'tab_calibration', body, 'Calibration consistency on the historical panel',
                'tab:calibration', 'lrcrrr',
                'Method & Valid dates & Max.\\ residual & Neg.\\ fwd dates & Neg.\\ intervals & Min.\\ fwd (\\%)',
                'Residual: largest absolute difference between the model price and par for any observed '
                'calibration bond on any date, per 100 face value (tolerance $10^{-8}$). Forwards are '
                'half-year interval rates with semiannual compounding.')


def table_null(full, out):
    s = read(full, 'X5_null_direction/null_direction_summary.csv').set_index('method').loc[M]
    body = [f'{LONG[m]} & {fmt(x.up_mean, 2)} & {fmt(x.up_P5, 2)}--{fmt(x.up_P95, 2)} & {fmt(x.width_mean, 2)} & '
            f'{fmt(x.width_min, 2)} & {100 * x.share_dates_width_ge_all_method_range:.1f} \\\\' for m, x in s.iterrows()]
    rng = s.all_method_range_mean.iloc[0]
    write_table(out, 'tab_null', body,
                'Price interval generated by the null direction $\\mathbf v=\\mathbf e_{30}-\\mathbf e_{31}$, 9,199 dates',
                'tab:null', 'lccccc',
                'Base curve & Up-move & P5--P95 & Width & Min.\\ width & Width $\\geq$ range (\\%)',
                'Fixed 15Y bond with 4\\% annual coupon, per 100 face value. Up-move: $102\\,\\varepsilon^{\\max}_{+}$; '
                'width: $102(\\varepsilon^{\\max}_{+}+\\varepsilon^{\\max}_{-})$, the admissible interval along '
                f'$\\mathbf v$ that keeps discount factors non-increasing (Proposition~\\ref{{prop:nulldir}}). Range: daily '
                f'maximum minus minimum of the four model values for the same contract (mean {rng:.2f}). '
                'Calibration prices along $\\mathbf v$ were verified on every date (maximum deviation below $10^{-8}$).')


def table_holdout(full, out):
    s = read(full, 'X1_holdout/holdout_summary.csv')
    mats = sorted(s.withheld_maturity.unique())
    body = []
    for period, title in (('all', 'Panel A: full sample'), ('pre_2021-12-06', 'Panel B: before 6 December 2021'),
                          ('post_2021-12-06', 'Panel C: from 6 December 2021')):
        g = s[s.period.eq(period)]
        n = int(g.n_dates.iloc[0])
        body.append(f'\\multicolumn{{5}}{{l}}{{\\textit{{{title} ({n:,} dates)}}}} \\\\')
        for T in mats:
            v = g[g.withheld_maturity.eq(T)].set_index('method').loc[M].MAE_bp.to_numpy()
            body.append(f'{T:g}Y & ' + ' & '.join(bold_min(v, 2)) + ' \\\\')
        if period != 'post_2021-12-06':
            body.append('\\addlinespace')
    write_table(out, 'tab_holdout', body, 'Same-date withheld-quotation errors (MAE, bp)', 'tab:holdout',
                'lcccc', 'Withheld & M1 & M2 & M3 & M4',
                'Each quotation is removed in turn on the 7,266 dates with all nine maturities, the curve is '
                'rebuilt from the remaining eight, and the implied par yield is compared with the published value. '
                'Bold: lowest MAE in the row (ties at two decimals all bold).')


def table_truth(full, out):
    m = read(full, '05_truth/synthetic_metrics.csv')
    p = read(full, '05_truth/synthetic_pricing.csv')
    p = p[p.instrument.eq('coupon15_4pct')]
    body = ['\\multicolumn{5}{l}{\\textit{Panel A: half-year forward RMSE (bp)}} \\\\']
    for sc in SCEN:
        v = m[m.scenario.eq(sc)].set_index('method').loc[M].forward_RMSE_bp.to_numpy()
        body.append(f'{SCEN_LABEL[sc]} & ' + ' & '.join(bold_min(v, 2)) + ' \\\\')
    body += ['\\addlinespace', '\\multicolumn{5}{l}{\\textit{Panel B: 15Y 4\\% bond, model minus true value (per 100)}} \\\\']
    for sc in SCEN:
        v = p[p.scenario.eq(sc)].set_index('method').loc[M].price_error_per100.to_numpy()
        body.append(f'{SCEN_LABEL[sc]} & ' + ' & '.join(bold_min(v, 3)) + ' \\\\')
    write_table(out, 'tab_truth', body, 'Recovery of known curves from nine synthetic par quotations',
                'tab:truth', 'lcccc', 'True curve & M1 & M2 & M3 & M4',
                'Each method receives only the nine par yields generated by the true curve. RMSE is taken '
                'over the 60 half-year intervals with equal weight. Bold: smallest absolute value.')


def table_disagreement(full, out):
    r = read(full, '06_pricing/real_pricing_summary.csv').set_index('instrument')
    name = {'zero15': '15Y zero-coupon', 'coupon15_4pct': '15Y, 4\\% coupon', 'coupon15_8pct': '15Y, 8\\% coupon',
            'coupon25_4pct': '25Y, 4\\% coupon'}
    body = [f'{name[i]} & {int(x.common_valid_dates):,} & {fmt(x.mean_model_range_per100, 3)} & '
            f'{fmt(x.P95_model_range_per100, 3)} & {fmt(x.max_model_range_per100, 3)} \\\\'
            for i, x in r.loc[['zero15', 'coupon15_4pct', 'coupon15_8pct', 'coupon25_4pct']].iterrows()]
    write_table(out, 'tab_disagreement', body,
                'Cross-method valuation disagreement for fixed contracts, historical panel',
                'tab:disagreement', 'lrccc', 'Contract & Dates & Mean & P95 & Max.',
                'Daily maximum minus minimum of the four model values, per 100 face value. The 25Y contract '
                'is valued only on dates with a 30Y quotation. These ranges measure disagreement, not error: '
                'no traded price exists for the hypothetical contracts.')


def table_hedge(full, out):
    w = read(full, '08_hedge/fixed_factor_hedge_weights.csv')
    body = []
    for sc in SCEN:
        g = w[w.scenario.eq(sc)].set_index('method')
        v = g.loc[M].true_residual_norm.to_numpy(); u = g.loc['unhedged'].true_residual_norm
        cells = bold_min(v * 1e3, 2)
        body.append(f'{SCEN_LABEL[sc]} & ' + ' & '.join(cells) + f' & {u * 1e3:.2f} & '
                    f'{100 * v.min() / u:.0f}--{100 * v.max() / u:.0f} \\\\')
    cn = w[w.method.isin(M)].condition_number
    write_table(out, 'tab_hedge', body,
                'True residual factor exposure after each model\'s two-factor neutral hedge ($\\times10^{-3}$)',
                'tab:hedge', 'lcccccc', 'True curve & M1 & M2 & M3 & M4 & Unhedged & Residual (\\%)',
                'Euclidean norm of the residual true-factor PV01 vector, per 100 target face value per factor '
                'basis point. The oracle hedge has zero residual by construction. Residual (\\%): range across '
                f'methods relative to the unhedged position. Hedge-matrix condition numbers lie between '
                f'{cn.min():.1f} and {cn.max():.1f}. Bold: smallest residual.')


def table_flat_pnl(full, out):
    p = read(full, '08_hedge/truth_evaluated_PnL.csv')
    g = p[p.scenario.eq('flat') & p.shock.eq('(1,0)bp')].set_index('method')
    order = M + ['oracle', 'unhedged']
    lab = dict(LONG, oracle='Oracle (true sensitivities)', unhedged='Unhedged target')
    body = []
    for k in order:
        x = g.loc[k]
        pred = '--' if pd.isna(x.own_model_predicted_PnL) else f'${x.own_model_predicted_PnL:+.2e}$'.replace('e', '\\times10^{').replace('+0', '').replace('-0', '-')
        if pred != '--':
            pred = pred[:-1] + '}$'
        tv = x.true_PnL_per100_target
        tcell = fmt(tv, 5) if abs(tv) >= 1e-4 else f'${tv:.2e}$'.replace('e-0', '\\times10^{-').replace('$', '', 1)
        if abs(tv) < 1e-4:
            tcell = '$' + tcell[:-1] + '}$'
        body.append(f'{lab[k]} & {pred} & {tcell} \\\\')
    write_table(out, 'tab_flat_pnl', body,
                'Flat true curve: hedged P\\&L after a $+1$ bp move in the 10Y-centred factor',
                'tab:flatpnl', 'lcc', 'Position & Model-predicted P\\&L & True P\\&L',
                'Per 100 target face value. All four methods price the target exactly at inception '
                '(99.550 per 100). Model-predicted P\\&L revalues the frozen portfolio with the curve each '
                'method rebuilds from the shocked quotations; true P\\&L uses the common true curve.')


def table_pv01(full, out):
    b = read(full, '07_risk/bucketed_par_quote_PV01.csv')
    b = b[(b.step_bp == 1) & b.instrument.eq('target15_4pct') & b.date.astype(str).str.startswith('2026-10-08')]
    piv = b.pivot(index='quote_node', columns='method', values='PV01_per100_per1bp')[M]
    t = read(full, '07_risk/parallel_quote_PV01.csv')
    t = t[(t.step_bp == 1) & t.instrument.eq('target15_4pct') & t.date.astype(str).str.startswith('2026-10-08')]
    tot = t.set_index('method').loc[M].parallel_quote_PV01_per100
    body = [f'{T:g}Y & ' + ' & '.join(fmt(1e3 * piv.loc[T, m], 2) for m in M) + ' \\\\' for T in piv.index]
    body += ['\\midrule', 'Parallel & ' + ' & '.join(fmt(1e3 * tot[m], 2) for m in M) + ' \\\\']
    write_table(out, 'tab_pv01', body,
                'Quote-bucket PV01 of the 15Y 4\\% bond on 8 October 2026 ($\\times10^{-3}$ per 100 per bp)',
                'tab:pv01', 'lcccc', 'Quoted maturity & M1 & M2 & M3 & M4',
                'Central differences of $\\pm1$ bp in one observed par quotation, with the curve rebuilt and '
                'the contract held fixed. Parallel: all quotations shifted together.')


def table_hedge_appendix(full, out):
    w = read(full, '08_hedge/fixed_factor_hedge_weights.csv')
    s = read(full, '08_hedge/hedge_scenario_summary.csv')
    st = read(full, 'X4_hedge_steps/residual_norm_by_step.csv')
    body = []
    for k in M + ['oracle', 'unhedged']:
        x = w[w.scenario.eq('flat') & w.method.eq(k)].iloc[0]
        f = s[s.scenario.eq('flat') & s.method.eq(k)].set_index('family')
        lab = dict(LONG, oracle='Oracle', unhedged='Unhedged')[k]
        body.append(f'{lab} & {fmt(x.w10, 3)} & {fmt(x.w20, 3)} & {fmt(f.loc["small", "max_abs_true_PnL"], 4)} & '
                    f'{fmt(f.loc["stress", "max_abs_true_PnL"], 4)} & {fmt(f.loc["basis_stress", "max_abs_true_PnL"], 4)} \\\\')
    write_table(out, 'tab_hedge_stress', body, 'Flat true curve: hedge quantities and maximum absolute true P\\&L',
                'tab:hedgestress', 'lccccc',
                'Position & Short 10Y & Short 20Y & Small shocks & Factor stress & Parallel stress',
                'Per 100 target face value. Small: single-factor moves of $\\pm1$ and $\\pm5$ bp (8 scenarios). '
                'Factor stress: $\\pm10$ and $\\pm25$ bp single-factor moves and four joint $\\pm10$ bp moves '
                '(12 scenarios). Parallel stress: $\\pm25$ bp shift of the whole instantaneous forward curve, '
                f'outside the hedged factor space. Changing the finite-difference step from 0.25 to 5 bp alters '
                f'any residual norm in Table~\\ref{{tab:hedge}} by at most ' + sci(st.max_minus_min.max()) + '.')


def table_forecast(full, out):
    f = read(full, '09_forecast/forecast_summary.csv')
    periods = ['all', '1991-1999', '2000-2009', '2010-2019', '2020-2026']
    body = []
    for pr in periods:
        g = f[f.period.eq(pr)].set_index('method').loc[M]
        body.append(f'{"1991--2026" if pr == "all" else pr.replace("-", "--")} & {int(g.n.iloc[0]):,} & '
                    + ' & '.join(fmt(v, 1) for v in g.MAE_bp) + f' & {fmt(g.baseline_MAE_bp.iloc[0], 1)} & '
                    f'{fmt(g.bias_bp.iloc[0], 1)} \\\\')
    write_table(out, 'tab_forecast', body,
                'One-year forward rates versus later spot rates: MAE (bp)', 'tab:forecast', 'lrcccccc',
                'Period & Pairs & M1 & M2 & M3 & M4 & Persistence & Bias (M1)',
                'Forward over $[t,t+1]$ implied one year earlier versus the spot rate for the same interval '
                'observed at $t$. Persistence uses the earlier spot rate. Overlapping outcomes; no inference is '
                'attempted. Bias: mean of forward minus later spot.')


def table_worked(full, out):
    c = read(full, '07_risk/case_curves.csv')
    c = c[c.case_date.astype(str).str.startswith('2026-10-08') & c.method.eq('par_linear')].set_index('maturity')
    body = []
    for T in (0.5, 1, 1.5, 2, 5, 10, 15, 20, 30):
        x = c.loc[T]
        star = '' if x.is_observed else '$^{*}$'
        body.append(f'{T:g} & {100 * x.par:.3f}{star} & {x.discount:.5f} & {100 * x.spot:.3f} & {100 * x.forward:.3f} \\\\')
    write_table(out, 'tab_worked', body, 'Worked example, 8 October 2026 (M1)', 'tab:worked', 'ccccc',
                'Maturity (years) & Par (\\%) & $D(t)$ & Spot (\\%) & Half-year forward (\\%)',
                '$^{*}$Interpolated, not quoted. Forward: interval $[t-0.5,t]$, semiannual compounding.')


def table_inputs(base, out, data_dir):
    import hashlib
    rows = []
    for name in ('par-yield-curve-rates-1990-2023.csv', 'daily-treasury-rates-2024.csv',
                 'daily-treasury-rates-2025.csv', 'daily-treasury-rates-2026.csv'):
        p = Path(data_dir) / name
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        rows.append(f'\\texttt{{{name.replace("_", "\\_")}}} & {p.stat().st_size:,} & \\texttt{{{h[:16]}\\ldots}} \\\\')
    write_table(out, 'tab_inputs', rows, 'Input files', 'tab:inputs', 'lrl', 'File & Bytes & SHA-256 (first 16 hex digits)',
                'Daily Treasury par yield curve files \\citep{treasurydata}. Full hashes are recorded in the code repository.')


# ---------------------------------------------------------------- figures
def fig_identification(full, out):
    d = read(full, 'X5_null_direction/null_direction_per_date.csv'); d['date'] = pd.to_datetime(d.date)
    w = read(full, 'X5_null_direction/worked_date_curves.csv')
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw={'width_ratios': [1, 2.1]}, layout='constrained')
    sel = w[(w.maturity >= 13) & (w.maturity <= 17)]
    a.plot(sel.maturity, sel.discount_base, color=INK2, lw=1.2, marker='o', ms=3, label='M1 curve')
    a.plot(sel.maturity, sel.discount_perturbed, color='#257de0', lw=1.2, marker='s', ms=3, ls='--',
           label='$\\mathbf{D}+\\varepsilon^{\\max}_{+}\\mathbf{v}$')
    a.set_xlabel('Maturity (years)'); a.set_ylabel('Discount factor')
    a.set_title('(a) Same nine prices, 8 Oct 2026', loc='left')
    a.legend(frameon=False, fontsize=7, loc='upper right'); style(a)
    g = d[d.method.eq('par_linear')].set_index('date').sort_index()
    mo = g[['interval_width_per100', 'all_method_range_per100']].resample('ME').median()
    b.plot(mo.index, mo.interval_width_per100, color='#257de0', lw=1.6, label='Admissible interval along $\\mathbf{v}$ (M1 base)')
    b.plot(mo.index, mo.all_method_range_per100, color='#f47230', lw=1.6, ls='--', label='Range across M1--M4')
    b.axvline(SWITCH, color='#bdbdbd', lw=.8)
    b.text(SWITCH, .02, ' Dec 2021', transform=b.get_xaxis_transform(), fontsize=7, color=INK2)
    b.set_ylim(0, 3.3); b.set_ylabel('15Y 4% bond, per 100')
    b.set_title('(b) Monthly medians of daily values', loc='left')
    b.legend(frameon=False, loc='upper left', fontsize=7.5, ncol=2); style(b)
    fig.savefig(out / 'figures' / 'fig_identification.pdf'); plt.close(fig)


def fig_holdout(full, out):
    s = read(full, 'X1_holdout/holdout_summary.csv')
    mats = sorted(s.withheld_maturity.unique())
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.7), sharey=True, layout='constrained')
    for ax, period, title in zip(axs, ('pre_2021-12-06', 'post_2021-12-06'),
                                 ('(a) Before 6 Dec 2021', '(b) From 6 Dec 2021')):
        g = s[s.period.eq(period)]; x = np.arange(len(mats)); wd = .8 / len(M)
        for j, m in enumerate(M):
            v = g[g.method.eq(m)].set_index('withheld_maturity').reindex(mats).MAE_bp
            ax.bar(x + (j - 1.5) * wd, v, wd * .92, color=COL[m], label=SHORT[m] + ' ' + LONG[m][3:],
                   edgecolor='white', lw=.6)
        ax.set_xticks(x, [f'{T:g}Y' for T in mats]); ax.set_xlabel('Withheld quotation')
        ax.set_title(f'{title} ($n$ = {int(g.n_dates.iloc[0]):,})', loc='left'); style(ax)
    axs[0].set_ylabel('Par-yield MAE (bp)'); axs[0].legend(frameon=False, loc='upper left', fontsize=7.5)
    fig.savefig(out / 'figures' / 'fig_holdout.pdf'); plt.close(fig)


def fig_truth(full, out):
    c = read(full, '05_truth/synthetic_curves.csv')
    fig, axs = plt.subplots(2, 3, figsize=(7.0, 4.3), layout='constrained')
    for ax, sc in zip(axs.flat, SCEN):
        g = c[c.scenario.eq(sc)]
        t = g[g.method.eq(M[0])]
        ax.plot(t.maturity, 100 * t.true_halfyear_forward, color=INK, lw=1.1, ls=(0, (3, 2)), label='True', zorder=5)
        for m in M:
            h = g[g.method.eq(m)]
            ax.plot(h.maturity, 100 * h.estimated_halfyear_forward, color=COL[m], ls=LS[m], lw=1.2, label=SHORT[m])
        ax.set_title(SCEN_LABEL[sc], loc='left'); style(ax)
        if sc == 'flat':
            ax.set_ylim(3.8, 4.3)
        ax.set_xticks([0, 10, 20, 30])
    for ax in axs[1]:
        ax.set_xlabel('Interval end (years)')
    for ax in axs[:, 0]:
        ax.set_ylabel('Half-year forward (%)')
    axs[0, 0].legend(frameon=False, ncol=1, loc='lower right', fontsize=7)
    fig.savefig(out / 'figures' / 'fig_truth.pdf'); plt.close(fig)


def fig_hedge(full, out):
    w = read(full, '08_hedge/fixed_factor_hedge_weights.csv')
    fig, ax = plt.subplots(figsize=(7.0, 2.5), layout='constrained')
    x = np.arange(len(SCEN)); wd = .8 / len(M)
    for j, m in enumerate(M):
        v = [100 * w[(w.scenario == sc) & (w.method == m)].true_residual_norm.iloc[0]
             / w[(w.scenario == sc) & (w.method == 'unhedged')].true_residual_norm.iloc[0] for sc in SCEN]
        ax.bar(x + (j - 1.5) * wd, v, wd * .92, color=COL[m], label=SHORT[m], edgecolor='white', lw=.6)
    ax.set_xticks(x, [SCEN_LABEL[s].replace(' (', '\n(') for s in SCEN])
    ax.set_ylabel('Residual exposure\n(% of unhedged)'); ax.set_ylim(0, 35)
    ax.legend(frameon=False, ncol=4, loc='upper left'); style(ax)
    fig.savefig(out / 'figures' / 'fig_hedge.pdf'); plt.close(fig)


def fig_worked(full, out):
    c = read(full, '07_risk/case_curves.csv')
    c = c[c.case_date.astype(str).str.startswith('2026-10-08')]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.6), layout='constrained')
    for m in M:
        g = c[c.method.eq(m)]
        a.plot(g.maturity, 100 * g.par, color=COL[m], ls=LS[m], lw=1.2, label=SHORT[m])
        b.plot(g.maturity, 100 * g.forward, color=COL[m], ls=LS[m], lw=1.2, label=SHORT[m])
    obs = c[c.method.eq(M[0]) & c.is_observed]
    a.scatter(obs.maturity, 100 * obs.observed_par, s=12, color=INK, zorder=6, label='Quoted')
    a.set_title('(a) Par yields', loc='left'); b.set_title('(b) Half-year forwards', loc='left')
    for ax in (a, b):
        ax.set_xlabel('Maturity / interval end (years)'); ax.set_ylabel('Rate (%)'); style(ax)
    a.legend(frameon=False, fontsize=7, loc='lower right')
    fig.savefig(out / 'figures' / 'fig_worked.pdf'); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--base-run', type=Path, required=True)
    ap.add_argument('--full-run', type=Path, required=True)
    ap.add_argument('--data-dir', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    (a.out / 'figures').mkdir(parents=True, exist_ok=True); (a.out / 'tables').mkdir(parents=True, exist_ok=True)
    table_coverage(a.base_run, a.out); table_inputs(a.base_run, a.out, a.data_dir)
    for f in (table_calibration, table_null, table_holdout, table_truth, table_disagreement, table_hedge,
              table_flat_pnl, table_pv01, table_hedge_appendix, table_forecast, table_worked,
              fig_identification, fig_holdout, fig_truth, fig_hedge, fig_worked):
        f(a.full_run, a.out)
    print('figures:', sorted(p.name for p in (a.out / 'figures').glob('*.pdf')))
    print('tables :', sorted(p.name for p in (a.out / 'tables').glob('*.tex')))


if __name__ == '__main__':
    main()
