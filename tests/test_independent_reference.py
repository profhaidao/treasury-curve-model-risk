"""An independent, minimal re-implementation of M1-M3 reproduces the reference results."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[1]
NODES = np.array([.5, 1, 2, 3, 5, 7, 10, 20, 30.])
G = np.arange(1, 61) * .5
TRUTH = {
    'flat': lambda t: .04 * t,
    'upward': lambda t: .02 * t + .0006 * t ** 2,
    'step10': lambda t: .025 * np.minimum(t, 10) + .055 * np.maximum(t - 10, 0),
    'step15': lambda t: .025 * np.minimum(t, 15) + .055 * np.maximum(t - 15, 0),
    'inverted': lambda t: .015 * t + .14 * (1 - np.exp(-t / 4)),
    'hump': lambda t: .02 * t + 1 - (1 + t / 5) * np.exp(-t / 5),
}


def boot(c):
    D = np.zeros(len(c)); s = 0.
    for n in range(len(c)):
        D[n] = (1 - c[n] / 2 * s) / (1 + c[n] / 2); s += D[n]
    return D


def m3(y):
    D = np.zeros(60); D[0] = 1 / (1 + y[0] / 2); a = .5
    for b, c in zip(NODES[1:], y[1:]):
        ia = int(round(2 * a)) - 1; idx = np.arange(ia + 1, int(round(2 * b)))
        Da, prev = D[ia], D[:ia + 1].sum()
        f = lambda q: c / 2 * (prev + (Da * np.exp(-q * (G[idx] - a))).sum()) + Da * np.exp(-q * (b - a)) - 1
        q = brentq(f, -1, 1, xtol=1e-15); D[idx] = Da * np.exp(-q * (G[idx] - a)); a = b
    return D


def fwd(D):
    return 2 * (np.r_[1., D[:-1]] / D - 1)


def test_synthetic_recovery_matches_reference():
    ref = pd.read_csv(ROOT / 'reference_results' / '05_truth' / 'synthetic_metrics.csv', encoding='utf-8-sig')
    for name, integral in TRUTH.items():
        Dt = np.exp(-integral(G)); par = 2 * (1 - Dt) / np.cumsum(Dt)
        y = par[(2 * NODES - 1).astype(int)]
        mine = {'par_linear': boot(np.interp(G, NODES, y)),
                'par_pchip': boot(PchipInterpolator(NODES, y)(G)),
                'log_discount_linear': m3(y)}
        for m, D in mine.items():
            rmse = np.sqrt(np.mean((fwd(D) - fwd(Dt)) ** 2)) / 1e-4
            r = ref[(ref.scenario == name) & (ref.method == m)].forward_RMSE_bp.iloc[0]
            assert abs(rmse - r) < 1e-6, (name, m, rmse, r)
