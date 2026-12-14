# -*- coding: utf-8 -*-
"""M4: monotone convex interpolation (Hagan & West 2006, Applied Mathematical Finance 13(2)),
jointly calibrated to par-bond quotations on the half-year grid.

Curve object: discrete forwards f^d_k = average instantaneous continuous forward on
(tau_{k-1}, tau_k], with tau_0 = 0 and tau_k the observed maturities.
Instantaneous forward on interval k:  f(tau) = f^d_k + g_k(x),  x = (tau - tau_{k-1}) / h_k,
where g_k is the Hagan-West piecewise-quadratic function of g0 = f_{k-1} - f^d_k and
g1 = f_k - f^d_k (node forwards f_k from the weighted-average rule). Its integral over
[0, 1] is zero, so each interval reproduces its discrete forward exactly.

Because node forwards use neighbouring intervals, the interpolant is not local and a
sequential bootstrap is not possible: all f^d on a date are solved jointly by Newton's
method (finite-difference Jacobian, vectorised over dates), starting from the M3 solution.

Positivity: the Hagan-West collar f_k in [0, 2 min(f^d_k, f^d_{k+1})] is applied when the
adjacent discrete forwards are non-negative (positivity=True, default). With negative
discrete forwards no collar is applied.
"""
from __future__ import annotations

import numpy as np

NEWTON_TOL = 1e-13      # par-bond price residual per 1 face (1e-11 per 100)
NEWTON_MAXIT = 60
FD_STEP = 1e-7


def node_forwards(fd, h, positivity=True):
    """fd: (n, K) discrete forwards; h: (K,) interval lengths -> (n, K+1) node forwards."""
    n, K = fd.shape
    f = np.empty((n, K + 1))
    if K == 1:
        f[:, 0] = f[:, 1] = fd[:, 0]
        return f
    wl = h[:-1] / (h[:-1] + h[1:])             # weight on the right-hand interval
    f[:, 1:K] = wl * fd[:, 1:] + (1 - wl) * fd[:, :-1]
    f[:, 0] = fd[:, 0] - .5 * (f[:, 1] - fd[:, 0])
    f[:, K] = fd[:, K - 1] - .5 * (f[:, K - 1] - fd[:, K - 1])
    if positivity:
        # collar, applied only where the relevant discrete forwards are non-negative
        lo0, hi0 = 0., 2 * fd[:, 0]
        ok = fd[:, 0] >= 0
        f[:, 0] = np.where(ok, np.clip(f[:, 0], lo0, np.maximum(hi0, 0)), f[:, 0])
        m = np.minimum(fd[:, :-1], fd[:, 1:])
        ok = m >= 0
        f[:, 1:K] = np.where(ok, np.clip(f[:, 1:K], 0, 2 * np.maximum(m, 0)), f[:, 1:K])
        ok = fd[:, K - 1] >= 0
        f[:, K] = np.where(ok, np.clip(f[:, K], 0, np.maximum(2 * fd[:, K - 1], 0)), f[:, K])
    return f


def _sectors(g0, g1):
    zero = (g0 == 0) & (g1 == 0)
    s1 = ((g0 < 0) & (g1 >= -g0 / 2) & (g1 <= -2 * g0)) | ((g0 > 0) & (g1 <= -g0 / 2) & (g1 >= -2 * g0))
    s2 = (((g0 < 0) & (g1 > -2 * g0)) | ((g0 > 0) & (g1 < -2 * g0))) & ~s1
    s3 = (((g0 > 0) & (g1 < 0) & (g1 > -g0 / 2)) | ((g0 < 0) & (g1 > 0) & (g1 < -g0 / 2))) & ~s1 & ~s2
    s4 = ~(zero | s1 | s2 | s3)
    return zero, s1, s2, s3, s4


def _safe(a):
    return np.where(np.abs(a) > 1e-300, a, 1e-300)


def g_value(x, g0, g1):
    """Instantaneous-forward deviation g(x) (for diagnostics and figures)."""
    with np.errstate(all="ignore"):
        return _g_value(x, g0, g1)


def _g_value(x, g0, g1):
    zero, s1, s2, s3, s4 = _sectors(g0, g1)
    out = np.zeros(np.broadcast(x, g0).shape)
    v1 = g0 * (1 - 4 * x + 3 * x ** 2) + g1 * (-2 * x + 3 * x ** 2)
    e2 = (g1 + 2 * g0) / _safe(g1 - g0)
    v2 = np.where(x <= e2, g0, g0 + (g1 - g0) * ((x - e2) / _safe(1 - e2)) ** 2)
    e3 = 3 * g1 / _safe(g1 - g0)
    v3 = np.where(x < e3, g1 + (g0 - g1) * ((e3 - x) / _safe(e3)) ** 2, g1)
    e4 = g1 / _safe(g1 + g0); A = -g0 * g1 / _safe(g0 + g1)
    v4 = np.where(x <= e4, A + (g0 - A) * ((e4 - x) / _safe(e4)) ** 2,
                  A + (g1 - A) * ((x - e4) / _safe(1 - e4)) ** 2)
    return np.select([s1, s2, s3, s4], [v1, v2, v3, v4], 0.) + 0 * out


def g_integral(x, g0, g1):
    """G(x) = integral_0^x g(s) ds, closed form for each Hagan-West sector; G(1) = 0."""
    with np.errstate(all="ignore"):
        return _g_integral(x, g0, g1)


def _g_integral(x, g0, g1):
    zero, s1, s2, s3, s4 = _sectors(g0, g1)
    G1 = g0 * (x - 2 * x ** 2 + x ** 3) + g1 * (-x ** 2 + x ** 3)
    e2 = (g1 + 2 * g0) / _safe(g1 - g0)
    G2 = g0 * x + np.where(x > e2, (g1 - g0) * (x - e2) ** 3 / (3 * _safe(1 - e2) ** 2), 0.)
    e3 = 3 * g1 / _safe(g1 - g0)
    G3 = g1 * x + (g0 - g1) * np.where(x < e3, (e3 ** 3 - (e3 - x) ** 3) / (3 * _safe(e3) ** 2), e3 / 3)
    e4 = g1 / _safe(g1 + g0); A = -g0 * g1 / _safe(g0 + g1)
    left = (e4 ** 3 - (np.maximum(e4 - x, 0)) ** 3) / (3 * _safe(e4) ** 2)
    right = np.where(x > e4, (x - e4) ** 3 / (3 * _safe(1 - e4) ** 2), 0.)
    G4 = A * x + (g0 - A) * np.where(x <= e4, left, e4 / 3) + (g1 - A) * right
    return np.select([s1, s2, s3, s4], [G1, G2, G3, G4], 0.)


def discount_on_grid(fd, tau, grid, positivity=True):
    """fd: (n, K); tau: (K+1,) with tau[0] = 0; grid: half-year points up to tau[-1]."""
    h = np.diff(tau)
    f = node_forwards(fd, h, positivity)
    logD_node = np.concatenate([np.zeros((fd.shape[0], 1)), -np.cumsum(fd * h, axis=1)], axis=1)
    logD = np.empty((fd.shape[0], len(grid)))
    k = np.searchsorted(tau, grid, side='left') - 1     # interval index with tau[k] < t <= tau[k+1]
    for j, (t, kk) in enumerate(zip(grid, k)):
        x = (t - tau[kk]) / h[kk]
        g0 = f[:, kk] - fd[:, kk]; g1 = f[:, kk + 1] - fd[:, kk]
        logD[:, j] = logD_node[:, kk] - h[kk] * (fd[:, kk] * x + g_integral(x, g0, g1))
    return np.exp(logD)


def calibrate(x, coupons, grid_all, fd0, positivity=True):
    """Solve f^d so that every observed par bond prices at par.
    x: observed maturities (K,); coupons: (n, K) decimals; fd0: (n, K) initial guess.
    Returns discount (n, len(grid)), fd, converged mask, max residual per date."""
    tau = np.r_[0., x]
    grid = grid_all[grid_all <= x[-1] + 1e-12]
    idx = (np.round(2 * x).astype(int) - 1)
    n, K = coupons.shape

    def resid(fd):
        D = discount_on_grid(fd, tau, grid, positivity)
        S = np.cumsum(D, axis=1)
        return coupons / 2 * S[:, idx] + D[:, idx] - 1, D

    fd = fd0.copy()
    active = np.isfinite(fd).all(axis=1) & np.isfinite(coupons).all(axis=1)
    fd[~active] = 0.
    r, D = resid(fd)
    for _ in range(NEWTON_MAXIT):
        err = np.abs(r).max(axis=1)
        todo = active & (err > NEWTON_TOL)
        if not todo.any():
            break
        J = np.empty((n, K, K))
        for k in range(K):
            e = np.zeros(K); e[k] = FD_STEP
            rp, _ = resid(fd + e)
            J[:, :, k] = (rp - r) / FD_STEP
        step = np.zeros_like(fd)
        sub = np.flatnonzero(todo)
        try:
            step[sub] = np.linalg.solve(J[sub], -r[sub][..., None])[..., 0]
        except np.linalg.LinAlgError:
            step[sub] = np.linalg.lstsq(J[sub[0]], -r[sub[0]], rcond=None)[0]
        # damped update: halve until the residual norm does not increase
        lam = np.ones(n)
        for _ in range(20):
            trial = fd + lam[:, None] * step
            rt, Dt = resid(trial)
            worse = todo & (np.abs(rt).max(axis=1) > err)
            if not worse.any():
                break
            lam[worse] *= .5
        fd = np.where(todo[:, None], trial, fd)
        r, D = resid(fd)
    err = np.abs(r).max(axis=1)
    ok = active & (err <= NEWTON_TOL * 1e3) & np.isfinite(D).all(axis=1) & (D > 0).all(axis=1)
    return D, fd, ok, err
