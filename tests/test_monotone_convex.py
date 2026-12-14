"""Properties of the Hagan-West monotone convex interpolant (M4)."""
import numpy as np
from scipy.integrate import quad

GRID = np.arange(1, 61) * .5
NODES = np.array([.5, 1, 2, 3, 5, 7, 10, 20, 30.])


def _random_pairs(n=20000, seed=0):
    rng = np.random.default_rng(seed)
    g0, g1 = rng.normal(size=n), rng.normal(size=n)
    g1[:50] = -g0[:50] / 2          # sector boundaries
    g1[50:100] = -2 * g0[50:100]
    return g0, g1


def test_integral_vanishes_over_interval(mc):
    g0, g1 = _random_pairs()
    assert np.abs(mc.g_integral(1., g0, g1)).max() < 1e-14


def test_closed_form_matches_quadrature(mc):
    g0, g1 = _random_pairs(400, seed=1)
    worst = 0.
    for a, b in zip(g0, g1):
        kinks = [v for v in (b / (a + b), (b + 2 * a) / (b - a), 3 * b / (b - a)) if 0 < v < 1]
        for x in (.05, .3, .7, 1.):
            q, _ = quad(lambda s: float(mc.g_value(s, np.array([a]), np.array([b]))[0]), 0, x,
                        points=[k for k in kinks if k < x] or None, limit=200)
            worst = max(worst, abs(q - mc.g_integral(x, np.array([a]), np.array([b]))[0]))
    assert worst < 1e-12


def test_endpoint_values_and_node_continuity(mc):
    g0, g1 = _random_pairs()
    nd = slice(100, None)
    assert np.abs(mc.g_value(0., g0[nd], g1[nd]) - g0[nd]).max() < 1e-12
    assert np.abs(mc.g_value(1., g0[nd], g1[nd]) - g1[nd]).max() < 1e-12
    rng = np.random.default_rng(2)
    fd = np.abs(rng.normal(.04, .01, size=(5, 9)))
    f = mc.node_forwards(fd, np.diff(np.r_[0, NODES]))
    left = fd[:, :-1] + mc.g_value(1., f[:, :-2] - fd[:, :-1], f[:, 1:-1] - fd[:, :-1])
    right = fd[:, 1:] + mc.g_value(0., f[:, 1:-1] - fd[:, 1:], f[:, 2:] - fd[:, 1:])
    assert np.abs(left - right).max() < 1e-14


def test_flat_curves_recovered(mc):
    for r in (.04, 0., -.01):
        c = np.full((1, 9), 2 * (np.exp(r / 2) - 1))
        D, fd, ok, err = mc.calibrate(NODES, c, GRID, np.full((1, 9), r))
        assert ok[0] and err[0] < 1e-13
        assert np.abs(D[0] - np.exp(-r * GRID)).max() < 1e-14


def test_historical_calibration_reprices_every_quote(px, panel):
    b = px.fit_batch(panel, 'monotone_convex')
    assert b.ok.all()
    y = panel.reindex(columns=NODES).to_numpy(float)
    s = np.cumsum(np.nan_to_num(b.discount), axis=1)
    idx = (2 * NODES - 1).astype(int)
    err = 100 * (y / 2 * s[:, idx] + b.discount[:, idx]) - 100
    assert np.nanmax(np.abs(np.where(np.isfinite(y), err, 0))) < 1e-8
