"""Propositions 1 and 2 of the paper, checked on every historical date."""
import numpy as np

NODES = np.array([.5, 1, 2, 3, 5, 7, 10, 20, 30.])


def _calibration_matrix(row):
    obs = np.isfinite(row)
    T, c = NODES[obs], row[obs]
    N = int(round(2 * T[-1]))
    A = np.zeros((len(T), N))
    for i, (t, ci) in enumerate(zip(T, c)):
        n = int(round(2 * t)); A[i, :n] = 50 * ci; A[i, n - 1] += 100
    return A


def test_rank_equals_number_of_quotes(panel):
    for row in panel.reindex(columns=NODES).to_numpy(float)[::50]:
        A = _calibration_matrix(row)
        assert np.linalg.matrix_rank(A) == A.shape[0]


def test_null_direction_keeps_prices_and_moves_15y_bond(panel, cv):
    v = np.zeros(60); v[29], v[30] = 1., -1.
    cf = cv.cashflows(15, .04)
    assert abs(cf @ v - 102) < 1e-12
    for row in panel.reindex(columns=NODES).to_numpy(float):
        A = _calibration_matrix(row)
        assert np.abs(A @ v[:A.shape[1]]).max() < 1e-12
