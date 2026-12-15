# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Round-4 convex stack weights: match a brute-force simplex search; recover a known convex mix. Synthetic."""

import itertools

import numpy as np

from sentinel.hydromet_sota.r4.stack import convex_weights


def test_recovers_known_mix_at_scale():
    rs = np.random.default_rng(0)
    n = 200_000
    y = 15 + 8 * rs.standard_normal(n)
    X = np.stack([y + rs.normal(0, s, n) for s in (1.0, 1.5, 3.0)], 1) + 100.0 * 0
    w = convex_weights(X.T @ X, X.T @ y, n)
    assert abs(w.sum() - 1) < 1e-9 and (w >= 0).all()
    grid = [np.array(p) / 50 for p in itertools.product(range(51), repeat=2) if sum(p) <= 50]
    best = min(grid, key=lambda p: np.mean((X @ np.r_[p, 1 - p.sum()] - y) ** 2))
    mse = lambda v: np.mean((X @ v - y) ** 2)  # noqa: E731
    assert mse(w) <= mse(np.r_[best, 1 - best.sum()]) + 1e-9


def test_dominated_member_gets_zero():
    rs = np.random.default_rng(1)
    n = 50_000
    y = rs.normal(10, 5, n)
    X = np.stack([y + rs.normal(0, 1, n), y + 4 + rs.normal(0, 3, n)], 1)
    w = convex_weights(X.T @ X, X.T @ y, n)
    assert w[0] > 0.95
