# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Convex (simplex-constrained) least-squares stacking weights from sufficient statistics (round-4 X-STACK)."""

from __future__ import annotations

import numpy as np


def convex_weights(G: np.ndarray, b: np.ndarray, n: int) -> np.ndarray:
    """argmin over the simplex of (1/n)·||Xw − y||², given G = X'X and b = X'y over n cells.

    Solved exactly by NNLS on the Cholesky factor with a heavily weighted sum-to-one row, then renormalised; the
    statistics are scaled by 1/n so the problem is well conditioned."""
    from scipy.optimize import nnls

    G = np.asarray(G, "float64") / n
    b = np.asarray(b, "float64") / n
    k = len(b)
    L = np.linalg.cholesky(G + 1e-12 * np.trace(G) / k * np.eye(k))
    A = L.T
    t = np.linalg.solve(L, b)
    big = 1e4 * np.sqrt(np.trace(G) / k)
    A2 = np.vstack([A, big * np.ones((1, k))])
    t2 = np.r_[t, big]
    w, _ = nnls(A2, t2, maxiter=1000)
    if w.sum() <= 0:
        raise ValueError("degenerate stack")
    return w / w.sum()
