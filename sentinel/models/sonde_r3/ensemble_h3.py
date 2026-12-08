# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""E2-H and its matched control E2-H-B (`docs/preregistration/sonde_round3_amendment.md` §8).

**Weights.**
- Non-negative CRPS-optimal weights summing to 1, one set per variable × lead block: {6, 12} h and {24, 48, 72} h.
- Fitted on out-of-fold predictions and **cross-fitted**: for each fold, the weights are fitted on the rows of the
  other two folds and applied to that fold's rows. So no row is combined with weights that saw it.
- E2-H-B applies the identical rule and variant to the baseline-only members.

**Variants.** The freeze record fixes one.
- `"vincent"`: the weighted average of the members' 19 quantiles. It stays monotone.
- `"pool"`: the linear pool. Each member's CDF is the piecewise-linear interpolation of its 19 (quantile, level)
  points, with 0 below its 0.05-quantile and 1 above its 0.95-quantile. The pooled CDF is inverted at the 19 levels.

**Optimiser.** Deterministic:
- an exhaustive simplex grid (step 0.05 for ≤ 3 members, 0.1 for 4–5);
- then a bounded SLSQP refinement from the best grid point, kept only if it lowers the objective.

**Objective:** the mean CRPS of the combined forecast, with CRPS = 2 × the mean pinball loss over the 19 levels. This
is the scorer's quantile CRPS before the plausible clip and the back-transform. The weights are fitted in model space.
"""

from __future__ import annotations

import itertools

import numpy as np

LEVELS = np.round(np.arange(1, 20) * 0.05, 2)
LEAD_BLOCKS = ((6, 12), (24, 48, 72))
VARIANTS = ("vincent", "pool")


def crps_rows(q: np.ndarray, y: np.ndarray) -> np.ndarray:
    """(n, 19), (n,) → (n,) quantile CRPS = 2 × mean pinball loss."""
    d = y[:, None] - q
    return 2.0 * np.mean(np.maximum(LEVELS * d, (LEVELS - 1.0) * d), axis=1)


def combine(qs: np.ndarray, w: np.ndarray, variant: str) -> np.ndarray:
    """(M, n, 19) member quantiles and weights (M,) → (n, 19) combined quantiles."""
    w = np.asarray(w, float)
    if variant == "vincent":
        return np.tensordot(w, qs, axes=1)
    if variant != "pool":
        raise ValueError(variant)
    M, n, _ = qs.shape
    lo, hi = qs.min(axis=(0, 2)), qs.max(axis=(0, 2))
    grid = lo[:, None] + (hi - lo)[:, None] * np.linspace(0, 1, 401)[None, :]      # (n, 401)
    F = np.zeros_like(grid)
    for m in range(M):
        if w[m] == 0:
            continue
        for i in range(n):
            F[i] += w[m] * np.interp(grid[i], qs[m, i], LEVELS, left=0.0, right=1.0)
    out = np.empty((n, LEVELS.size))
    for i in range(n):
        Fi = np.maximum.accumulate(F[i])
        out[i] = np.interp(LEVELS, Fi + np.arange(Fi.size) * 1e-12, grid[i])
    return out


def _simplex(M: int, step: float):
    k = int(round(1 / step))
    for c in itertools.product(range(k + 1), repeat=M - 1):
        if sum(c) <= k:
            yield np.array(list(c) + [k - sum(c)], float) / k


def fit_weights(qs: np.ndarray, y: np.ndarray, variant: str) -> tuple[np.ndarray, float]:
    """Weights (M,) minimising the mean combined CRPS over rows with finite y and finite member quantiles."""
    ok = np.isfinite(y) & np.isfinite(qs).all(axis=(0, 2))
    qs, y = qs[:, ok], y[ok]
    M = qs.shape[0]
    if M == 1:
        return np.ones(1), float(crps_rows(qs[0], y).mean())

    def obj(w):
        return float(crps_rows(combine(qs, w, variant), y).mean())

    best_w, best = None, np.inf
    for w in _simplex(M, 0.05 if M <= 3 else 0.1):
        v = obj(w)
        if v < best - 1e-12:
            best_w, best = w, v
    if variant == "vincent":
        from scipy.optimize import minimize
        r = minimize(obj, best_w, method="SLSQP", bounds=[(0, 1)] * M,
                     constraints=({"type": "eq", "fun": lambda w: w.sum() - 1.0},), options={"maxiter": 200})
        if r.success and np.all(r.x >= -1e-9) and obj(np.clip(r.x, 0, None) / np.clip(r.x, 0, None).sum()) < best:
            best_w = np.clip(r.x, 0, None) / np.clip(r.x, 0, None).sum()
            best = obj(best_w)
    return best_w, best


def cross_fit(qs: np.ndarray, y: np.ndarray, fold: np.ndarray, leads, variant: str) -> tuple[np.ndarray, dict]:
    """Cross-fitted combination for one variable.

    qs (M, n, L, 19): member quantiles on common rows; y (n, L); fold (n,) in {1, 2, 3}; leads: the L lead hours.
    Returns (n, L, 19) combined quantiles (NaN where a member is missing) and {(held fold, block): weights}."""
    leads = list(leads)
    out = np.full(qs.shape[1:], np.nan)
    weights = {}
    for f in np.unique(fold):
        tr, te = fold != f, fold == f
        for block in LEAD_BLOCKS:
            li = [leads.index(h) for h in block if h in leads]
            if not li:
                continue
            qtr = np.concatenate([qs[:, tr, j] for j in li], axis=1)
            ytr = np.concatenate([y[tr, j] for j in li])
            w, _ = fit_weights(qtr, ytr, variant)
            weights[(int(f), block)] = w.tolist()
            for j in li:
                q = qs[:, te, j]
                ok = np.isfinite(q).all(axis=(0, 2))
                res = np.full((te.sum(), LEVELS.size), np.nan)
                if ok.any():
                    res[ok] = combine(q[:, ok], w, variant)
                out[te, j] = res
    return out, weights
