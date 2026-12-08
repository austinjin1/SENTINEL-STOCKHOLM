# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""LORO-dev folds and the J_T development metric of M6 round 3 (amendment §4; ``round3_config.json`` ``loro_dev``).

One definition for every arm (A4 parity: identical fold and early-stopping groups):

* fold k fits on pool locations outside region k (sonde, lever and grab rows) minus the early-stopping groups;
* early stopping uses 15 % of the fold's training basin groups (seed 0; never region k); the sonde sites of those
  groups steer the epoch or the boosting rounds and are never scored;
* the scored rows are the FINAL train-role sonde sites inside region k, over the train block.
"""

from __future__ import annotations

import numpy as np

ES_FRAC = 0.15
ES_SEED = 0
MIN_DAYS = 60


def fold_sets(pool, fold: str, es_frac: float = ES_FRAC, seed: int = ES_SEED):
    """(fit_idx, es_idx, scored_idx) as pool indices."""
    train = np.flatnonzero(pool.region != fold)
    groups = np.array(sorted({str(g) for g in pool.basin_group[train]}))
    n_es = max(1, int(round(es_frac * len(groups))))
    es_groups = set(np.random.default_rng(seed).permutation(groups)[:n_es])
    in_es = np.array([str(pool.basin_group[i]) in es_groups for i in train])
    es_idx = train[in_es & (pool.kind[train] == "final_sonde")]
    fit_idx = train[~in_es]
    scored = np.flatnonzero((pool.region == fold) & (pool.kind == "final_sonde"))
    return fit_idx, es_idx, scored


def j_t(pred: dict, pool, idx, min_days: int = MIN_DAYS) -> float | None:
    """Mean over temp_c_mean and temp_c_7dadm of MSE / Var(observation) over the cells with an observation and a
    prediction; a site enters an endpoint with >= ``min_days`` such cells. ``pred`` keys: ``tw`` and ``d7``."""
    vals = []
    for v, key in (("temp_c_mean", "tw"), ("temp_c_7dadm", "d7")):
        y = pool.y[v][idx]
        p = pred[key]
        ok = np.isfinite(y) & np.isfinite(p)
        ok &= (ok.sum(1) >= min_days)[:, None]
        if not ok.any():
            return None
        e, o = (p - y)[ok], y[ok]
        vals.append(float(np.mean(e ** 2) / np.var(o)))
    return float(np.mean(vals))
