# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""The K2 scorer (amendment §4, §5.1; ``gates/stop_rule_K2.json``; independent review of code-pin v2, F4).

Pooled six-fold LORO-dev J_T, compared only on cells that **every** compared model predicts:

* per fold: the scored sites' train-block days where the observation is finite and approved and every compared
  model's prediction is finite (the intersection);
* the 60-day rule after the intersection: a site enters an endpoint only with >= 60 common cells there;
* J_T(m) = mean over ``temp_c_mean`` and ``temp_c_7dadm`` of MSE_m / Var(observation), both over the pooled common
  cells of the six folds (the same cells and the same variance for every model);
* the decision of the stop rule: the selected C1 configuration passes only if its J_T <= that of EVERY comparator (the
  better R-TDc form standing for R-TDc) and of the free head, with no tolerance; else C1 STOPS.
"""

from __future__ import annotations

import numpy as np

ENDPOINTS = (("temp_c_mean", "tw"), ("temp_c_7dadm", "d7"))
MIN_DAYS = 60


def common_masks(obs: dict, preds: dict, min_days: int = MIN_DAYS) -> dict:
    """``obs``: endpoint -> (n, T); ``preds``: model -> {pred key -> (n, T)}. Returns endpoint -> (n, T) bool."""
    out = {}
    for v, key in ENDPOINTS:
        m = np.isfinite(obs[v])
        for p in preds.values():
            m &= np.isfinite(p[key])
        m &= (m.sum(1) >= min_days)[:, None]
        out[v] = m
    return out


def pooled_jt(folds: dict) -> dict:
    """``folds``: fold -> {"obs": endpoint -> (n, T), "preds": model -> {key -> (n, T)}}; every fold must hold the same
    models. Returns {"J_T": model -> pooled J_T, "by_endpoint": ..., "by_fold": fold -> model -> J_T on that fold's
    common cells, "n_cells": endpoint -> pooled cells, "n_sites": endpoint -> sites entering}."""
    models = None
    sq = {}
    obs_all = {v: [] for v, _ in ENDPOINTS}
    by_fold, n_sites = {}, {v: 0 for v, _ in ENDPOINTS}
    for fold, d in folds.items():
        ms = sorted(d["preds"])
        if models is None:
            models = ms
        elif ms != models:
            raise ValueError(f"fold {fold} holds models {ms}, not {models}")
        mask = common_masks(d["obs"], d["preds"])
        by_fold[fold] = {}
        for v, key in ENDPOINTS:
            o = d["obs"][v][mask[v]].astype("float64")
            obs_all[v].append(o)
            n_sites[v] += int(mask[v].any(1).sum())
            for m in models:
                e = (d["preds"][m][key][mask[v]].astype("float64") - o) ** 2
                sq.setdefault((m, v), []).append(e)
        for m in models:
            vals = []
            for v, key in ENDPOINTS:
                o = d["obs"][v][mask[v]].astype("float64")
                if o.size < 2 or np.var(o) == 0:
                    vals = None
                    break
                vals.append(float(np.mean((d["preds"][m][key][mask[v]] - o) ** 2) / np.var(o)))
            by_fold[fold][m] = None if vals is None else float(np.mean(vals))
    jt, by_ep, n_cells = {}, {}, {}
    for v, _ in ENDPOINTS:
        o = np.concatenate(obs_all[v])
        n_cells[v] = int(o.size)
        var = float(np.var(o))
        for m in models:
            by_ep.setdefault(m, {})[v] = float(np.mean(np.concatenate(sq[(m, v)])) / var)
    for m in models:
        jt[m] = float(np.mean([by_ep[m][v] for v, _ in ENDPOINTS]))
    return {"J_T": jt, "by_endpoint": by_ep, "by_fold": by_fold, "n_cells": n_cells, "n_sites": n_sites,
            "models": models}


def decide(jt: dict, c1: str, comparators: list, rtd_forms: list, free_head: str) -> dict:
    """The stop rule's decision. ``rtd_forms``: the R-TDc forms; the better (lower J_T) one stands for R-TDc."""
    better_rtd = min(rtd_forms, key=lambda m: jt[m]) if rtd_forms else None
    against = list(comparators) + ([better_rtd] if better_rtd else []) + [free_head]
    beaten_by = [m for m in against if not (jt[c1] <= jt[m])]
    return {"c1": c1, "J_T_c1": jt[c1], "against": {m: jt[m] for m in against}, "better_rtd_form": better_rtd,
            "beaten_by": beaten_by, "pass": not beaten_by, "outcome": "PASS" if not beaten_by else "STOP"}
