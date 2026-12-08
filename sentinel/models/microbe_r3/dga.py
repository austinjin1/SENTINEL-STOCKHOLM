# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""DG-A, the NEON-only development gate of R3-A (round-3 amendment §3.4; round-3 deviations 03).

**One unit = (outer held-out domain g, draw d), on `lodo`.**
1. **Reduced vocabulary.** A random 30 % of the ≤ 4-mismatch clusters (draw seed d) is removed from the **training**
   samples only: every token whose 150-bp window falls in a removed cluster is dropped. The held-out domain keeps
   all of its windows, so those windows are OOV there. With ``draw=None`` nothing is removed (DG-A (b)).
2. **Nested targets** (deviations 03 §2). The residual's training targets are the anchor's out-of-fold residuals from
   a domain-grouped 5-fold cross-fit inside the outer training rows, on the reduced vocabulary. The inner fits use
   the anchor's recipe with XGB at seed 0. **The held-out domain never enters any inner fit.**
3. **Outer anchor.** The anchor's recipe on all outer training rows: ``ridge_v4clr`` + ``xgb_v4clr`` at seeds 0–2.
   Seed s of R3-A is paired with XGB seed s.
4. **R3-A.** For each seed s:
   - s is selected by ``residual.select_s``;
   - g_θ is fitted with VD;
   - the prediction is anchor_s(g) + s · r(g).
5. **V4-XGB-nn.** The outer ``xgb_v4clr`` of seed s, applied to g after each OOV 230-bp window is reassigned to its
   nearest reduced-vocabulary window (``nn_tables.reassign``).

Every fit goes through ``fit_fn``. It defaults to ``prefit.fit_state``; the tests pass a spy that records the training
rows. The statistics of deviations 03 §3 are computed by :func:`gate_a` and :func:`gate_b`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

RATE = 0.30
DRAWS = (0, 1, 2)
SEEDS = (0, 1, 2)
INNER_K = 5
ANCHOR = ("ridge_v4clr", "xgb_v4clr")


def removed_clusters(cluster_ids, draw: int) -> np.ndarray:
    u = np.unique(np.asarray(cluster_ids))
    n = int(round(RATE * len(u)))
    return np.sort(np.random.default_rng(draw).choice(u, n, replace=False))


def reduce_training(design, train_ids, seq_cluster: pd.Series, removed) -> object:
    """A design copy whose training samples lose every token in a removed cluster (seq_id → cluster id)."""
    from sentinel.models.microbe.design import Design

    tok = design.tokens
    rm = set(np.asarray(removed).tolist())
    in_train = tok["sample_id"].isin(set(map(str, train_ids))).to_numpy()
    cl = tok["seq_id"].map(seq_cluster).to_numpy()
    drop = in_train & np.array([c in rm for c in cl], bool)
    return Design(design.samples, tok.loc[~drop].reset_index(drop=True), design.sequences, design.holdout_rule,
                  design.includes_holdout)


def _fit(fit_fn, name, design, ids, targets, seed, n_jobs):
    return fit_fn(name, design, ids, targets=targets, seed=seed, n_jobs=n_jobs)


def anchor_fit(design, train_ids, targets, seeds, *, fit_fn=None, n_jobs: int = 4) -> dict:
    from sentinel.models.microbe import prefit as PF

    fit_fn = fit_fn or PF.fit_state
    return {"ridge": _fit(fit_fn, ANCHOR[0], design, train_ids, targets, 0, n_jobs),
            "xgb": {s: _fit(fit_fn, ANCHOR[1], design, train_ids, targets, s, n_jobs) for s in seeds}}


def anchor_predict(fit: dict, design, ids, seed: int) -> pd.DataFrame:
    from sentinel.models.microbe import prefit as PF

    return (PF.predict_state(fit["ridge"], design, ids) + PF.predict_state(fit["xgb"][seed], design, ids)) / 2


def inner_oof(design, train_ids, targets, *, fit_fn=None, n_jobs: int = 4) -> tuple[pd.DataFrame, list]:
    """The anchor's out-of-fold predictions on ``train_ids`` from a 5-fold cross-fit grouped by domain (XGB seed 0).
    Returns (predictions, the training-id sets of the inner fits)."""
    from sklearn.model_selection import GroupKFold

    train_ids = np.asarray(train_ids)
    dom = design.samples.loc[train_ids, "domain_id"].astype(str).to_numpy()
    k = min(INNER_K, len(np.unique(dom)))
    parts, sets = [], []
    for tr, va in GroupKFold(n_splits=k).split(train_ids, groups=dom):
        f = anchor_fit(design, train_ids[tr], targets, (0,), fit_fn=fit_fn, n_jobs=n_jobs)
        parts.append(anchor_predict(f, design, train_ids[va], 0))
        sets.append(train_ids[tr])
    return pd.concat(parts).reindex(pd.Index(train_ids, name="sample_id")), sets


def run_unit(design, g: str, draw, *, tokens150, seq_cluster: pd.Series, cluster_of: dict, phi_of: dict,
             targets, train_ids, test_ids, outer_anchor: dict | None = None, fit_fn=None, n_jobs: int = 4,
             device: str = "cpu") -> dict:
    """One DG-A unit. Returns {"r3a": {s: frame}, "xgb_nn": {s: frame}, "anchor": {s: frame}, "s": {s: value},
    "inner_sets": [...], "removed": n}. ``outer_anchor`` (DG-A (b)) passes pinned outer anchor states instead of
    refitting them."""
    from sentinel.models.microbe_r3 import nn_tables as NN
    from sentinel.models.microbe_r3 import residual as RS

    S = design.samples
    if draw is None:
        red, n_removed = design, 0
    else:
        rem = removed_clusters(list(cluster_of.values()), draw)
        red, n_removed = reduce_training(design, train_ids, seq_cluster, rem), len(rem)
    oof, sets = inner_oof(red, train_ids, targets, fit_fn=fit_fn, n_jobs=n_jobs)
    y = S.loc[np.asarray(train_ids), list(targets)].astype(float)
    resid = y - oof[list(targets)]
    outer = outer_anchor or anchor_fit(red, train_ids, targets, SEEDS, fit_fn=fit_fn, n_jobs=n_jobs)
    t150 = tokens150[tokens150["sample_id"].isin(set(map(str, np.concatenate([train_ids, test_ids]))))]
    if draw is not None:                                   # the training samples' bags lose the removed clusters too
        rmset = set(removed_clusters(list(cluster_of.values()), draw).tolist())
        tr_mask = t150["sample_id"].isin(set(map(str, train_ids))).to_numpy()
        cl = t150["w150"].map(cluster_of).to_numpy()
        t150 = t150.loc[~(tr_mask & np.array([c in rmset for c in cl], bool))]
    bags = RS.make_bags(t150, np.concatenate([train_ids, test_ids]), phi_of, dict(cluster_of))
    yy = S.loc[np.asarray(train_ids), list(targets)].astype(float)
    # V4-XGB-nn: each test token whose 230-bp window is OOV takes a training sequence of its nearest training window
    nn_design, nn_rep = NN.reassign_tokens(red, train_ids, test_ids)
    from sentinel.models.microbe import prefit as PF

    out = {"r3a": {}, "xgb_nn": {}, "anchor": {}, "s": {}, "criterion": {}, "inner_sets": sets, "removed": n_removed,
           "nn": nn_rep}
    for s in SEEDS:
        a_test = anchor_predict(outer, red, test_ids, s)
        sel = RS.select_s(bags, S, train_ids, resid, oof[list(targets)], yy, seed=s, vd=True, device=device)
        f = RS.fit_g(bags, S, train_ids, resid, seed=s, vd=True, device=device)
        r = RS.residual(f, bags, test_ids)
        out["anchor"][s] = a_test[list(targets)]
        out["r3a"][s] = a_test[list(targets)] + sel["s"] * r[list(targets)]
        out["xgb_nn"][s] = PF.predict_state(outer["xgb"][s], nn_design, test_ids)[list(targets)]
        out["s"][s], out["criterion"][s] = sel["s"], sel["criterion"]
    return out


def _pooled(fn, y: pd.DataFrame, p: pd.DataFrame) -> float:
    vals = []
    for t in y.columns:
        a, b = y[t].to_numpy(float), p[t].reindex(y.index).to_numpy(float)
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.sum() >= 3:
            vals.append(fn(a[ok], b[ok]))
    return float(np.nanmean(vals)) if vals else float("nan")


def _spearman(a, b):
    from scipy.stats import spearmanr

    return spearmanr(a, b).correlation


def _r2(a, b):
    ss = np.sum((a - a.mean()) ** 2)
    return 1 - np.sum((a - b) ** 2) / ss if ss > 0 else np.nan


def gate_a(y: pd.DataFrame, units: dict) -> dict:
    """``units`` = {(g, d): unit output}. Mean over the 9 (draw, seed) pairs of [mean pooled Spearman of R3-A minus
    that of V4-XGB-nn]; pass at ≥ 0.02 (deviations 03 §3)."""
    pairs = {}
    for d in DRAWS:
        for s in SEEDS:
            r3 = pd.concat([u["r3a"][s] for (g, dd), u in units.items() if dd == d])
            nn = pd.concat([u["xgb_nn"][s] for (g, dd), u in units.items() if dd == d])
            pairs[f"d{d}s{s}"] = {"r3a": _pooled(_spearman, y.loc[r3.index], r3),
                                  "xgb_nn": _pooled(_spearman, y.loc[nn.index], nn)}
    diff = float(np.mean([v["r3a"] - v["xgb_nn"] for v in pairs.values()]))
    return {"pairs": pairs, "mean_diff": diff, "pass": bool(diff >= 0.02)}


def gate_b(y: pd.DataFrame, units: dict) -> dict:
    """``units`` = {(g, None): unit output}. Mean over seeds of [mean pooled R² of anchor + residual minus the
    anchor's]; pass at ≥ −0.01."""
    per = {}
    for s in SEEDS:
        r3 = pd.concat([u["r3a"][s] for u in units.values()])
        an = pd.concat([u["anchor"][s] for u in units.values()])
        per[f"s{s}"] = {"r3a": _pooled(_r2, y.loc[r3.index], r3), "anchor": _pooled(_r2, y.loc[an.index], an)}
    diff = float(np.mean([v["r3a"] - v["anchor"] for v in per.values()]))
    return {"seeds": per, "mean_diff": diff, "pass": bool(diff >= -0.01)}
