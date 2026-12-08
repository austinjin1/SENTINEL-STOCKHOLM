# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""DG-A, the NEON-only development gate of R3-A (round-3 amendment §3.4; round-3 deviations 03 and 04).

**One unit = (outer held-out domain g, draw d), on `lodo`.**
1. **Reduced vocabulary.** A random 30 % of the ≤ 4-mismatch clusters (draw seed d) is removed from the
   **training** samples only: every token whose 150-bp window falls in a removed cluster is dropped. The held-out
   domain keeps all of its windows, so those windows are OOV there. With ``draw=None`` nothing is removed (DG-A
   (b)).
2. **Nested targets** (deviations 03 §2). The residual's training targets are the anchor's out-of-fold residuals from
   a domain-grouped 5-fold cross-fit inside the outer training rows, on the reduced vocabulary, with the anchor's
   recipe and XGB at seed 0. **The held-out domain never enters any inner fit.**
3. **Outer anchor.** The anchor's recipe on all outer training rows: ``ridge_v4clr`` + ``xgb_v4clr`` at seeds 0–2.
   Seed s of R3-A is paired with XGB seed s.
4. **R3-A.** For each seed s:
   - s is selected by ``residual.select_s``;
   - g_θ is fitted with VD;
   - the prediction is anchor_s(g) + s · r(g).
5. **V4-XGB-nn**, in part (a) only. The outer ``xgb_v4clr`` of seed s, applied to g after each OOV 230-bp window is
   reassigned to its nearest reduced-vocabulary window (``nn_tables.reassign_tokens``). Part (b) builds no
   reassigned design (R3-A review F1).

**Feature caches (R3-A review F1).**
- The NEON featurisers cache on ``id(object)`` and a length: ``baselines._V4_CACHE`` and ``_SE_CACHE``,
  ``features._GC_CACHE``, ``niche._UT_CACHE``, and ``v4mr._RC_CACHE``, ``_X_CACHE``, ``_STACK_CACHE`` and
  ``_MO_CACHE``.
- ``v4_tokens`` replaces its one entry when the design changes, which frees the old V4 table. A new table of the
  same length can then take its address, and ``_all_genus_counts`` returns the freed table's counts. ``red`` and
  ``nn_design`` have the same token count, so alternating them triggers this.
- Every fit and prediction here goes through :func:`use_design`. It clears all of those caches when the design
  object changes, or when ``_V4_CACHE`` holds an entry that is not the current design's. It also holds a strong
  reference to the current design, so the design's tables cannot be freed while it is in use.
- The NEON modules are not edited.

Every fit goes through ``fit_fn``, which defaults to ``prefit.fit_state``; the tests pass spies. The statistics of
deviations 03 §3 are :func:`gate_a` and :func:`gate_b`. Their aggregation steps, :func:`aggregate_a` and
:func:`aggregate_b`, are separate, so the fixtures can pin them (R3-A review F5).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

RATE = 0.30
DRAWS = (0, 1, 2)
SEEDS = (0, 1, 2)
INNER_K = 5
ANCHOR = ("ridge_v4clr", "xgb_v4clr")
GATE_A = 0.02
GATE_B = -0.01

_CURRENT: dict = {}


def clear_feature_caches() -> None:
    from sentinel.models.microbe import baselines as B
    from sentinel.models.microbe import features as F
    from sentinel.models.microbe import niche as NI
    from sentinel.models.microbe import v4mr as VM

    for c in (B._V4_CACHE, B._SE_CACHE, F._GC_CACHE, NI._UT_CACHE, VM._RC_CACHE, VM._X_CACHE, VM._STACK_CACHE,
              VM._MO_CACHE):
        c.clear()


def use_design(design):
    """Clear the id-keyed NEON feature caches when the design object changes (or when the V4 cache holds another
    design's table), and keep a strong reference to the current design."""
    from sentinel.models.microbe import baselines as B

    key = (id(design.tokens), len(design.tokens))
    if _CURRENT.get("design") is not design or any(k != key for k in B._V4_CACHE):
        clear_feature_caches()
        _CURRENT["design"] = design
    return design


def lodo_domains(split_file=None) -> list:
    """The 19 development domains of the stamped LODO scheme (``docs/preregistration/microbe_split.json``). Same
    rule as ``prefit_look.domains``; R3-A does not import the NEON look module, so the two pins stay apart."""
    import json
    from pathlib import Path

    from sentinel.core import paths

    f = Path(split_file) if split_file else paths.REPO_ROOT / "docs" / "preregistration" / "microbe_split.json"
    return sorted(s["name"].split("=", 1)[1] for s in json.loads(f.read_text())["schemes"]["lodo"])


def ids_order_hash(ids) -> str:
    """sha256 of the ids joined by "|" in their order: what ``prefit.fit_state`` records as ``train_ids_sha256``."""
    import hashlib

    return hashlib.sha256("|".join(map(str, ids)).encode()).hexdigest()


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
    return fit_fn(name, use_design(design), ids, targets=targets, seed=seed, n_jobs=n_jobs)


def anchor_fit(design, train_ids, targets, seeds, *, fit_fn=None, n_jobs: int = 4) -> dict:
    from sentinel.models.microbe import prefit as PF

    fit_fn = fit_fn or PF.fit_state
    return {"ridge": _fit(fit_fn, ANCHOR[0], design, train_ids, targets, 0, n_jobs),
            "xgb": {s: _fit(fit_fn, ANCHOR[1], design, train_ids, targets, s, n_jobs) for s in seeds}}


def predict(st, design, ids) -> pd.DataFrame:
    from sentinel.models.microbe import prefit as PF

    return PF.predict_state(st, use_design(design), ids)


def anchor_predict(fit: dict, design, ids, seed: int) -> pd.DataFrame:
    return (predict(fit["ridge"], design, ids) + predict(fit["xgb"][seed], design, ids)) / 2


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


def prepare_unit(design, g: str, draw, *, tokens150, seq_cluster: pd.Series, cluster_of: dict, phi_of: dict, targets,
                 train_ids, test_ids, outer_anchor: dict | None = None, fit_fn=None, n_jobs: int = 4,
                 oof: pd.DataFrame | None = None, inner_sets: list | None = None) -> dict:
    """The expensive, seed-independent half of a unit: the reduced design, the nested targets, the outer anchor, the
    bags and (part a) the reassigned design. The driver saves it, so a stopped unit resumes per seed (F2)."""
    from sentinel.models.microbe_r3 import nn_tables as NN
    from sentinel.models.microbe_r3 import residual as RS

    S = design.samples
    if draw is None:
        red, rem = design, np.zeros(0, np.int64)
    else:
        rem = removed_clusters(list(cluster_of.values()), draw)
        red = reduce_training(design, train_ids, seq_cluster, rem)
    if oof is None:                                        # a resumed unit passes its saved nested targets (F2)
        oof, sets = inner_oof(red, train_ids, targets, fit_fn=fit_fn, n_jobs=n_jobs)
    else:
        sets = inner_sets or []
    y = S.loc[np.asarray(train_ids), list(targets)].astype(float)
    resid = y - oof[list(targets)]
    outer = outer_anchor or anchor_fit(red, train_ids, targets, SEEDS, fit_fn=fit_fn, n_jobs=n_jobs)
    t150 = tokens150[tokens150["sample_id"].isin(set(map(str, np.concatenate([train_ids, test_ids]))))]
    if draw is not None:                                   # the training samples' bags lose the removed clusters too
        rmset = set(rem.tolist())
        tr_mask = t150["sample_id"].isin(set(map(str, train_ids))).to_numpy()
        cl = t150["w150"].map(cluster_of).to_numpy()
        t150 = t150.loc[~(tr_mask & np.array([c in rmset for c in cl], bool))]
    bags = RS.make_bags(t150, np.concatenate([train_ids, test_ids]), phi_of, dict(cluster_of))
    nn_design, nn_rep = (None, None) if draw is None else NN.reassign_tokens(red, train_ids, test_ids)
    return {"red": red, "oof": oof, "resid": resid, "y": y, "outer": outer, "bags": bags, "nn_design": nn_design,
            "nn": nn_rep, "inner_sets": sets, "removed": int(len(rem)), "removed_clusters": rem}


def run_seed(prep: dict, S: pd.DataFrame, train_ids, test_ids, targets, s: int, *, device: str = "cpu") -> dict:
    """One seed of a prepared unit: s selection, g_θ, R3-A, the paired anchor and (part a) V4-XGB-nn."""
    from sentinel.models.microbe_r3 import residual as RS

    t = list(targets)
    a_test = anchor_predict(prep["outer"], prep["red"], test_ids, s)[t]
    sel = RS.select_s(prep["bags"], S, train_ids, prep["resid"], prep["oof"][t], prep["y"], seed=s, vd=True,
                      device=device)
    f = RS.fit_g(prep["bags"], S, train_ids, prep["resid"], seed=s, vd=True, device=device)
    r = RS.residual(f, prep["bags"], test_ids)
    out = {"anchor": a_test, "r3a": a_test + sel["s"] * r[t], "s": sel["s"], "criterion": sel["criterion"]}
    if prep["nn_design"] is not None:
        out["xgb_nn"] = predict(prep["outer"]["xgb"][s], prep["nn_design"], test_ids)[t]
    return out


def run_unit(design, g: str, draw, *, keep: dict | None = None, device: str = "cpu", **kw) -> dict:
    """Prepare a unit and run its three seeds in one call (tests; the driver saves between the two)."""
    prep = prepare_unit(design, g, draw, **kw)
    S = design.samples
    out = {"r3a": {}, "xgb_nn": {}, "anchor": {}, "s": {}, "criterion": {}, "inner_sets": prep["inner_sets"],
           "removed": prep["removed"], "nn": prep["nn"]}
    for s in SEEDS:
        o = run_seed(prep, S, kw["train_ids"], kw["test_ids"], kw["targets"], s, device=device)
        for k in ("r3a", "anchor", "s", "criterion"):
            out[k][s] = o[k]
        if "xgb_nn" in o:
            out["xgb_nn"][s] = o["xgb_nn"]
    if keep is not None:
        keep.update(prep)
    return out


# ------------------------------------------------------------------------------------------------ gate statistics
def _pooled(fn, y: pd.DataFrame, p: pd.DataFrame, targets) -> dict:
    """{target: pooled metric} over a fixed target set (F13: both arms use the same targets)."""
    out = {}
    for t in targets:
        a, b = y[t].to_numpy(float), p[t].reindex(y.index).to_numpy(float)
        ok = np.isfinite(a) & np.isfinite(b)
        out[t] = float(fn(a[ok], b[ok])) if ok.sum() >= 3 else float("nan")
    return out


def _spearman(a, b):
    from scipy.stats import spearmanr

    return spearmanr(a, b).correlation


def _r2(a, b):
    ss = np.sum((a - a.mean()) ** 2)
    return 1 - np.sum((a - b) ** 2) / ss if ss > 0 else np.nan


def _mean_over_targets(vals: dict, label: str) -> float:
    v = np.array(list(vals.values()), float)
    if not np.isfinite(v).all():
        raise ValueError(f"{label}: a target has no finite pooled value {vals}; the target set is fixed (F13)")
    return float(v.mean())


def aggregate_a(pairs: dict) -> dict:
    """Gate (a): the mean over the 9 (draw, seed) pairs of [R3-A minus V4-XGB-nn]; pass at ≥ 0.02."""
    keys = sorted(pairs)
    if keys != sorted(f"d{d}s{s}" for d in DRAWS for s in SEEDS):
        raise ValueError(f"gate (a) needs exactly the 9 (draw, seed) pairs, got {keys}")
    diff = float(np.mean([pairs[k]["r3a"] - pairs[k]["xgb_nn"] for k in keys]))
    return {"mean_diff": diff, "pass": bool(diff >= GATE_A)}


def aggregate_b(per_seed: dict) -> dict:
    """Gate (b): the mean over seeds of [R² of anchor + residual minus the anchor's]; pass at ≥ −0.01."""
    keys = sorted(per_seed)
    if keys != sorted(f"s{s}" for s in SEEDS):
        raise ValueError(f"gate (b) needs exactly the seeds {SEEDS}, got {keys}")
    diff = float(np.mean([per_seed[k]["r3a"] - per_seed[k]["anchor"] for k in keys]))
    return {"mean_diff": diff, "pass": bool(diff >= GATE_B)}


def gate_a(y: pd.DataFrame, units: dict, targets) -> dict:
    """``units`` = {(g, d): unit output}. Pooled Spearman over all held-out rows of a draw (not per domain), mean over
    the fixed 8 targets, then :func:`aggregate_a`. Also reported, with no effect on the gate (F8): the anchor-only
    Spearman per pair, R3-A minus the anchor, and the share of units whose s is 0."""
    pairs = {}
    for d in DRAWS:
        for s in SEEDS:
            arms = {k: pd.concat([u[k][s] for (g, dd), u in units.items() if dd == d]) for k in ("r3a", "xgb_nn", "anchor")}
            vals = {k: _mean_over_targets(_pooled(_spearman, y.loc[v.index], v, targets), f"d{d}s{s}:{k}")
                    for k, v in arms.items()}
            pairs[f"d{d}s{s}"] = {"r3a": vals["r3a"], "xgb_nn": vals["xgb_nn"], "anchor_only": vals["anchor"],
                                  "r3a_minus_anchor": vals["r3a"] - vals["anchor"]}
    s_zero = [u["s"][s] == 0.0 for u in units.values() for s in SEEDS]
    return {"pairs": pairs, **aggregate_a(pairs), "share_units_s0": float(np.mean(s_zero)) if s_zero else None}


def gate_b(y: pd.DataFrame, units: dict, targets) -> dict:
    """``units`` = {(g, None): unit output}. Pooled R² over the 19 held-out domains, mean over the fixed targets, then
    :func:`aggregate_b`."""
    per = {}
    for s in SEEDS:
        r3 = pd.concat([u["r3a"][s] for u in units.values()])
        an = pd.concat([u["anchor"][s] for u in units.values()])
        per[f"s{s}"] = {"r3a": _mean_over_targets(_pooled(_r2, y.loc[r3.index], r3, targets), f"s{s}:r3a"),
                        "anchor": _mean_over_targets(_pooled(_r2, y.loc[an.index], an, targets), f"s{s}:anchor")}
    return {"seeds": per, **aggregate_b(per)}
