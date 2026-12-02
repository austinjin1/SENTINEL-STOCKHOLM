# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""SENTINEL-Orbit scoring (orbit_protocol.md §5, §7): bio-optical metrics with lake-cluster bootstrap CIs,
paired MdSA differences, interval coverage, within-lake skill, bloom-class detection."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ...eval import metrics as M
from ...eval.bootstrap import _group_index

N_BOOT = 2000
BLOOM_THRESHOLDS = (10.0, 50.0)   # µg/L chl-a (WHO 2003 recreational guidance)


def mdsa_log10(err_log10: np.ndarray) -> float:
    """MdSA from log10 errors: 100*(exp(median|ln Q|)-1). Raises on non-finite errors (pre-training review C2:
    a silent NaN once disabled a comparator's model selection) — callers mask rows explicitly."""
    e = np.abs(np.asarray(err_log10, float)) * np.log(10)
    if not np.all(np.isfinite(e)):
        raise ValueError(f"mdsa_log10: {int((~np.isfinite(e)).sum())} non-finite errors; mask rows first")
    return float(100.0 * (np.exp(np.median(e)) - 1.0)) if e.size else np.nan


def point_metrics(y_log: np.ndarray, p_log: np.ndarray) -> dict:
    y, p = 10 ** y_log, 10 ** p_log
    return {"mdsa": M.mdsa(y, p), "sspb": M.sspb(y, p), "slope": M.log_slope(y, p), "rmsle": M.log_rmse(y, p),
            "log_mae": M.log_mae(y, p), "log_r2": M.log_r2(y, p), "n": int(len(y))}


def _boot_indices(groups, n_boot, seed):
    idx_groups = _group_index(groups, len(groups))
    rs = np.random.default_rng(seed)
    for _ in range(n_boot):
        pick = rs.integers(0, len(idx_groups), len(idx_groups))
        yield np.concatenate([idx_groups[g] for g in pick])


def cluster_ci(stat, arrays, groups, n_boot=N_BOOT, seed=0, alpha=0.05):
    vals = np.array([stat(*(a[ix] for a in arrays)) for ix in _boot_indices(groups, n_boot, seed)])
    ok = vals[np.isfinite(vals)]
    return (float(np.quantile(ok, alpha / 2)), float(np.quantile(ok, 1 - alpha / 2))) if ok.size else (np.nan, np.nan)


MIN_COMMON_ROWS = 20
"""Safety floor on the rows a paired comparison or a scored model may be computed from.

It is not a statistical threshold — the deciding rules stay R-18's >= 30 role blocks and MDE80 <= 15 — it is the
smallest set this project ever reports (``claims.descriptive`` already refuses a stratum below 20 rows). Its
purpose is that a comparison can never be computed from an empty or near-empty set by accident."""


def paired_mdsa(y_log, pa_log, pb_log, groups, n_boot=N_BOOT, seed=0, min_n=MIN_COMMON_ROWS):
    """MdSA(a) - MdSA(b) on identical rows; negative = a better. Cluster bootstrap CI + p (two-sided).

    Refuses an empty or below-floor set instead of returning a number. On an empty set the old code returned
    ``p_value = 0.0`` with ``diff = NaN`` — the strongest possible claim of significance manufactured from no rows,
    on the one-shot test scorer (lead ruling, 2026-11-13). :func:`cluster_ci` eleven lines above already guarded
    the same case; this is that guard, for this function."""
    y, pa, pb = (np.asarray(v, float) for v in (y_log, pa_log, pb_log))
    groups = np.asarray(groups)
    ok = np.isfinite(y) & np.isfinite(pa) & np.isfinite(pb)
    n = int(ok.sum())
    if n < max(1, int(min_n)):
        raise ValueError(f"paired_mdsa: {n} usable rows of {len(y)} (floor {min_n}); refusing to score an empty or "
                         "below-floor set. A p-value computed from no rows is not a p-value.")
    y, pa, pb, groups = y[ok], pa[ok], pb[ok], groups[ok]
    ea, eb = pa - y, pb - y
    point = mdsa_log10(ea) - mdsa_log10(eb)
    d = np.array([mdsa_log10(ea[ix]) - mdsa_log10(eb[ix]) for ix in _boot_indices(groups, n_boot, seed)])
    lo, hi = np.quantile(d, [0.025, 0.975])
    p = min(1.0, 2 * min(np.mean(d <= 0), np.mean(d >= 0)))
    return {"diff": float(point), "ci_low": float(lo), "ci_high": float(hi), "p_value": float(p),
            "n_clusters": int(len(np.unique(groups))), "n": n, "n_input": int(len(ok)),
            "n_dropped_nonfinite": int(len(ok) - n)}


class ScoreFloorError(ValueError):
    """The common rows are empty or below the floor. A caller that scores many strata catches this and records a
    declared skip for that stratum (R-08) instead of letting one thin stratum end an irreversible look."""


def _no_metrics(n: int = 0) -> dict:
    return {"mdsa": np.nan, "sspb": np.nan, "slope": np.nan, "rmsle": np.nan, "log_mae": np.nan, "log_r2": np.nan,
            "n": int(n)}


def score_models(y_log: np.ndarray, preds: dict[str, np.ndarray], groups: np.ndarray, *, compare=None,
                 min_common=None, n_boot=N_BOOT, seed=0) -> pd.DataFrame:
    """Per-model metrics on the common finite rows, MdSA CI by cluster bootstrap.

    ``compare``: the models whose finiteness defines the common rows — by default every model, as before. **A
    descriptive column must never remove a row from a claim comparison** (lead ruling, 2026-11-13): a caller that
    scores claim models beside descriptive ones passes the claim models here, and a caller that wants no
    cross-model intersection at all passes ``()``. Each model is then scored on the common rows it can predict, so
    one all-NaN descriptive column no longer empties the comparison for every other model.

    The row loss is reported honestly: ``n_dropped_nonfinite`` counts **every** labelled row the model did not
    score, from its own missing values *and* from the intersection, with ``n_dropped_own`` and
    ``n_dropped_by_other_models`` separating the two. As written before, that field read 0 exactly when the
    intersection had removed everything, which is when a reader most needs it.

    An empty common set is refused, and so is one below ``min_common`` (default :data:`MIN_COMMON_ROWS` when
    ``compare`` or ``min_common`` is given)."""
    y_log, groups = np.asarray(y_log, float), np.asarray(groups)
    ok_y = np.isfinite(y_log)
    names = list(preds)
    cmp_names = names if compare is None else list(compare)
    unknown = [c for c in cmp_names if c not in preds]
    if unknown:
        raise KeyError(f"score_models: compare names {unknown} are not among the models {names}")
    common = ok_y.copy()
    for c in cmp_names:
        common &= np.isfinite(np.asarray(preds[c], float))
    n_common = int(common.sum())
    floor = int(MIN_COMMON_ROWS if min_common is None else min_common)
    # the floor guards a comparison across models; "compare=()" asks for no intersection at all (a descriptive
    # table, each model on its own rows), where the caller's own minimum applies and only an empty set is refused
    floored = min_common is not None or (compare is not None and len(cmp_names) > 0)
    if n_common == 0 or (floored and n_common < floor):
        raise ScoreFloorError(f"score_models: {n_common} common rows of {int(ok_y.sum())} labelled "
                              f"(intersection over {cmp_names or 'the label only'}, floor "
                              f"{floor if floored else 1}); refusing to score an empty or below-floor set.")
    rows = []
    for name, p in preds.items():
        p = np.asarray(p, float)
        use = common & np.isfinite(p)
        n_use = int(use.sum())
        y, q, g = y_log[use], p[use], groups[use]
        own = int((ok_y & ~np.isfinite(p)).sum())
        # R-07: a model with fewer rows of its own than the floor is reported as counts, not as a metric with a
        # confidence interval. One finite row gave an MdSA and a CI of its own single value.
        scorable = n_use >= int(MIN_COMMON_ROWS if min_common is None else min_common)
        r = {"model": name, **(point_metrics(y, q) if scorable else {**_no_metrics(), "n": n_use}),
             "n_clusters": int(len(np.unique(g))) if n_use else 0, "n_common": n_common,
             "n_dropped_nonfinite": int(int(ok_y.sum()) - n_use), "n_dropped_own": own,
             "n_dropped_by_other_models": int(int(ok_y.sum()) - n_use - own),
             "below_floor": not scorable, "n_scorable": n_use}
        if scorable:
            r["mdsa_ci_low"], r["mdsa_ci_high"] = cluster_ci(lambda a, b: mdsa_log10(b - a), (y, q), g, n_boot, seed)
        else:
            r["mdsa_ci_low"] = r["mdsa_ci_high"] = np.nan
        rows.append(r)
    return pd.DataFrame(rows), common


def interval_coverage_mixture(y_log, q_lo, q_hi) -> float:
    ok = np.isfinite(y_log) & np.isfinite(q_lo) & np.isfinite(q_hi)
    return float(np.mean((y_log[ok] >= q_lo[ok]) & (y_log[ok] <= q_hi[ok]))) if ok.any() else np.nan


def within_lake_spearman(y_log, p_log, lakes, min_rows: int = 8) -> dict:
    df = pd.DataFrame({"y": y_log, "p": p_log, "g": lakes}).dropna()
    cnt = df.g.value_counts()
    df = df[df.g.isin(cnt[cnt >= min_rows].index)]
    if df.empty:
        return {"rho": np.nan, "n": 0, "n_lakes": 0}
    df["ya"] = df.y - df.groupby("g").y.transform("mean")
    df["pa"] = df.p - df.groupby("g").p.transform("mean")
    return {"rho": M.spearman(df.ya.to_numpy(), df.pa.to_numpy()), "n": int(len(df)), "n_lakes": int(df.g.nunique())}


def bloom_scores(y_chla: np.ndarray, prob: np.ndarray, thr: float, fpr: float = 0.10, frozen_cut=None) -> dict:
    ok = np.isfinite(y_chla) & np.isfinite(prob)
    yb = (y_chla[ok] >= thr).astype(int)
    s = prob[ok]
    out = {"threshold_ugL": thr, "n": int(ok.sum()), "prevalence": float(yb.mean()) if ok.any() else np.nan}
    if yb.min() == yb.max():
        return out
    out["auroc"] = M.auroc(yb, s)
    out["auprc"] = M.auprc(yb, s)
    cut = frozen_cut if frozen_cut is not None else float(np.quantile(s[yb == 0], 1 - fpr))
    out["cut"] = cut
    out["recall_at_fpr"] = float(np.mean(s[yb == 1] > cut))
    out["fpr_realised"] = float(np.mean(s[yb == 0] > cut))
    return out
