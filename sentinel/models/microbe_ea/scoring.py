# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Scoring of the England transfer look ``M3E/test`` (M3E protocol §4; deviations 02 §0 and §4.4; round-3 amendment
§4; route file §2; lead rulings ``microbe_round3_lead_rulings.md`` M1–M2).

**Per determinand (head):**
- Spearman ρ between the prediction and the label (rank skill; invariant to the level shift from the matrix and the
  3-month aggregation), with its letter-group cluster CI (B = 2,000).
- For each comparator: the paired Δρ = ρ(candidate) − ρ(comparator). The cluster bootstrap over the anonymised
  letter groups (B = 2,000; ``sentinel.eval.bootstrap.paired_bootstrap``, two-sided p) carries the inference. A row
  bootstrap is reported beside it and supports no claim (B10 extended to H3).
- Secondary, reported beside every pooled figure (campaign rule of 2026-11-14): pooled R² and group-centred R².

**The added family** (8 heads, :func:`score_heads`). A claim for a confirmatory head needs all of:
- Δρ > 0 against **every** comparator;
- the group-cluster CI excluding 0 after Holm over the confirmatory heads, per comparator (intersection–union);
- in **each** pair (candidate seed s, comparator seed s′), Δρ > 0 with its cluster CI excluding 0 after Holm over
  the confirmatory heads, per (comparator, s, s′). This is ruling B4 and the route file's "in each seed, after
  Holm". A point-estimate ordering is not enough (England review E1). A deterministic model has one seed, so the B4
  clause for a deterministic candidate follows from the pairing.

A descriptive head is scored and reported, never claimed. The candidate of a head is its family's frozen model (M\\*
or M\\*_GEO), so ``candidate`` may be one name or {head: name}.

**The registered TON analysis** (M3E §4, :func:`score_registered`). Holm runs across (SENTINEL model × comparator).
- "Transfers to England biofilms better than <comparator>" needs Holm rejection, Δρ > 0 and the cluster CI excluding
  0 for that pair.
- The first-in-class label (route file §2) needs that against every comparator, with ruling B4.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

N_BOOT = 2000


def spearman(y, p) -> float:
    from scipy.stats import spearmanr

    y, p = np.asarray(y, float), np.asarray(p, float)
    ok = np.isfinite(y) & np.isfinite(p)
    if ok.sum() < 3 or np.ptp(y[ok]) == 0 or np.ptp(p[ok]) == 0:
        return float("nan")
    return float(spearmanr(y[ok], p[ok]).correlation)


def r2(y, p) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    ok = np.isfinite(y) & np.isfinite(p)
    if ok.sum() < 3:
        return float("nan")
    ss = float(np.sum((y[ok] - y[ok].mean()) ** 2))
    return float(1 - np.sum((y[ok] - p[ok]) ** 2) / ss) if ss > 0 else float("nan")


def group_centred_r2(y, p, groups) -> float:
    y, p = pd.Series(np.asarray(y, float)), pd.Series(np.asarray(p, float))
    g = pd.Series(np.asarray(groups))
    ok = y.notna() & p.notna()
    y, p, g = y[ok], p[ok], g[ok]
    return r2(y - y.groupby(g).transform("mean"), p - p.groupby(g).transform("mean"))


def rho_ci(y, p, groups, *, n_boot: int = N_BOOT, seed: int = 0) -> dict:
    """ρ with its letter-group cluster percentile CI, over the rows where both are finite."""
    from sentinel.eval.bootstrap import bootstrap_ci

    y, p = np.asarray(y, float), np.asarray(p, float)
    ok = np.isfinite(y) & np.isfinite(p)
    if ok.sum() < 3:
        return {"point": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n": int(ok.sum())}
    out = bootstrap_ci(spearman, y[ok], p[ok], groups=np.asarray(groups)[ok], n_boot=n_boot, seed=seed)
    out["n"] = int(ok.sum())
    return out


def delta_rho(y, p_cand, p_ref, groups, *, n_boot: int = N_BOOT, seed: int = 0) -> dict:
    """Paired Δρ over the rows where all three are finite; ``groups=None`` gives the row bootstrap."""
    from sentinel.eval.bootstrap import paired_bootstrap

    y, a, b = (np.asarray(v, float) for v in (y, p_cand, p_ref))
    ok = np.isfinite(y) & np.isfinite(a) & np.isfinite(b)
    g = None if groups is None else np.asarray(groups)[ok]
    out = paired_bootstrap(spearman, y[ok], a[ok], b[ok], groups=g, n_boot=n_boot, seed=seed)
    out["n"] = int(ok.sum())
    return out


def seed_pairs(y, groups, cand_seeds: dict, ref_seeds: dict, *, n_boot: int = N_BOOT) -> dict:
    """{"s|s2": cluster Δρ test of candidate seed s against comparator seed s2} (England review E1)."""
    return {f"{s}|{s2}": delta_rho(y, pc, pr, groups, n_boot=n_boot) for s, pc in cand_seeds.items()
            for s2, pr in ref_seeds.items()}


def holm_seed_pairs(records: dict, family: list) -> None:
    """Holm over ``family`` keys per (comparator, seed pair); sets ``seeds_ok`` on every record.

    ``records`` = {key: {ref: Δρ record with "seed_pairs"}}. A record passes when every seed pair rejects with
    Δρ > 0 and ci_low > 0."""
    refs = sorted({r for v in records.values() for r in v})
    for ref in refs:
        pairs = sorted({pk for k in family if ref in records.get(k, {}) for pk in records[k][ref]["seed_pairs"]})
        rej = {pk: holm({k: records[k][ref]["seed_pairs"][pk]["p_value"] for k in family
                         if ref in records.get(k, {}) and pk in records[k][ref]["seed_pairs"]}) for pk in pairs}
        for k, v in records.items():
            if ref not in v:
                continue
            sp = v[ref]["seed_pairs"]
            for pk, d in sp.items():
                d["holm_reject"] = bool(rej.get(pk, {}).get(k, False))
            v[ref]["seeds_ok"] = bool(sp) and all(d["holm_reject"] and d["diff"] > 0 and d["ci_low"] > 0
                                                  for d in sp.values())


def seeds_all_above(y, cand_seeds: dict, ref_seeds: dict) -> bool:
    """Ruling B4: every seed of the candidate above every seed of the comparator (point ρ). A deterministic model
    has a single entry."""
    rc = [spearman(y, p) for p in cand_seeds.values()]
    rr = [spearman(y, p) for p in ref_seeds.values()]
    if not rc or not rr or not np.all(np.isfinite(rc)) or not np.all(np.isfinite(rr)):
        return False
    return min(rc) > max(rr)


def holm(pvals: dict, alpha: float = 0.05) -> dict:
    """Holm step-down over {name: p}; returns {name: rejected}. NaN p-values are never rejected."""
    items = sorted(((k, v) for k, v in pvals.items() if np.isfinite(v)), key=lambda kv: kv[1])
    m, out, stop = len(items), {k: False for k in pvals}, False
    for i, (k, v) in enumerate(items):
        if stop or v > alpha / (m - i):
            stop = True
            continue
        out[k] = True
    return out


def _col(frame: pd.DataFrame, head: str, idx) -> np.ndarray:
    return frame[head].reindex(idx).to_numpy(float)


def _versus(y, g, pc, cand_seeds, ref, pr, ref_seeds, n_boot) -> dict:
    d = delta_rho(y, pc, pr, g, n_boot=n_boot)
    row = delta_rho(y, pc, pr, None, n_boot=n_boot)
    d["row_bootstrap"] = {k: row[k] for k in ("diff", "ci_low", "ci_high", "p_value")}
    d["seed_pairs"] = seed_pairs(y, g, cand_seeds, ref_seeds, n_boot=n_boot)
    d["seeds_ok"] = False                          # set by holm_seed_pairs over the family
    return d


def describe(y, groups, p, *, n_boot: int = N_BOOT) -> dict:
    """ρ with its cluster CI, pooled R², group-centred R² and n, for one model and head."""
    c = rho_ci(y, p, groups, n_boot=n_boot)
    return {"rho": c["point"], "ci_low": c["ci_low"], "ci_high": c["ci_high"], "n": c["n"], "r2": r2(y, p),
            "r2_group_centred": group_centred_r2(y, p, groups)}


def score_heads(labels: pd.DataFrame, groups: pd.Series, candidate, pred: dict, seeds: dict, comparators: dict,
                confirmatory: list, *, n_boot: int = N_BOOT) -> dict:
    """Scores one family. Inputs:
    - ``labels``: label columns per head, indexed by sample id;
    - ``groups``: the letter group of each sample id;
    - ``candidate``: the candidate's name, or {head: name};
    - ``pred``: {model: frame of seed-mean predictions per head};
    - ``seeds``: {model: {seed: frame}};
    - ``comparators``: {head: [model, …]};
    - ``confirmatory``: the heads that can carry a claim.

    Returns {head: record}. Holm runs over the confirmatory heads, per comparator."""
    cand_of = candidate if isinstance(candidate, dict) else {h: candidate for h in comparators}
    res = {}
    for head, comps in comparators.items():
        c = cand_of[head]
        idx = pred[c].index
        y = labels[head].reindex(idx).to_numpy(float)
        g = groups.reindex(idx).to_numpy()
        pc = _col(pred[c], head, idx)
        rec = {"head": head, "candidate": c, "confirmatory": head in confirmatory, **describe(y, g, pc, n_boot=n_boot),
               "vs": {}}
        cs = {s: _col(f, head, idx) for s, f in seeds[c].items()}
        for ref in comps:
            rs = {s: _col(f, head, idx) for s, f in seeds[ref].items()}
            rec["vs"][ref] = _versus(y, g, pc, cs, ref, _col(pred[ref], head, idx), rs, n_boot)
        res[head] = rec
    holm_seed_pairs({h: res[h]["vs"] for h in res}, [h for h in res if h in confirmatory])
    refs = sorted({r for c in comparators.values() for r in c})
    for ref in refs:
        rej = holm({h: res[h]["vs"][ref]["p_value"] for h in res if h in confirmatory and ref in res[h]["vs"]})
        for h in res:
            if ref in res[h]["vs"]:
                v = res[h]["vs"][ref]
                v["holm_reject"] = bool(rej.get(h, False))
                v["passes"] = bool(v["holm_reject"] and v["diff"] > 0 and v["ci_low"] > 0 and v["seeds_ok"])
    for h, rec in res.items():
        rec["claim"] = bool(rec["confirmatory"] and rec["vs"] and all(v["passes"] for v in rec["vs"].values()))
    return res


def score_registered(y: pd.Series, groups: pd.Series, models: list, pred: dict, seeds: dict, comparators: list,
                     head: str, *, n_boot: int = N_BOOT) -> dict:
    """The registered TON analysis: Δρ for every (SENTINEL model × comparator) pair, Holm across all pairs. The
    first model of ``models`` is the primary model (M\\*); only it can carry the label."""
    res, pv = {}, {}
    for m in models:
        idx = pred[m].index
        yy = y.reindex(idx).to_numpy(float)
        g = groups.reindex(idx).to_numpy()
        pc = _col(pred[m], head, idx)
        cs = {s: _col(f, head, idx) for s, f in seeds[m].items()}
        rec = {"model": m, **describe(yy, g, pc, n_boot=n_boot), "vs": {}}
        for ref in comparators:
            rs = {s: _col(f, head, idx) for s, f in seeds[ref].items()}
            rec["vs"][ref] = _versus(yy, g, pc, cs, ref, _col(pred[ref], head, idx), rs, n_boot)
            pv[f"{m}|{ref}"] = rec["vs"][ref]["p_value"]
        res[m] = rec
    holm_seed_pairs({f"{m}|{ref}": {"x": rec["vs"][ref]} for m, rec in res.items() for ref in rec["vs"]},
                    [f"{m}|{ref}" for m, rec in res.items() for ref in rec["vs"]])
    rej = holm(pv)
    for m, rec in res.items():
        for ref, v in rec["vs"].items():
            v["holm_reject"] = bool(rej.get(f"{m}|{ref}", False))
            v["better_than"] = bool(v["holm_reject"] and v["diff"] > 0 and v["ci_low"] > 0)
            v["passes"] = bool(v["better_than"] and v["seeds_ok"])
        rec["label"] = bool(m == models[0] and rec["vs"] and all(v["passes"] for v in rec["vs"].values()))
    return {"head": head, "n_tests": len(pv), "models": res}
