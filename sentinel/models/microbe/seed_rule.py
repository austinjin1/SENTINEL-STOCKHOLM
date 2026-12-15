# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Ruling B4 (seeds) on the NEON look ``M3/test`` (arch-v2 lead rulings §2.2; NEON-path review addendum of 2026-12-08;
lead ruling of 2026-12-08).

**B4, as stamped.** "A stochastic candidate must exceed each comparator in each of seeds 0–2, not only in the seed
mean. A deterministic candidate is compared with each seed of every stochastic comparator, and its label states that
the candidate has no seed variation."

**As applied here** (the same test as the seed-mean references, run per seed):
- Every pair (candidate seed s, comparator seed s′) gets the paired bootstrap at the site and the domain unit
  (``evaluate.paired_vs``).
- Holm runs across the family's hypotheses, per (comparator, s, s′, unit), as for the seed-mean tests.
- A hypothesis passes a comparator only if **every** pair is a Holm rejection at **both** units with a positive
  difference. A point-estimate ordering is not enough.
- A deterministic model has one seed, so the clause about a deterministic candidate follows from the pairing.

**Per-seed predictions.** :func:`predict_pinned_seeds` returns the seed mean and every seed of a model, an ensemble
included. Ensemble seed s is the mean of each member's seed s; a deterministic member enters with its only seed. Its
seed mean equals ``prefit.predict_pinned``'s.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def members(name: str) -> list:
    return name[4:].split("+") if name.startswith("ens_") else [name]


def combine(name: str, frames: dict) -> tuple[pd.DataFrame, dict]:
    """(seed-mean frame, {seed: frame}) of ``name`` from {member: {seed: frame}}."""
    ms = members(name)
    for m in ms:
        if not frames.get(m):
            raise KeyError(f"{name}: no prediction for member {m}")
    seeds = sorted({s for m in ms for s in frames[m]})
    per = {}
    for s in seeds:
        if any(len(frames[m]) > 1 and s not in frames[m] for m in ms):
            raise KeyError(f"{name}: member seeds do not match (seed {s})")
        parts = [frames[m][s] if s in frames[m] else frames[m][min(frames[m])] for m in ms]
        per[s] = sum(parts) / len(parts)
    mean = sum(sum(frames[m].values()) / len(frames[m]) for m in ms) / len(ms)
    return mean, per


# ------------------------------------------------------------------------------------------------ the look's baselines
DESCRIPTIVE = ("log_tn",)
"""The NEON look's descriptive targets (deviations 06, rulings D6-2/D6-3).
- ``log_doc`` and ``log_no3`` are label-eligible: their strongest non-TabPFN baseline, ``xgb_v4clr_context``, is
  pre-fitted (ruling rev1 N-2).
- ``log_tn`` stays descriptive: its baseline ``xgb_v4clr_mo`` has no pre-fit path, for a reason unrelated to TabPFN.

The look's baseline plan lives here, not in ``prefit_extra.py``: that module is tied to every extra state (B-3) and
stays untouched. Its fit, load and predict code is used unchanged."""


def baseline_source(fr: dict, family: str) -> dict:
    """{target: ("main" | "extra" | "descriptive", model)} for every target of a family."""
    from sentinel.models.microbe import prefit_extra as PX

    main = set(PX.main_models(fr, family))
    return {t: ("descriptive", m) if t in DESCRIPTIVE else (("main", m) if m in main else ("extra", m))
            for t, m in PX.baselines(fr, family).items()}


def extra_units(fr: dict) -> list:
    """The extra (family, route, model, seed, targets, params, track) units, before expansion over domains: every
    non-descriptive baseline that the main plan does not fit, on its own targets. Raises when such a baseline is an
    ensemble or has no pre-fit path."""
    from sentinel.models.microbe import archv2 as AV
    from sentinel.models.microbe import prefit as PF
    from sentinel.models.microbe import prefit_extra as PX

    out = []
    fams = (("P", ("timeout", "reserve")),) + ((("G", ("timeout",)),) if fr.get("model_geo") else ())
    for fam, routes in fams:
        track = fr["model"]["track"] if fam == "P" else fr["model_geo"]["track"]
        by_model: dict = {}
        for t, (kind, m) in baseline_source(fr, fam).items():
            if kind != "extra":
                continue
            if m.startswith("ens_") or not (m == "wa_pls" or m in PF.B_SUPPORTED or m in PF.VM_SUPPORTED):
                raise PX.ExtraError(f"{fam}:{t}: the baseline {m} has no pre-fit path (deviations 02 §4; 06)")
            by_model.setdefault(m, []).append(t)
        for route in routes:
            params = {} if route == "timeout" else {"descriptors": False}
            for m in sorted(by_model):
                for s in ((0, 1, 2) if AV.stochastic(m) else (0,)):
                    out.append({"family": fam, "route": route, "model": m, "seed": s, "targets": by_model[m],
                                "params": params, "track": track})
    return out


def predict_baselines(fr: dict, family: str, route: str, design, folds, mans: dict, xmans: dict):
    """The strongest simple baseline of every non-descriptive target, from its pinned states. Returns (seed-mean
    frame, {seed: frame}, {target: seeds}); seed s holds each target's baseline at seed s, or at its only seed."""
    from sentinel.models.microbe import prefit_extra as PX

    means, per = {}, {}
    for t, (kind, m) in baseline_source(fr, family).items():
        if kind == "descriptive":
            continue
        if kind == "main":
            mean, fs = predict_pinned_seeds(fr, family, route, m, design, folds, mans)
        else:
            mean, fs = PX.predict_pinned_extra(fr, family, route, m, design, folds, xmans)
        means[t] = mean[t]
        per[t] = {s: f[t] for s, f in fs.items()}
    seeds = sorted({s for v in per.values() for s in v})
    by_seed = {s: pd.DataFrame({t: (v[s] if s in v else v[min(v)]) for t, v in per.items()}) for s in seeds}
    return pd.DataFrame(means), by_seed, {t: sorted(v) for t, v in per.items()}


def write_p(fr: dict, design, folds_by_route: dict, out, mans: dict, xmans: dict) -> dict:
    """The P family's prediction half of the look, shared by the claim (``microbe_final.predict_and_seal``) and the
    pre-claim exercise (``prefit_look.rehearse_writers``; NEON delta review B-2).

    For each route it writes:
    - every model's seed mean and every seed (`<route>__<name>[__seed<s>].parquet`; ruling B4);
    - the strongest simple baselines' seed mean and seeds (`<route>__ssb[__seed<s>].parquet`; deviations 02).

    Returns the seeds record that the claim writes as ``seeds.json``."""
    from sentinel.models.microbe.design import TARGET_NAMES

    m = fr["model"]
    names = [m["name"]] + list(m["comparators"])
    rec: dict = {"P": {}, "ssb": {}}
    for route, folds in folds_by_route.items():
        rec["P"][route] = {}
        for nm in names:
            mean, per = predict_pinned_seeds(fr, "P", route, nm, design, folds, mans)
            mean[list(TARGET_NAMES)].to_parquet(out / f"{route}__{nm}.parquet")
            for s, f in per.items():
                f[list(TARGET_NAMES)].to_parquet(out / f"{route}__{nm}__seed{s}.parquet")
            rec["P"][route][nm] = sorted(per)
        bm, bs, bseeds = predict_baselines(fr, "P", route, design, folds, mans, xmans)
        bm.to_parquet(out / f"{route}__ssb.parquet")
        for s, f in bs.items():
            f.to_parquet(out / f"{route}__ssb__seed{s}.parquet")
        rec["ssb"][route] = bseeds
    return rec


def predict_pinned_seeds(fr: dict, family: str, route: str, name: str, design, folds, mans: dict):
    """(seed mean, {seed: frame}) of a model or an ensemble, from the pinned states only (``prefit.predict_pinned``
    per member, ``per_seed=True``)."""
    from sentinel.models.microbe import prefit as PF

    frames = {}
    for m in members(name):
        _, fm = PF.predict_pinned(fr, family, route, m, design, folds, mans=mans, per_seed=True)
        frames[m] = fm
    return combine(name, frames)


def b4_check(hyps: dict, n_boot: int = 2000, family_keys=None) -> dict:
    """``hyps`` = {key: (y, domain, site, {candidate seed: prediction}, {comparator: {seed: prediction}})} for one
    family. The comparators are keyed by reference ROLE (pre-freeze review F-1: as the seed-mean test). Returns
    {key: {"by_ref": {comparator: {...}}, "pass": bool, "candidate_seeds": n}}.

    ``family_keys`` (pre-freeze review G-1): the FIXED Holm family, e.g. the 16 stamped H-M3 hypotheses or the 8 H-GEO
    targets. Each Holm family (role, seed pair, unit) then holds every one of them; a key without that test (too few
    labels, no such seed, a NaN p) enters with p = 1, so it is not rejected and the denominator never shrinks."""
    from sentinel.eval.bootstrap import holm_bonferroni
    from sentinel.models.microbe import evaluate as E

    tests: dict = {}
    for key, (y, dom, site, cs, refs) in hyps.items():
        for ref, rs in refs.items():
            for s, pc in cs.items():
                for s2, pr in rs.items():
                    a = E.paired_vs(y, pc, pr, dom, site, n_boot=n_boot)
                    b = E.paired_vs(y, pc, pr, dom, dom, n_boot=n_boot)
                    tests.setdefault((ref, s, s2, "site"), {})[key] = (a["diff"], a["p_value"])
                    tests.setdefault((ref, s, s2, "domain"), {})[key] = (b["diff"], b["p_value"])
    ok: dict = {}
    for tk, d in tests.items():
        if family_keys is None:
            rej = holm_bonferroni({str(k): p for k, (_, p) in d.items() if np.isfinite(p)})
        else:
            fam = {str(k): 1.0 for k in family_keys}
            fam.update({str(k): float(p) for k, (_, p) in d.items() if np.isfinite(p)})
            rej = holm_bonferroni(fam)
        for k, (diff, _) in d.items():
            ok[(tk, k)] = bool(rej.get(str(k))) and np.isfinite(diff) and diff > 0
    out = {}
    for key, (_, _, _, cs, refs) in hyps.items():
        by = {}
        for ref, rs in refs.items():
            cells = [(ok[((ref, s, s2, u), key)], *tests[(ref, s, s2, u)][key]) for s in cs for s2 in rs
                     for u in ("site", "domain")]
            by[ref] = {"pass": bool(cells) and all(c[0] for c in cells), "pairs": len(cs) * len(rs),
                       "min_diff": float(np.nanmin([c[1] for c in cells])) if cells else None,
                       "max_p": float(np.nanmax([c[2] for c in cells])) if cells else None}
        out[key] = {"by_ref": by, "pass": bool(by) and all(v["pass"] for v in by.values()),
                    "candidate_seeds": len(cs)}
    return out


# ------------------------------------------------------------------------------------------------ sensitivity
def time_match_sensitivity(S: pd.DataFrame, P: dict, cand: str, refs: dict, targets, n_boot: int = 2000,
                           labels: pd.DataFrame | None = None) -> dict:
    """Protocol §2.2 / amendment §7.3 (I-05 review I5-1): the comparisons repeated without the rows whose chemistry
    was joined by the ±24 h fallback (``chem_match == 'time'``). Descriptive. ``refs`` = {target: [model]}.
    ``labels`` holds the targets when they are not columns of ``S`` (the protected GEO labels)."""
    from sentinel.models.microbe import evaluate as E

    idx = P[cand].index
    Sx = S.loc[idx]
    keep = (Sx["chem_match"].astype(str) != "time").to_numpy()
    dom, site = Sx["domain_id"].astype(str), Sx["site_id"].astype(str)
    out = {}
    for t in targets:
        y_all = (labels.reindex(idx)[t] if labels is not None else Sx[t]).to_numpy(float)
        y = np.where(keep, y_all, np.nan)
        rec = {"n_time_matched_excluded": int((~keep & np.isfinite(y_all)).sum())}
        if np.isfinite(y).sum() < 10:
            out[t] = {**rec, "status": "fewer than 10 rows without time-matched chemistry"}
            continue
        sm = E.summary(y, P[cand][t].to_numpy(float), dom.to_numpy())
        ci = E.cis(y, P[cand][t].to_numpy(float), dom.to_numpy(), site.to_numpy(), n_boot=n_boot)
        rec.update(r2=sm["r2"], ci=ci["r2"], n=sm["n"], vs={})
        for ref in refs.get(t, []):
            a = E.paired_vs(y, P[cand][t], P[ref][t], dom, site, n_boot=n_boot)
            b = E.paired_vs(y, P[cand][t], P[ref][t], dom, dom, n_boot=n_boot)
            rec["vs"][ref] = {"diff": a["diff"], "ci_site": [a["ci_low"], a["ci_high"]], "p_site": a["p_value"],
                              "ci_domain": [b["ci_low"], b["ci_high"]], "p_domain": b["p_value"]}
        out[t] = rec
    return out
