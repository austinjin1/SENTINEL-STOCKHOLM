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


def predict_pinned_seeds(fr: dict, family: str, route: str, name: str, design, folds, mans: dict):
    """(seed mean, {seed: frame}) of a model or an ensemble, from the pinned states only (``prefit.predict_pinned``
    per member, ``per_seed=True``)."""
    from sentinel.models.microbe import prefit as PF

    frames = {}
    for m in members(name):
        _, fm = PF.predict_pinned(fr, family, route, m, design, folds, mans=mans, per_seed=True)
        frames[m] = fm
    return combine(name, frames)


def b4_check(hyps: dict, n_boot: int = 2000) -> dict:
    """``hyps`` = {key: (y, domain, site, {candidate seed: prediction}, {comparator: {seed: prediction}})} for one
    family. Returns {key: {"by_ref": {comparator: {...}}, "pass": bool, "candidate_seeds": n}}."""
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
        rej = holm_bonferroni({str(k): p for k, (_, p) in d.items() if np.isfinite(p)})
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
