"""Pool-validation selection for the M4 arch-v2 tracks, with the uncertainty of the margin
reported BESIDE the stamped winner (lead ruling of 2026-11-14, before any validation number).

New module, no network, no protected read of its own: fold scores come from registry rows of
experiment ``chemtox_arch_v2_select`` and residuals from the driver's ``predictions.parquet`` joined
to pool rows obtained through ``arch_v2_guard.load_training_pool()``.

The stamped rule is unchanged
-----------------------------
Amendment §7.1: selection score = **mean micro-RMSE over the track's selection folds**; one winner
per entry, **lowest mean, ties broken by the worst fold**; the worse half, the worst fold, the
per-fold scores and the top-5 spread are retained. :func:`rank` implements exactly that.

What is added (lead ruling 2026-11-14): the margin's noise, measured, not assumed
--------------------------------------------------------------------------------
The stamped winner is chosen on a one-seed fold mean with no interval. Two readings are now put
beside it and are **reporting, never a change of winner**:

1. **Fold sign count** (:func:`paired_fold_comparison`): for the winner against each other
   configuration, the per-fold paired difference, the number of folds on which the winner is
   better, and the range of the differences. With 3–4 folds this is a count, not a test, and is
   labelled so.
2. **Unit-level paired bootstrap** (:func:`paired_unit_bootstrap`): the two configurations'
   residuals on the SAME validation rows, pooled over the track's folds; the difference in
   micro-RMSE is resampled over ``holdout_unit`` (amendment §2.3's resampling unit) B times;
   two-sided 95 % percentile interval. This is the §12.2 machinery applied to pool validation.

The reading rule, fixed here before the first driver run
--------------------------------------------------------
* A configuration is **separable** from the winner iff its unit-bootstrap interval of
  (its RMSE − winner's RMSE) excludes 0 under ``holdout_unit`` clustering, B = :data:`B_SELECTION`.
* The **indistinguishable set** is the winner plus every configuration not separable from it.
* If the indistinguishable set has more than one member, the write-up states "winner by the
  stamped tie-break; not separable at pool validation from <k> other configuration(s)", lists them,
  and the winner's identity carries no weight beyond that sentence. The winner is still the one
  that goes into the freeze, as stamped.
* The same reading applies when the comparator of condition (a) (F2) or the baseline of (b) (F3)
  is named by pool validation: the named arm is the stamped lowest mean; its indistinguishable set
  is reported beside the name.
* **T6b**: the combined fold ``G2xTOP`` does **not** enter the T6 mean (lead ruling 2026-11-14;
  the protocol was silent). It is scored and reported as its own cell.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

__all__ = ["SelectionError", "B_SELECTION", "T6B_FOLD", "TRACK_FOLDS", "Ranked", "rank",
           "paired_fold_comparison", "paired_unit_bootstrap", "indistinguishable_set",
           "selection_report"]


class SelectionError(ValueError):
    """A pre-registered selection rule was violated by the caller."""


B_SELECTION = 2_000
T6B_FOLD = "G2xTOP"
TRACK_FOLDS = {"T1": ("G0", "G1", "G2", "G3"), "T6": ("S1", "S2", "S3")}


@dataclass(frozen=True)
class Ranked:
    key: tuple                #: (entry, config_index)
    mean: float
    worst: float
    per_fold: dict = field(default_factory=dict)


def _folds_of(track: str) -> tuple[str, ...]:
    if track not in TRACK_FOLDS:
        raise SelectionError(f"track must be T1 or T6, got {track!r}")
    return TRACK_FOLDS[track]


def rank(scores: Mapping[tuple, Mapping[str, float]], *, track: str) -> list[Ranked]:
    """The stamped rule. ``scores[(entry, config)] = {fold_name: micro_rmse}``.

    Every configuration must carry every selection fold of the track (a missing fold is a
    failed or unfinished fit and is refused rather than averaged over fewer folds); the T6b fold
    is ignored here by ruling.
    """
    folds = _folds_of(track)
    out = []
    for key, per in scores.items():
        missing = [f for f in folds if f not in per]
        if missing:
            raise SelectionError(f"{key}: fold scores missing for {missing}; a configuration is "
                                 f"ranked on every selection fold or not at all")
        vals = [float(per[f]) for f in folds]
        if not np.isfinite(vals).all():
            raise SelectionError(f"{key}: non-finite fold score")
        out.append(Ranked(tuple(key), float(np.mean(vals)), float(np.max(vals)),
                          {f: float(per[f]) for f in folds}))
    out.sort(key=lambda r: (r.mean, r.worst, r.key))
    return out


def paired_fold_comparison(winner: Ranked, others: Sequence[Ranked]) -> list[dict]:
    """Per-fold paired differences (other − winner); positive favours the winner."""
    res = []
    for o in others:
        d = {f: o.per_fold[f] - winner.per_fold[f] for f in winner.per_fold}
        vals = np.array(list(d.values()))
        res.append({"key": o.key, "mean_difference": float(vals.mean()),
                    "winner_better_on_folds": int((vals > 0).sum()), "n_folds": int(vals.size),
                    "difference_range": [float(vals.min()), float(vals.max())],
                    "per_fold_difference": d,
                    "note": "a sign count over 3-4 folds, not a test"})
    return res


def paired_unit_bootstrap(resid_a: np.ndarray, resid_b: np.ndarray, units: np.ndarray, *,
                          B: int = B_SELECTION, seed: int = 0) -> dict:
    """95 % percentile interval of micro-RMSE(a) − micro-RMSE(b), resampling hold-out units.

    ``resid_a`` and ``resid_b`` are residuals on IDENTICAL rows (paired); ``units`` the row's
    ``holdout_unit``. Returns the point difference, the interval, and whether it excludes 0.
    """
    a = np.asarray(resid_a, dtype=float)
    b = np.asarray(resid_b, dtype=float)
    u = np.asarray(units)
    if a.shape != b.shape or a.shape != u.shape or a.ndim != 1 or a.size == 0:
        raise SelectionError("paired bootstrap needs two equal-length residual vectors on the "
                             "same rows and one unit label per row")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise SelectionError("non-finite residual")
    uniq, inv = np.unique(u, return_inverse=True)
    n_units = uniq.size
    if n_units < 2:
        raise SelectionError("fewer than two hold-out units; nothing to resample")
    # per-unit sums of squared residuals and counts, so a resample is a weighted sum
    sa = np.bincount(inv, weights=a * a, minlength=n_units)
    sb = np.bincount(inv, weights=b * b, minlength=n_units)
    cnt = np.bincount(inv, minlength=n_units).astype(float)
    point = float(np.sqrt(sa.sum() / cnt.sum()) - np.sqrt(sb.sum() / cnt.sum()))
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_units, size=(B, n_units))
    w = np.stack([np.bincount(d, minlength=n_units) for d in draws]).astype(float)
    ra = np.sqrt((w @ sa) / (w @ cnt))
    rb = np.sqrt((w @ sb) / (w @ cnt))
    diff = ra - rb
    lo, hi = np.percentile(diff, [2.5, 97.5])
    return {"point_difference": point, "ci_low": float(lo), "ci_high": float(hi), "B": int(B),
            "n_rows": int(a.size), "n_units": int(n_units), "clustering": "holdout_unit",
            "excludes_zero": bool(lo > 0 or hi < 0), "seed": int(seed)}


def indistinguishable_set(winner_key: tuple, bootstraps: Mapping[tuple, Mapping]) -> list[tuple]:
    """The winner plus every configuration whose paired interval with it includes 0."""
    return [winner_key] + [k for k, b in bootstraps.items() if not b["excludes_zero"]]


def selection_report(track: str, scores: Mapping[tuple, Mapping[str, float]],
                     residuals: Mapping[tuple, tuple[np.ndarray, np.ndarray]] | None = None,
                     *, top_k: int = 5, B: int = B_SELECTION) -> dict:
    """Everything §7.1 retains, plus the two uncertainty readings and the reading-rule verdict.

    ``residuals[(entry, config)] = (resid_vector, unit_vector)`` on the pooled validation rows of
    the track's selection folds, in one fixed row order shared by every configuration.
    """
    ranked = rank(scores, track=track)
    if not ranked:
        raise SelectionError("nothing to rank")
    winner, rest = ranked[0], ranked[1:]
    n = len(ranked)
    top = ranked[:top_k]
    rep = {"track": track, "rule": "lowest mean micro-RMSE over the selection folds; ties by "
                                  "worst fold (amendment §7.1, unchanged)",
           "t6b_fold_in_mean": False,
           "winner": {"key": winner.key, "mean": winner.mean, "worst": winner.worst,
                      "per_fold": winner.per_fold},
           "n_configurations": n,
           "worse_half": [r.key for r in ranked[n // 2:]],
           "top_k": [{"key": r.key, "mean": r.mean, "worst": r.worst} for r in top],
           "top_k_spread": (top[-1].mean - top[0].mean) if len(top) > 1 else 0.0,
           "fold_sign_counts": paired_fold_comparison(winner, rest[:max(top_k - 1, 0)]),
           "unit_bootstrap": {}, "indistinguishable_set": [winner.key],
           "verdict": None}
    if residuals is not None and winner.key in residuals:
        ra, ua = residuals[winner.key]
        boots = {}
        for r in rest[:max(top_k - 1, 0)]:
            if r.key not in residuals:
                raise SelectionError(f"{r.key}: no residuals supplied for the bootstrap")
            rb, ub = residuals[r.key]
            if not np.array_equal(np.asarray(ua), np.asarray(ub)):
                raise SelectionError(f"{r.key}: residual rows are not the winner's rows (paired "
                                     f"on identical rows is required)")
            boots[r.key] = paired_unit_bootstrap(rb, ra, ua, B=B)   # other − winner
        rep["unit_bootstrap"] = {str(k): v for k, v in boots.items()}
        ind = indistinguishable_set(winner.key, boots)
        rep["indistinguishable_set"] = ind
    k = len(rep["indistinguishable_set"]) - 1
    rep["verdict"] = ("winner separable from every compared configuration at pool validation"
                      if k == 0 and rep["unit_bootstrap"] else
                      f"winner by the stamped tie-break; not separable at pool validation from "
                      f"{k} other configuration(s)" if rep["unit_bootstrap"] else
                      "no residuals supplied: fold sign counts only; separability not assessed")
    return rep
