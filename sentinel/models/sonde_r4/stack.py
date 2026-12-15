# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""R4-A, development screen (lead, 2026-12-15): a lead-wise stacked quantile combination of members.
- The forecast is sum_m w_m * sort(q_m) (Vincentization), with w on the simplex.
- The weights are chosen per (variable, lead) on a simplex grid. The criterion is the mean over sites of the
  per-site mean CRPS, on the fold's early-stopping (ES) rows only.
- The ES rows and the rows that are scored must not share a site.
CRPS is the S-1 scorer's: plausible clip, back-transform, 19-level pinball average (evaluate + score_h3)."""

from __future__ import annotations

import itertools

import numpy as np


def simplex_grid(k: int, step: float = 0.05) -> np.ndarray:
    n = int(round(1 / step))
    pts = [c for c in itertools.product(range(n + 1), repeat=k) if sum(c) == n]
    return np.asarray(pts, float) / n


def crps_rows(var: str, q_model: np.ndarray, y_model: np.ndarray) -> np.ndarray:
    """Per-row CRPS in original units, the S-1 scorer's maths (score_rows: clip, sort, back-transform, pinball)."""
    from sentinel.models.sonde.evaluate import clip_plausible, from_model_space, pinball_crps
    q = from_model_space(var, np.sort(clip_plausible(var, q_model), axis=-1))
    y = from_model_space(var, np.asarray(y_model, dtype="float64"))
    return pinball_crps(y, q).astype("float32")


def combine(members: list[np.ndarray], w: np.ndarray) -> np.ndarray:
    return sum(float(wi) * np.sort(m, axis=-1) for wi, m in zip(w, members))


def site_mean(values: np.ndarray, sites: np.ndarray) -> np.ndarray:
    u, inv = np.unique(sites, return_inverse=True)
    s = np.bincount(inv, weights=values)
    c = np.bincount(inv)
    return s / c


def fit_weights(var: str, members: list[np.ndarray], y: np.ndarray, sites: np.ndarray, *, step: float = 0.05) -> dict:
    """The weights, on the simplex grid, minimising the mean over sites of the per-site mean CRPS on these rows."""
    best, best_w = np.inf, None
    for w in simplex_grid(len(members), step):
        loss = float(np.mean(site_mean(crps_rows(var, combine(members, w), y), sites)))
        if loss < best:
            best, best_w = loss, w
    return {"weights": [float(x) for x in best_w], "loss": best, "n_rows": int(y.size),
            "n_sites": int(np.unique(sites).size)}


def disjoint_sites(fit_sites: np.ndarray, score_sites: np.ndarray) -> None:
    common = np.intersect1d(np.unique(fit_sites), np.unique(score_sites))
    if common.size:
        raise SystemExit(f"R4-A: {common.size} site(s) are in both the weight rows and the scored rows: refused")


def skill_table(var: str, cand: np.ndarray, refs: dict, y: np.ndarray, sites: np.ndarray) -> dict:
    """Median per-site and pooled CRPS skill of ``cand`` against each reference, on rows where all are finite."""
    c = crps_rows(var, cand, y)
    out = {}
    for name, q in refs.items():
        r = crps_rows(var, q, y)
        ok = np.isfinite(c) & np.isfinite(r)
        sc, sr = site_mean(c[ok], sites[ok]), site_mean(r[ok], sites[ok])
        sk = 1 - sc / sr
        out[name] = {"median_site_skill": float(np.median(sk[np.isfinite(sk)])),
                     "pooled_skill": float(1 - c[ok].sum() / r[ok].sum()), "n_sites": int(sc.size),
                     "n_rows": int(ok.sum())}
    return out
