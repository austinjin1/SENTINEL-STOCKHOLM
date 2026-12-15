# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""R4-A PI-GBM and the X-KNN control (plan §3, §4): helpers around the frozen G1c recipe.

* :func:`temp_fixed` — the frozen ``GBMRef`` ``fixed`` selection holding only G1c's selected TEMPERATURE forms
  (``temp_c_mean`` direct_1000, ``temp_c_7dadm`` derived_1000_0.25; ``gbm_c`` selection row of round 3). The DO members
  are not fitted (R4-A has no DO arm); the temperature members are the same LightGBM fits as G1c's candidates.
* :func:`add_series` — appends a donor series as dynamic channels (same day + trailing 7 / 30-day means; the frozen
  ``gbm_ref.append_stack``).
* :func:`residualise` / :func:`add_back` — configuration A2: every temperature label the frozen members read
  (daily T_mean / T_max / T_min, hourly sonde T, grab T) minus the donor Tw of that location-day, and T_7dadm minus the
  strict trailing 7-day mean of the donor Tw, so that 7-DADMax = trailing7(T_max) is consistent in both forms.
  Predictions get the same base added back.
* :func:`nested_donor_climatology` — X-KNN: the donor-weighted observed monthly-mean climatology of the SAME donors,
  weights and nested (k, j) exclusion as :func:`donor_phys.nested_predict`, from fold k's fit + ES donors' train-block
  observations only.
"""

from __future__ import annotations

import dataclasses

import numpy as np

TEMP_FIXED = {"selected": {"temp_c_mean": ["direct", 1000, None], "temp_c_7dadm": ["derived", 1000, 0.25]},
              "selected_inst": {"T": [1000, 0.25]}}


def temp_fixed() -> dict:
    return {"selected": {k: list(v) for k, v in TEMP_FIXED["selected"].items()},
            "selected_inst": {k: list(v) for k, v in TEMP_FIXED["selected_inst"].items()}}


def add_series(fs, series: np.ndarray, name: str):
    from ..gso_mt.gbm_ref import append_stack

    return append_stack(fs, series, name)


def _trail7(x):
    from ...models.hydromet.data import trailing_mean_strict

    return trailing_mean_strict(np.asarray(x, "float64"), 7)


def residualise(v2, tw: np.ndarray):
    """A copy of the V2Train ``v2`` whose temperature labels are minus the donor base (module docstring)."""
    from ..gso_mt.data import DAILY

    tw = np.asarray(tw, "float64")
    if tw.shape != v2.daily.shape[:2]:
        raise ValueError(f"donor series {tw.shape} does not match the labels {v2.daily.shape[:2]}")
    daily = v2.daily.copy()
    for k in ("T_mean", "T_max", "T_min"):
        daily[:, :, DAILY.index(k)] = daily[:, :, DAILY.index(k)] - tw
    daily[:, :, DAILY.index("T_7dadm")] = daily[:, :, DAILY.index("T_7dadm")] - _trail7(tw)
    inst = v2.inst_val.copy()
    inst[:, :, 0] = inst[:, :, 0] - tw
    hourly = v2.hourly.copy()
    rows = np.flatnonzero(v2.hourly_row >= 0)
    if len(rows):
        hourly[v2.hourly_row[rows], :, :, 0] = hourly[v2.hourly_row[rows], :, :, 0] - tw[rows][:, :, None]
    return dataclasses.replace(v2, daily=daily, inst_val=inst, hourly=hourly)


def add_back(pred: dict, tw_rows: np.ndarray) -> dict:
    """``pred`` from ``gbm_c.predict_scored`` on residualised members; ``tw_rows`` (n, T) the donor Tw of those rows."""
    out = dict(pred)
    tw_rows = np.asarray(tw_rows, "float64")
    out["tw"] = (np.asarray(pred["tw"], "float64") + tw_rows).astype("float32")
    out["d7"] = (np.asarray(pred["d7"], "float64") + _trail7(tw_rows)).astype("float32")
    if "dmax" in pred:
        out["dmax"] = (np.asarray(pred["dmax"], "float64") + tw_rows).astype("float32")
    return out


def nested_donor_climatology(pool, calib, fold: str, *, n_d=10, min_nse=0.5, log=print) -> dict:
    """{"tw_clim", "d7_clim": (S, T)}: per location, sum_i w_i * (donor i's observed train-block monthly mean of
    temp_c_mean / temp_c_7dadm) at each day's calendar month. Donors, distances, weights and the (k, j) exclusion are
    those of ``donor_phys.nested_predict`` (the frozen ``predict_full`` rule: n_d nearest, w = 1/(d + 0.1))."""
    from ..r3 import refs as R
    from . import donor_phys as DP

    d = R.PoolData(pool)
    reg = np.asarray(pool.region).astype(str)
    cidx = np.asarray(calib["idx"], int)
    if calib.get("fold") not in (None, fold) or (reg[cidx] == fold).any():
        raise ValueError(f"calibration is not fold {fold}'s")
    good = np.isfinite(calib["nse"]) & (calib["nse"] >= min_nse)
    dreg = reg[cidx]
    months = pool.dates.month.to_numpy()
    clim = {}
    for v in ("temp_c_mean", "temp_c_7dadm"):
        y = np.asarray(pool.y[v], "float64")[cidx[good]]
        c = np.full((len(y), 13), np.nan)
        for m in range(1, 13):
            with np.errstate(all="ignore"):
                c[:, m] = np.nanmean(np.where(months[None, :] == m, y, np.nan), axis=1)
        clim[v] = c
    ref = DP._model_with_donors(pool, calib, good, None, n_d)
    S, T = len(pool.sites), len(pool.dates)
    out = {"tw_clim": np.full((S, T), np.nan, "float32"), "d7_clim": np.full((S, T), np.nan, "float32")}
    for j in sorted(set(reg)):
        tgt = np.flatnonzero(reg == j)
        if not len(tgt):
            continue
        dm = good if j == fold else good & (dreg != j)
        keep = dm[good]
        dx = ref.donor_x[keep]
        Xq = np.nan_to_num((ref._attr_matrix(d, tgt) - ref.attr_mean) / ref.attr_std, nan=0.0)
        dist = np.sqrt(((Xq[:, None, :] - dx[None, :, :]) ** 2).sum(-1))
        k = min(n_d, dx.shape[0])
        nn = np.argsort(dist, axis=1)[:, :k]
        w = 1.0 / (np.take_along_axis(dist, nn, axis=1) + 0.1)
        w = w / w.sum(axis=1, keepdims=True)
        for v, key in (("temp_c_mean", "tw_clim"), ("temp_c_7dadm", "d7_clim")):
            c = clim[v][keep][nn]                                    # (n, k, 13)
            ok = np.isfinite(c)
            ww = np.where(ok, w[:, :, None], 0.0)
            num = (np.where(ok, c, 0.0) * ww).sum(1)
            den = ww.sum(1)
            mc = np.divide(num, den, out=np.full(num.shape, np.nan), where=den > 0)   # (n, 13)
            out[key][tgt] = mc[:, months].astype("float32")
        log(f"[x_knn] fold {fold}: region {j}: {len(tgt)} locations, {int(dm.sum())} donors")
    return out
