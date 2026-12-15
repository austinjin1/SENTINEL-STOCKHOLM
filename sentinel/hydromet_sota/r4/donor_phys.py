# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Nested-LORO donor air2stream (round-4 screening input for the physics-informed GBM, PI-GBM).

The round-3 Pc reference (``r3.refs.PcSchema``: frozen ``Air2StreamRegional``, donors over the 40 schema statics)
predicts a site from the per-site calibrated parameters of its k nearest donors. Here:

* :func:`calibrate_fold` calibrates, for fold k, the per-site air2stream parameters of fold k's fit + early-stopping
  locations only (the round-3 Pc candidate set; lead ruling 01, L-1): no calibration job of fold k reads a
  region-k label;
* :func:`nested_predict` gives, for fold k, the donor air2stream series of EVERY pool location:
  - a location in region k (the scored region) uses all of fold k's donors (as round-3 Pc);
  - a location in region j != k uses donors outside j, and a 7-DADMax offset pooled outside j (L-2),
  so a model trained on fold k's fit rows with this series as an input sees it with an out-of-region error, as it
  will have on region k. No label of region k enters fold k; no label of region j enters region j's series.

Attribute normalisation follows the frozen ``fit`` (over fold k's donors). ``n_d`` is the donor count (10).
"""

from __future__ import annotations

import warnings

import numpy as np

A2S = ("a1", "a2", "a3", "a5", "a6")


def candidates(pool, idx, min_obs: int = 365) -> np.ndarray:
    """The frozen ``Air2StreamRegional.fit`` candidate rule over ``idx`` (order kept): >= ``min_obs`` daily means."""
    idx = np.asarray(idx, int)
    n = np.isfinite(pool.y["temp_c_mean"][idx]).sum(1)
    return idx[n >= min_obs]


def calibrate_fold(pool, fold: str, fit_idx, es_idx, *, device="cuda", threads=2, iters=300, lr=0.05, min_obs=365,
                   log=print) -> dict:
    """Per-fold calibration over fold ``fold``'s fit + early-stopping locations only, exactly the candidate set of the
    round-3 Pc fit (lead ruling 01, L-1): no calibration job of fold k reads a region-k label."""
    from ..r3 import refs as R

    reg = np.asarray(pool.region).astype(str)
    idx = np.r_[np.asarray(fit_idx, int), np.asarray(es_idx, int)]
    if (reg[idx] == fold).any():
        raise ValueError(f"fold {fold}: a fit/early-stopping location lies in the held-out region")
    d, fs = R.PoolData(pool), R.PoolFS(pool)
    pc = R.PcSchema(R.schema_attr_cols(pool), device=device, threads=threads, k_donors=10, iters=iters, lr=lr,
                    min_obs=min_obs, min_calib_nse=0.5)
    cand = candidates(pool, idx, min_obs)
    cal = pc.calibrate(d, fs, cand, log=log)
    return {"fold": fold, "sites": np.array([pool.sites[i] for i in cand]), "idx": cand,
            "params": {k: np.asarray(v, "float64") for k, v in cal["params"].items()},
            "nse": np.asarray(cal["nse"], "float64"), "n_obs": np.asarray(cal["n_obs"])}


def _model_with_donors(pool, calib, donor_mask, dadm_offset, k):
    """A frozen PcSchema whose donor state is set to ``calib`` restricted to ``donor_mask`` (the frozen ``fit``
    computes exactly these fields from its own calibration)."""
    from ..r3 import refs as R

    pc = R.PcSchema(R.schema_attr_cols(pool), k_donors=k)
    d = R.PoolData(pool)
    didx = calib["idx"][donor_mask]
    pc.donor_sites = [pool.sites[i] for i in didx]
    pc.donor_params = {p: calib["params"][p][donor_mask] for p in A2S}
    X = pc._attr_matrix(d, didx)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        pc.attr_mean = np.nanmean(X, axis=0)
        sd = np.nanstd(X, axis=0)
    pc.attr_std = np.where(np.isfinite(sd) & (sd > 0), sd, 1.0)
    pc.donor_x = np.nan_to_num((X - pc.attr_mean) / pc.attr_std, nan=0.0)
    pc.dadm_offset = dadm_offset
    return pc


def nested_predict(pool, calib, fold: str, fit_idx, es_idx, *, n_d=10, min_nse=0.5, chunk=200, log=print) -> dict:
    """{"tw", "d7": (S, T) over every pool location; "n_donors", "median_donor_dist": per region} for fold ``fold``,
    from that fold's own calibration ``calib`` (:func:`calibrate_fold`).

    * region ``fold`` (scored): every good donor (all lie outside ``fold``), 7-DADMax offset over fit + ES locations;
    * region j != ``fold``: donors outside j, and the 7-DADMax offset over fit + ES locations outside j (L-2), so
      neither channel of a region-j series carries a region-j label."""
    from ...models.hydromet.baselines import dadm_from_mean, dadm_offset_by_month
    from ..r3 import refs as R

    d, fs = R.PoolData(pool), R.PoolFS(pool)
    reg = np.asarray(pool.region).astype(str)
    cidx = np.asarray(calib["idx"], int)
    if calib.get("fold") not in (None, fold) or (reg[cidx] == fold).any():
        raise ValueError(f"calibration is not fold {fold}'s")
    good = np.isfinite(calib["nse"]) & (calib["nse"] >= min_nse)
    dreg = reg[cidx]
    base = good
    trn = np.r_[np.asarray(fit_idx, int), np.asarray(es_idx, int)]
    S, T = len(pool.sites), len(pool.dates)
    tw = np.full((S, T), np.nan, "float32")
    d7 = np.full((S, T), np.nan, "float32")
    nd, dist = {}, {}
    ref = _model_with_donors(pool, calib, base, None, n_d)      # normalisation over fold k's donors (frozen fit)
    months = d.dates.month.to_numpy()
    for j in sorted(set(reg)):
        tgt = np.flatnonzero(reg == j)
        if not len(tgt):
            continue
        dm = base if j == fold else base & (dreg != j)
        off = dadm_offset_by_month(d, trn if j == fold else trn[reg[trn] != j])
        pc = _model_with_donors(pool, calib, dm, off, n_d)
        pc.attr_mean, pc.attr_std = ref.attr_mean, ref.attr_std
        pc.donor_x = ref.donor_x[dm[base]]
        nd[j] = int(dm.sum())
        Xq = np.nan_to_num((pc._attr_matrix(d, tgt) - pc.attr_mean) / pc.attr_std, nan=0.0)
        dd = np.sqrt(((Xq[:, None, :] - pc.donor_x[None, :, :]) ** 2).sum(-1))
        dist[j] = float(np.median(np.sort(dd, axis=1)[:, :min(n_d, dd.shape[1])]))
        for s0 in range(0, len(tgt), chunk):
            idx = tgt[s0:s0 + chunk]
            full = pc.predict_full(d, fs, idx)
            tw[idx] = full.astype("float32")
            d7[idx] = dadm_from_mean(full, off, months).astype("float32")
        log(f"[donor_phys] fold {fold}: region {j}: {len(tgt)} locations, {nd[j]} donors, "
            f"median donor distance {dist[j]:.3f}")
    return {"tw": tw, "d7": d7, "n_donors": nd, "median_donor_dist": dist}
