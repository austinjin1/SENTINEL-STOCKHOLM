#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""M6 round 5, development step D2: resolve the two confounds in D1 (development evidence only; pre-pin).

    SENTINEL_GPUS=8 python -B scripts/eval/hydromet_r5_confounds.py --out <dir>

D1 (``hydromet_r5_headroom.py``, record sha256 ``821d2aa5…a72f5``) produced two results that cannot be acted on until
a confound is removed. Each block below is the control that separates the two readings.

**C-1. Is the 7-DADMax composition gain a COMPOSITION gain or a SITE-INFORMATION gain?**
D1 H-D composed ``d7 = trailing7(tw_pred + A)`` with A an oracle per-site, per-calendar-month mean observed diel
amplitude, and improved G1c's 7-DADMax by 14.76 %. But a per-SITE amplitude carries that site's own labels, so the
gain may be nothing more than the site-offset headroom of H-B wearing a different hat. The ladder here separates
them by weakening A, step by step, to things an arm could actually have:

* ``A_const``   — one global constant amplitude (no site, no month). Available to any arm with no information at all.
* ``A_month``   — a global per-calendar-month amplitude, pooled over all sites. Available from the training regions
  alone, so an honest arm CAN have this.
* ``A_region_month`` — per LORO region x month, pooled over the fold's TRAINING sites only (never region k). Also
  honestly available.
* ``A_site_month``  — the D1 oracle: per site x month. NOT available; it reads the scored site's labels.

If ``A_month`` already captures most of the 14.76 %, the mechanism is composition and an arm can have it. If the gain
appears only at ``A_site_month``, the mechanism is site information and R5-B is a restatement of H-B, not a lever.

**C-2. Why is the donor anomaly correlation NEGATIVE, and how much spatial information is really there?**
D1 H-E found the correlation between a scored site's G1c anomaly residual and a nearby training-region donor's
observed anomaly to be negative and strongest at short range (median −0.274 at 50–100 km, −0.041 at 400–800 km). A
negative sign is the expected signature of an UNDER-DISPERSED model: if the error is e = prediction − observation and
the model shrinks anomalies toward the seasonal mean, then e is negative exactly when the day is anomalously warm, so
e correlates negatively with any honest measurement of that day's anomaly. Under that reading the signal is real and
usable, and its sign is a detail. Three controls settle it:

* ``own_anom``     — corr(residual, the scored site's OWN observed anomaly). This is the ceiling: what a perfect
  measurement of the scored site's own anomaly would correlate with the error. A strongly negative value confirms
  under-dispersion and sets the scale the donor correlation should be read against.
* ``shrinkage``    — the regression slope of the observed anomaly on the predicted anomaly. A slope below 1 is
  under-dispersion measured directly, in physical units.
* ``donor_raw``    — corr(the scored site's own observed anomaly, the donor's observed anomaly), by distance. This is
  the RAW spatial coherence of the weather signal and is the actual information a donor channel could carry; it is
  independent of any model's error and so cannot be an artefact of G1c.

``donor_raw`` is the number that decides R5-A: it is the fraction of the scored site's own anomaly that a nearby
gauge can see. The distance profile is reported with the pair count in every bin, because the leave-region-out design
forces donors across a region boundary and therefore far away.

Development cells only, exactly D1's: the 54 manifest-checked seed-0 prediction files and the round-3 pool labels, on
the K2 common cells. No fit, no new split, no England path, no test-role site. Registers nothing (round 5 has no
code-pin entry yet); writes one JSON record atomically and reports its sha256.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time

import numpy as np

MODELS = ["c1_B", "free_head_B", "g1c", "g2c", "g1c_ta", "pc", "pcq", "rtd_fixed", "rtd_published"]
ENDPOINTS = (("temp_c_mean", "tw"), ("temp_c_7dadm", "d7"))
XEW = ("g1c", "pcq")
BAR = 0.09894224
DIST_BINS_KM = [0, 25, 50, 100, 200, 400, 800, 1e9]
MIN_DAYS = 60


def _sha(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _write_atomic(path, obj) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True, default=float))
    os.replace(tmp, path)
    return _sha(path)


def _months(dates) -> np.ndarray:
    d = np.asarray(dates).astype("datetime64[M]")
    return (d.astype(int) % 12) + 1


def _trail7_strict(x: np.ndarray) -> np.ndarray:
    S, T = x.shape
    ok = np.isfinite(x)
    v = np.where(ok, x, 0.0).astype("float64")
    cs = np.concatenate([np.zeros((S, 1)), np.cumsum(v, axis=1)], axis=1)
    cn = np.concatenate([np.zeros((S, 1)), np.cumsum(ok, axis=1)], axis=1)
    out = np.full((S, T), np.nan)
    if T >= 7:
        s, n = cs[:, 7:] - cs[:, :-7], cn[:, 7:] - cn[:, :-7]
        out[:, 6:] = np.where(n == 7, s / 7, np.nan)
    return out


def _site_month_mean(x: np.ndarray, mask: np.ndarray, mon: np.ndarray) -> np.ndarray:
    """Per-site, per-calendar-month masked mean of ``x``, broadcast back over that month's days."""
    out = np.zeros_like(x, dtype="float64")
    for m in range(1, 13):
        cols = mon == m
        w = mask[:, cols].astype("float64")
        n = w.sum(1)
        mu = np.divide(np.where(mask[:, cols], x[:, cols], 0.0).sum(1), n, out=np.zeros_like(n), where=n > 0)
        out[:, cols] = mu[:, None]
    return out


def _anom(x: np.ndarray, mask: np.ndarray, mon: np.ndarray) -> np.ndarray:
    """``x`` minus its per-site, per-calendar-month masked mean (the site-month climatology)."""
    return np.where(mask, x - _site_month_mean(x, mask, mon), 0.0)


def _haversine_km(lat1, lon1, lat2, lon2):
    r1, r2 = np.radians(np.asarray(lat1, "float64")), np.radians(np.asarray(lat2, "float64"))
    d_lat = r2[None, :] - r1[:, None]
    d_lon = np.radians(np.asarray(lon2, "float64"))[None, :] - np.radians(np.asarray(lon1, "float64"))[:, None]
    a = np.sin(d_lat / 2) ** 2 + np.cos(r1)[:, None] * np.cos(r2)[None, :] * np.sin(d_lon / 2) ** 2
    return 6371.0088 * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--donors", type=int, default=25)
    ap.add_argument("--no-gpu", action="store_true")
    a = ap.parse_args()

    t0 = time.time()
    from pathlib import Path

    from sentinel.core import paths

    gpu = None
    if not a.no_gpu:
        from sentinel.core import gpu as GPU
        gpu = GPU.acquire_gpu("m6_r5_confounds", min_free_mb=2000)
        print(f"[r5-d2] GPU {gpu} taken through the lock helper (cap {GPU._CAP})", flush=True)

    r3 = paths.RUNS_ROOT / "hydromet" / "round3"
    man_p = r3 / "gates" / "k2_input_manifest.json"
    man = json.loads(man_p.read_text())
    if not man.get("all_ok") or man.get("n_files") != 54:
        raise SystemExit("the K2 input manifest is not all_ok over 54 files")
    want_sha = {(f["model"], f["fold"]): f["sha256"] for f in man["files"]}
    cfg = json.loads((paths.REPO_ROOT / "configs/hydromet_sota/r3/round3_config.json").read_text())
    folds = list(cfg["loro_dev"]["regions"])

    from sentinel.hydromet_sota.gso_mt import data as VD
    from sentinel.hydromet_sota.r3 import k2 as K
    from sentinel.hydromet_sota.r3 import rtd as RT
    from sentinel.hydromet_sota.r3.loro import fold_sets

    print("[r5-d2] loading the pinned round-3 pool", flush=True)
    r = RT.load_r3_v2()
    daily = r.v2.daily
    lab = {v: daily[:, :, VD.DAILY.index(k)] for v, k in
           (("temp_c_mean", "T_mean"), ("temp_c_7dadm", "T_7dadm"), ("temp_c_max", "T_max"))}
    dates = np.asarray(r.v2.data.dates.values.astype("datetime64[D]"))
    mon = _months(dates)
    loro = r3 / "loro"
    print(f"[r5-d2] pool loaded, {time.time()-t0:.0f}s", flush=True)

    import pandas as pd
    loc = pd.read_parquet(paths.PROCESSED / "hydromet_r3_pool" / "locations.parquet").set_index("site")
    lat_all = loc.reindex(r.sites)["lat"].to_numpy("float64")
    lon_all = loc.reindex(r.sites)["lon"].to_numpy("float64")
    region_all = np.asarray(r.region).astype(str)

    folds_in, per = {}, {}
    for f in folds:
        scored = fold_sets(r, f)[2]
        want = [r.sites[i] for i in scored]
        preds = {}
        for m in MODELS:
            p = loro / m / f / "s0" / "pred_scored.npz"
            if _sha(p) != want_sha[(m, f)]:
                raise SystemExit(f"{m}/{f}: sha256 differs from the K2 input manifest")
            z = np.load(p)
            if list(z["sites"]) != want:
                raise SystemExit(f"{m}/{f}: site order differs from the fold's scored sites")
            preds[m] = {"tw": z["tw"], "d7": z["d7"]}
        obs = {v: lab[v][scored] for v in ("temp_c_mean", "temp_c_7dadm")}
        folds_in[f] = {"obs": obs, "preds": preds}
        per[f] = {"scored": scored, "mask": K.common_masks(obs, preds)}

    var = {}
    for v, _ in ENDPOINTS:
        o = np.concatenate([folds_in[f]["obs"][v][per[f]["mask"][v]].astype("float64") for f in folds])
        var[v] = float(np.var(o))
    n_d7 = sum(int(per[f]["mask"]["temp_c_7dadm"].sum()) for f in folds)
    print(f"[r5-d2] var {var}, d7 cells {n_d7}", flush=True)

    def pred_of(f, m, key):
        if m == "x_ew":
            return np.mean([folds_in[f]["preds"][x][key].astype("float64") for x in XEW], axis=0)
        return folds_in[f]["preds"][m][key].astype("float64")

    rec = {"what": "M6 round-5 development D2: confound controls for D1 (pre-pin; development cells only)",
           "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "d1_record_sha256": "821d2aa5873ca1ce3736f9f4f351ac77595598ffeae4a2ab24fa5fd2bc9a72f5",
           "gpu_index": gpu, "obs_var": var, "n_d7_cells": n_d7, "reference_bar_on_k2_cells": BAR,
           "caveat": ("Oracle ladders are in-sample ceilings on development cells; they estimate no generalisation. "
                      "Nothing here is a claim.")}

    # ---------------------------------------------- C-1: is the composition gain composition, or site information?
    print("\n[r5-d2] C-1: amplitude ladder", flush=True)
    # Build each amplitude level from the fold's TRAINING sites only, except the site-month oracle.
    c1 = {}
    for m in ("g1c", "x_ew"):
        levels = {k: [0.0, 0] for k in ("own_d7", "A_const", "A_month", "A_region_month", "A_site_month")}
        for f in folds:
            sc, mk = per[f]["scored"], per[f]["mask"]["temp_c_7dadm"]
            tr = np.flatnonzero(region_all != f)                     # fold f's training sites: labels it already uses
            amp_tr = lab["temp_c_max"][tr].astype("float64") - lab["temp_c_mean"][tr].astype("float64")
            mtr = np.isfinite(amp_tr)
            amp_sc = lab["temp_c_max"][sc].astype("float64") - lab["temp_c_mean"][sc].astype("float64")
            msc = np.isfinite(amp_sc)

            A = {}
            A["A_const"] = np.full(amp_sc.shape, float(amp_tr[mtr].mean()))
            gm = np.zeros(13)
            for mm in range(1, 13):
                sel = mtr & (mon == mm)[None, :]
                gm[mm] = float(amp_tr[sel].mean()) if sel.any() else float(amp_tr[mtr].mean())
            A["A_month"] = gm[mon][None, :].repeat(len(sc), 0)
            # per region x month, from training sites of that region only
            Arm = np.zeros_like(amp_sc)
            # A scored site's own region is the held-out one, so a region-month amplitude cannot come from its own
            # region. Each scored site is assigned the amplitude of the geographically NEAREST training region,
            # which uses training-region labels only.
            Dtr = _haversine_km(lat_all[sc], lon_all[sc], lat_all[tr], lon_all[tr])
            nearest_reg = np.array([region_all[tr][np.argmin(Dtr[i])] for i in range(len(sc))])
            for rg in sorted(set(nearest_reg)):
                rows = np.flatnonzero(nearest_reg == rg)
                src = tr[region_all[tr] == rg]
                asrc = lab["temp_c_max"][src].astype("float64") - lab["temp_c_mean"][src].astype("float64")
                ms = np.isfinite(asrc)
                for mm in range(1, 13):
                    sel = ms & (mon == mm)[None, :]
                    val = float(asrc[sel].mean()) if sel.any() else gm[mm]
                    Arm[np.ix_(rows, np.flatnonzero(mon == mm))] = val
            A["A_region_month"] = Arm
            A["A_site_month"] = _site_month_mean(amp_sc, msc, mon)

            d7_obs = folds_in[f]["obs"]["temp_c_7dadm"].astype("float64")
            own = pred_of(f, m, "d7")
            tw = pred_of(f, m, "tw")
            comp = {k: _trail7_strict(tw + A[k]) for k in A}
            use = mk.copy()
            for k in comp:
                use &= np.isfinite(comp[k])
            use &= np.isfinite(own)
            levels["own_d7"][0] += float(((own[use] - d7_obs[use]) ** 2).sum())
            levels["own_d7"][1] += int(use.sum())
            for k in A:
                levels[k][0] += float(((comp[k][use] - d7_obs[use]) ** 2).sum())
                levels[k][1] += int(use.sum())
        c1[m] = {k: {"mse_over_var": (s / n) / var["temp_c_7dadm"], "n": n} for k, (s, n) in levels.items()}
        base = c1[m]["own_d7"]["mse_over_var"]
        for k in c1[m]:
            c1[m][k]["gain_vs_own_pct"] = 100.0 * (1 - c1[m][k]["mse_over_var"] / base)
        # how much of the site-month oracle gain is reachable without the scored site's labels
        g_hon = c1[m]["A_region_month"]["gain_vs_own_pct"]
        g_or = c1[m]["A_site_month"]["gain_vs_own_pct"]
        c1[m]["share_of_oracle_gain_honestly_available"] = (g_hon / g_or) if g_or > 1e-12 else None
        print(f"[r5-d2] C-1 {m}: own {base:.6f} | " + " | ".join(
            f"{k} {c1[m][k]['mse_over_var']:.6f} ({c1[m][k]['gain_vs_own_pct']:+.2f}%)"
            for k in ("A_const", "A_month", "A_region_month", "A_site_month")), flush=True)
    c1["reading"] = ("A_const, A_month and A_region_month use only the fold's TRAINING-region labels, so an honest "
                     "arm can have them. A_site_month is the D1 oracle and reads the scored site's own labels. The "
                     "share field is the fraction of the oracle composition gain that is honestly reachable.")
    rec["C_1_amplitude_ladder"] = c1

    # ------------------------------------------------- C-2: the sign and the real size of the spatial information
    print("\n[r5-d2] C-2: under-dispersion and raw spatial coherence", flush=True)
    c2 = {"own_anom": {}, "shrinkage": {}, "donor_raw": {}, "donors_per_site": a.donors, "bins_km": DIST_BINS_KM}
    own_c, slopes = [], []
    raw_bins = {i: [] for i in range(len(DIST_BINS_KM) - 1)}
    res_bins = {i: [] for i in range(len(DIST_BINS_KM) - 1)}
    for f in folds:
        sc, mk = per[f]["scored"], per[f]["mask"]["temp_c_mean"]
        obs_sc = folds_in[f]["obs"]["temp_c_mean"].astype("float64")
        prd = pred_of(f, "g1c", "tw")
        o_an = _anom(obs_sc, mk, mon)                     # the scored site's own observed anomaly
        p_an = _anom(prd, mk, mon)                        # the model's predicted anomaly
        resid = np.where(mk, p_an - o_an, 0.0)            # the anomaly-part residual
        for i in range(len(sc)):
            s = mk[i]
            if s.sum() < MIN_DAYS:
                continue
            x, y = resid[i][s], o_an[i][s]
            if x.std() > 1e-9 and y.std() > 1e-9:
                own_c.append(float(np.corrcoef(x, y)[0, 1]))
            px, oy = p_an[i][s], o_an[i][s]
            if px.std() > 1e-9:
                slopes.append(float(np.polyfit(px, oy, 1)[0]))   # observed anomaly regressed on predicted anomaly

        # raw spatial coherence of the weather signal, scored site vs training-region donors
        cand = np.flatnonzero((region_all != f) & np.isfinite(lat_all) & np.isfinite(lon_all))
        obs_all = lab["temp_c_mean"].astype("float64")
        dmask = np.isfinite(obs_all[cand])
        keep = dmask.sum(1) >= 365
        cand, dmask = cand[keep], dmask[keep]
        danom = _anom(obs_all[cand], dmask, mon)
        D = _haversine_km(lat_all[sc], lon_all[sc], lat_all[cand], lon_all[cand])
        order = np.argsort(D, axis=1)[:, :a.donors]
        for i in range(len(sc)):
            for j in order[i]:
                both = mk[i] & dmask[j]
                if both.sum() < MIN_DAYS:
                    continue
                xo, xd, xr = o_an[i][both], danom[j][both], resid[i][both]
                if xo.std() < 1e-9 or xd.std() < 1e-9:
                    continue
                b = min(max(int(np.digitize(float(D[i, j]), DIST_BINS_KM) - 1), 0), len(DIST_BINS_KM) - 2)
                raw_bins[b].append(float(np.corrcoef(xo, xd)[0, 1]))
                if xr.std() > 1e-9:
                    res_bins[b].append(float(np.corrcoef(xr, xd)[0, 1]))
        print(f"[r5-d2] C-2 {f} done ({time.time()-t0:.0f}s)", flush=True)

    oc = np.array(own_c)
    sl = np.array(slopes)
    c2["own_anom"] = {"n_sites": int(oc.size), "mean_corr": float(oc.mean()), "median_corr": float(np.median(oc)),
                      "q10": float(np.quantile(oc, 0.1)), "q90": float(np.quantile(oc, 0.9))}
    c2["shrinkage"] = {"n_sites": int(sl.size), "median_slope_obs_on_pred": float(np.median(sl)),
                       "mean_slope": float(sl.mean()), "q10": float(np.quantile(sl, 0.1)),
                       "q90": float(np.quantile(sl, 0.9)),
                       "reading": ("The observed anomaly regressed on the predicted anomaly. A median slope ABOVE 1 "
                                   "means the model under-predicts the size of anomalies (under-dispersion), which "
                                   "is what makes the residual correlate negatively with any honest measurement of "
                                   "the day's anomaly.")}
    for b in range(len(DIST_BINS_KM) - 1):
        key = f"{DIST_BINS_KM[b]:.0f}-{DIST_BINS_KM[b+1]:.0f}km"
        rb, sb = np.array(raw_bins[b]), np.array(res_bins[b])
        if rb.size:
            c2["donor_raw"][key] = {"n_pairs": int(rb.size), "mean_corr_obs_vs_donor": float(rb.mean()),
                                    "median_corr_obs_vs_donor": float(np.median(rb)),
                                    "q90_corr_obs_vs_donor": float(np.quantile(rb, 0.9)),
                                    "median_corr_resid_vs_donor": float(np.median(sb)) if sb.size else None,
                                    "median_var_share_explainable": float(np.median(rb) ** 2)}
    allraw = np.array([c for b in raw_bins for c in raw_bins[b]])
    c2["donor_raw_all"] = {"n_pairs": int(allraw.size), "median": float(np.median(allraw)) if allraw.size else None}
    c2["reading"] = ("median_corr_obs_vs_donor is the raw spatial coherence of the day-to-day temperature anomaly "
                     "between a scored site and a training-region donor, independent of any model. Its square is "
                     "the share of the scored site's anomaly variance a single donor could explain. The pair counts "
                     "state how many donor pairs fall in each distance bin: leave-region-out forces donors across a "
                     "region boundary, so the near bins are sparse by construction.")
    rec["C_2_spatial_information"] = c2
    print(f"[r5-d2] C-2 own_anom median {c2['own_anom']['median_corr']:+.3f}, "
          f"shrinkage median slope {c2['shrinkage']['median_slope_obs_on_pred']:.3f}", flush=True)
    for k, v in c2["donor_raw"].items():
        print(f"[r5-d2]   {k}: n={v['n_pairs']} raw corr {v['median_corr_obs_vs_donor']:+.3f} "
              f"(var share {v['median_var_share_explainable']:.3f})", flush=True)

    rec["runtime_s"] = time.time() - t0
    sha = _write_atomic(Path(a.out) / "r5_confounds.json", rec)
    print(f"\n[r5-d2] record {Path(a.out)/'r5_confounds.json'}\n[r5-d2] sha256 {sha}\n[r5-d2] {time.time()-t0:.0f}s",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
