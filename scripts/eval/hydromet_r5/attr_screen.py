#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""M6 round 5, development step D3: does a WIDER static description predict the site term better?
(Development evidence only; pre-pin; US LORO-dev cells; no England path, no test-role site, no claim.)

    SENTINEL_GPUS=7 python -B scripts/eval/hydromet_r5_attr_screen.py --out <dir>

**The question.** D1 established that 77–82 % of every arm's error is a per-site offset plus that site's seasonal
cycle (H-B: removing the per-site mean error alone takes G1c from 0.103196 to 0.057312), that an in-sample oracle
recombination of all nine round-4 arms cannot clear the bar (H-C, 0.0993515 against 0.09894224), and that X-KNN — a
donor-climatology lookup with no fitted model — beat all nine arms. D2 withdrew the two other candidate mechanisms.
What is left is the hypothesis that the 40-attribute static description, not the estimator, is the binding
constraint.

**The test, which needs no arm and no air2stream calibration.** Predict each scored site's own site-month
temperature climatology from the TRAINING-region sites' attributes, and use that prediction as a standalone
"climatology-only" arm scored on the K2 common cells. Run it twice: once on the stamped 40 attributes, once on an
expanded subset of the SAME global RiverATLAS product. The difference is a direct measurement of how much site
information the extra columns carry, in the units the gate uses.

* Target: the scored site's observed per-calendar-month mean of ``temp_c_mean`` and of ``temp_c_7dadm``.
* Predictors: standardised static attributes, standardisation fitted on the fold's training sites ONLY.
* Estimators (both, so the result is not an artefact of one): attribute-space kNN with w = 1/(d + 0.1), matching the
  frozen X-KNN weighting; and ridge regression, solved in closed form on the GPU.
* Scored exactly as the arms are: pooled MSE / Var on the K2 common cells, per endpoint, and J_T as their mean.

**Leakage control.** For fold k the donor/fit set is every pool site OUTSIDE region k with enough observations —
sites whose labels fold k already trains on. A scored site's own labels never enter its own prediction. The
standardisation, the kNN donor pool and the ridge fit all use training-region sites only. This is asserted in code,
not merely intended: the script refuses if any fit site lies in the held-out region.

**Interpretation and its limits, stated before the numbers.** A climatology-only arm is deliberately weak — it has no
day-to-day term at all, so it cannot beat the real arms and is not meant to. The comparison that matters is
40-attribute against expanded-attribute WITHIN this arm, where everything else is held fixed. A material gain says
the extra columns carry site information that the stamped schema omits, which is the precondition for R5-S; no gain
says R5-S is dead and the round should not be run on it.

**This arm is US-only by construction and earns nothing.** The expanded columns' availability in the England extract
is unverified (that file lies under the ``ea_wq_sonde`` prefix M6 code may not read, and this script does not read
it). Registers nothing; writes one JSON record atomically and reports its sha256.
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
MIN_OBS = 365          # a fit site must have at least this many daily means, as the frozen donor rule requires
N_D = 10               # frozen X-KNN donor count
RIDGE_LAMBDAS = [1.0, 10.0, 100.0, 1000.0]

# Expanded set: additional RiverATLAS columns, chosen for the physical reasons in the round-5 amendment draft §3.
# Monthly soil water (subsurface contribution), monthly air-temperature climatology (seasonal shape), upstream
# storage (thermal inertia), modelled flow-regime range, inundation, glacier and wetland fraction.
EXTRA = (["swc_pc_c%02d" % m for m in range(1, 13)]
         + ["tmp_dc_c%02d" % m for m in range(1, 13)]
         + ["riv_tc_usu", "riv_tc_csu", "lkv_mc_usu", "ria_ha_usu", "ria_ha_csu",
            "dis_m3_pmn", "dis_m3_pmx", "DIST_UP_KM", "DIST_DN_KM",
            "inu_pc_umn", "inu_pc_umx", "inu_pc_ult",
            "gla_pc_use", "wet_pc_ug2", "swc_pc_uyr", "cly_pc_cav", "slt_pc_uav", "soc_th_cav",
            "ele_mt_cmn", "ele_mt_cmx"])
# All 44 names are present in the RiverATLAS extract and none duplicates a stamped 40-schema attribute (checked).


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


def _month_means(y: np.ndarray, mask: np.ndarray, mon: np.ndarray):
    """(S, 12) per-site per-calendar-month masked mean of ``y``, and (S, 12) bool of which are defined."""
    S = y.shape[0]
    out = np.full((S, 12), np.nan)
    for m in range(1, 13):
        cols = mon == m
        w = mask[:, cols].astype("float64")
        n = w.sum(1)
        mu = np.divide(np.where(mask[:, cols], y[:, cols], 0.0).sum(1), n, out=np.zeros_like(n), where=n > 0)
        out[:, m - 1] = np.where(n > 0, mu, np.nan)
    return out, np.isfinite(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-gpu", action="store_true")
    a = ap.parse_args()

    t0 = time.time()
    from pathlib import Path

    import pandas as pd

    from sentinel.core import paths

    gpu = None
    if not a.no_gpu:
        from sentinel.core import gpu as GPU
        gpu = GPU.acquire_gpu("m6_r5_attr_screen", min_free_mb=2000)
        print(f"[r5-d3] GPU {gpu} taken through the lock helper (cap {GPU._CAP})", flush=True)
    import torch
    dev = "cuda:0" if gpu is not None else "cpu"

    r3 = paths.RUNS_ROOT / "hydromet" / "round3"
    man_p = r3 / "gates" / "k2_input_manifest.json"
    man = json.loads(man_p.read_text())
    if not man.get("all_ok") or man.get("n_files") != 54:
        raise SystemExit("the K2 input manifest is not all_ok over 54 files")
    want_sha = {(f["model"], f["fold"]): f["sha256"] for f in man["files"]}
    cfg = json.loads((paths.REPO_ROOT / "configs/hydromet_sota/r3/round3_config.json").read_text())
    folds = list(cfg["loro_dev"]["regions"])
    base_cols = list(cfg["schema"]["static"])

    from sentinel.hydromet_sota.gso_mt import data as VD
    from sentinel.hydromet_sota.r3 import k2 as K
    from sentinel.hydromet_sota.r3 import rtd as RT
    from sentinel.hydromet_sota.r3.loro import fold_sets

    print("[r5-d3] loading the pinned round-3 pool", flush=True)
    r = RT.load_r3_v2()
    daily = r.v2.daily
    lab = {v: daily[:, :, VD.DAILY.index(k)].astype("float64")
           for v, k in (("temp_c_mean", "T_mean"), ("temp_c_7dadm", "T_7dadm"))}
    dates = np.asarray(r.v2.data.dates.values.astype("datetime64[D]"))
    mon = _months(dates)
    region_all = np.asarray(r.region).astype(str)
    print(f"[r5-d3] pool loaded, {time.time()-t0:.0f}s", flush=True)

    # ---- the two attribute matrices, both from the SAME global RiverATLAS product -------------------------------
    atlas = pd.read_parquet(paths.PROCESSED / "hydromet_sota" / "riveratlas_us_sites.parquet")
    key = "site_key" if "site_key" in atlas.columns else atlas.columns[0]
    atlas = atlas.drop_duplicates(key).set_index(key)
    have = [c for c in EXTRA if c in atlas.columns]
    missing_extra = [c for c in EXTRA if c not in atlas.columns]
    # the pool's own 40-attribute table is the authoritative base set (it is what the arms read)
    base_df = r.v2.data.static if hasattr(r.v2.data, "static") else None
    Xbase = np.column_stack([np.asarray(r.static[c], "float64") if c in r.static.columns else
                             np.full(len(r.sites), np.nan) for c in base_cols])
    # Join the extra columns onto the pool's sites. The pool names USGS gauges by their bare number ("01410784")
    # while the RiverATLAS extract uses the site-registry key ("USGS-01410784"), so the bare key is tried first and
    # the USGS- forms as fallbacks. Verified to resolve 5,313 of 5,313 kept pool sites.
    ak = set(atlas.index.astype(str))

    def _resolve(s: str):
        for c in (s, "USGS-" + s, "USGS-0" + s):
            if c in ak:
                return c
        return None

    pool_keys = [str(s) for s in r.sites]
    mapped = [_resolve(s) for s in pool_keys]
    inter = sum(1 for m in mapped if m is not None)
    if inter < len(pool_keys):
        raise SystemExit(f"the RiverATLAS table joins only {inter} of {len(pool_keys)} pool sites on '{key}'; "
                         "resolve the key before running this screen (a partial join would silently bias the "
                         "expanded set toward the sites that happen to match)")
    Xextra = atlas.reindex(pd.Index(mapped))[have].to_numpy("float64")
    print(f"[r5-d3] base attrs {Xbase.shape[1]}, extra attrs {Xextra.shape[1]} "
          f"({len(missing_extra)} of {len(EXTRA)} requested names absent), joined {inter}/{len(pool_keys)} sites",
          flush=True)
    nan_share = {have[j]: float(np.isnan(Xextra[:, j]).mean()) for j in range(len(have))}

    # log1p the heavy-tailed columns, as the frozen parameter network does, then standardise per fold
    def prep(X):
        Z = X.copy()
        for j in range(Z.shape[1]):
            col = Z[:, j]
            ok = np.isfinite(col)
            if ok.any() and np.nanmin(col) >= 0 and np.nanmax(col) > 1e3:
                Z[:, j] = np.log1p(np.clip(col, 0, None))
        return Z

    Xb, Xe = prep(Xbase), prep(Xextra)
    Xfull = np.column_stack([Xb, Xe])
    SETS = {"base40": Xb, "expanded": Xfull}

    # ---- per-fold K2 masks and the pooled denominators ----------------------------------------------------------
    folds_in, per = {}, {}
    for f in folds:
        scored = fold_sets(r, f)[2]
        want = [r.sites[i] for i in scored]
        preds = {}
        for m in MODELS:
            p = r3 / "loro" / m / f / "s0" / "pred_scored.npz"
            if _sha(p) != want_sha[(m, f)]:
                raise SystemExit(f"{m}/{f}: sha256 differs from the K2 input manifest")
            z = np.load(p)
            if list(z["sites"]) != want:
                raise SystemExit(f"{m}/{f}: site order differs from the fold's scored sites")
            preds[m] = {"tw": z["tw"], "d7": z["d7"]}
        obs = {v: lab[v][scored] for v in ("temp_c_mean", "temp_c_7dadm")}
        folds_in[f] = {"obs": obs}
        per[f] = {"scored": scored, "mask": K.common_masks(obs, preds)}
    var, n_cells = {}, {}
    for v, _ in ENDPOINTS:
        o = np.concatenate([folds_in[f]["obs"][v][per[f]["mask"][v]] for f in folds])
        var[v], n_cells[v] = float(np.var(o)), int(o.size)
    print(f"[r5-d3] cells {n_cells}, var {var}", flush=True)

    # ---- the screen ---------------------------------------------------------------------------------------------
    results = {name: {est: {v: [0.0, 0] for v, _ in ENDPOINTS} for est in ("knn", "ridge")} for name in SETS}
    chosen_lambda: dict = {}
    per_fold = {}
    for f in folds:
        sc = per[f]["scored"]
        fit = np.flatnonzero(region_all != f)
        if (region_all[fit] == f).any():
            raise SystemExit(f"fold {f}: a fit site lies in the held-out region")
        nobs = np.isfinite(lab["temp_c_mean"][fit]).sum(1)
        fit = fit[nobs >= MIN_OBS]
        per_fold[f] = {"n_scored": int(len(sc)), "n_fit": int(len(fit))}
        # targets: per-site per-month climatology, from each group's OWN observations
        tgt_fit, tgt_sc = {}, {}
        for v, _ in ENDPOINTS:
            yf = lab[v][fit]
            tgt_fit[v] = _month_means(yf, np.isfinite(yf), mon)
            ys = lab[v][sc]
            tgt_sc[v] = _month_means(ys, np.isfinite(ys), mon)

        for name, X in SETS.items():
            Zf, Zs = X[fit], X[sc]
            mu = np.nanmean(Zf, 0)
            sd = np.nanstd(Zf, 0)
            sd = np.where(sd > 1e-9, sd, 1.0)
            Af = np.nan_to_num((Zf - mu) / sd, nan=0.0)
            As = np.nan_to_num((Zs - mu) / sd, nan=0.0)
            tf = torch.as_tensor(Af, dtype=torch.float64, device=dev)
            ts = torch.as_tensor(As, dtype=torch.float64, device=dev)
            D = torch.cdist(ts, tf)                                    # (n_scored, n_fit)
            knn_d, knn_i = torch.topk(D, k=min(N_D, tf.shape[0]), largest=False)
            w = 1.0 / (knn_d + 0.1)
            w = (w / w.sum(1, keepdim=True)).cpu().numpy()
            ii = knn_i.cpu().numpy()

            for v, key in ENDPOINTS:
                Yf, Mf = tgt_fit[v]
                Ys, Ms = tgt_sc[v]
                # kNN: weighted mean over donors that have that month defined
                Yk = np.zeros((len(sc), 12))
                for mth in range(12):
                    vals = np.where(Mf[ii, mth], np.nan_to_num(Yf[ii, mth]), 0.0)
                    ww = np.where(Mf[ii, mth], w, 0.0)
                    s = ww.sum(1)
                    Yk[:, mth] = np.divide((vals * ww).sum(1), s, out=np.full(len(sc), np.nan), where=s > 0)
                # Ridge, one solve per calendar month. The penalty is chosen on a held-out 20 % of the FIT sites
                # (seeded, split once per fold so every month and both attribute sets see the same split), never on
                # the scored sites and never on the training residual — an in-sample choice would always return the
                # smallest penalty and so would not be a ridge at all.
                # The systems are (p+1) x (p+1) with p <= 84, so they are solved on the CPU in float64: cuSOLVER
                # cannot reliably initialise its handle while the host's cards are loaded by other workstreams.
                Yr = np.zeros((len(sc), 12))
                As1 = np.column_stack([As, np.ones(len(sc))])
                for mth in range(12):
                    ok = np.flatnonzero(Mf[:, mth])
                    if ok.size < 50:
                        Yr[:, mth] = Yf[ok, mth].mean() if ok.size else np.nan
                        continue
                    rs = np.random.default_rng(1000 + mth).permutation(ok.size)
                    ncut = max(1, int(round(0.2 * ok.size)))
                    hold, tr_ = ok[rs[:ncut]], ok[rs[ncut:]]
                    A1 = np.column_stack([Af[tr_], np.ones(tr_.size)])
                    y1 = Yf[tr_, mth]
                    G1 = A1.T @ A1
                    r1 = A1.T @ y1
                    Ah = np.column_stack([Af[hold], np.ones(hold.size)])
                    yh = Yf[hold, mth]
                    best, blam = None, RIDGE_LAMBDAS[0]
                    for lam in RIDGE_LAMBDAS:
                        beta = np.linalg.solve(G1 + lam * np.eye(G1.shape[0]), r1)
                        e = float(((Ah @ beta - yh) ** 2).mean())
                        if best is None or e < best:
                            best, blam = e, lam
                    Aall = np.column_stack([Af[ok], np.ones(ok.size)])
                    yall = Yf[ok, mth]
                    beta = np.linalg.solve(Aall.T @ Aall + blam * np.eye(Aall.shape[1]), Aall.T @ yall)
                    Yr[:, mth] = As1 @ beta
                    chosen_lambda.setdefault(name, []).append(blam)

                mk = per[f]["mask"][v]
                obs = folds_in[f]["obs"][v]
                for est, Yp in (("knn", Yk), ("ridge", Yr)):
                    pred = Yp[:, mon - 1]                              # broadcast the month value to every day
                    use = mk & np.isfinite(pred)
                    results[name][est][v][0] += float(((pred[use] - obs[use]) ** 2).sum())
                    results[name][est][v][1] += int(use.sum())
            del tf, ts, D
            if dev != "cpu":
                torch.cuda.empty_cache()
        print(f"[r5-d3] {f} done ({time.time()-t0:.0f}s)", flush=True)

    out = {"what": "M6 round-5 development D3: does a wider static description predict the site term better? "
                   "(pre-pin; US LORO-dev development cells; climatology-only arm; no claim)",
           "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "gpu_index": gpu, "n_cells": n_cells, "obs_var": var, "per_fold": per_fold,
           "n_base_attrs": int(Xb.shape[1]), "n_extra_attrs": int(Xe.shape[1]),
           "extra_names_used": have, "extra_names_absent": missing_extra, "extra_nan_share": nan_share,
           "ridge_lambda_counts": {k: {str(l): int(sum(1 for x in v if x == l)) for l in RIDGE_LAMBDAS}
                                   for k, v in chosen_lambda.items()},
           "caveat": ("A climatology-only arm has no day-to-day term and is not comparable with the real arms. The "
                      "only comparison intended is base40 against expanded WITHIN this arm, everything else fixed. "
                      "The ridge penalty is chosen on a held-out 20 % of each fold's FIT sites, never on "
                      "the scored cells. US-only; the England availability of the extra columns is unverified "
                      "and no England path was read. Nothing here is a claim."),
           "scores": {}}
    for name in SETS:
        out["scores"][name] = {}
        for est in ("knn", "ridge"):
            d = {}
            for v, _ in ENDPOINTS:
                s, n = results[name][est][v]
                d[v] = {"mse_over_var": (s / n) / var[v], "n": n}
            d["J_T"] = float(np.mean([d[v]["mse_over_var"] for v, _ in ENDPOINTS]))
            out["scores"][name][est] = d
            print(f"[r5-d3] {name:>9} {est:>5}: J_T {d['J_T']:.6f}  "
                  f"tw {d['temp_c_mean']['mse_over_var']:.6f}  d7 {d['temp_c_7dadm']['mse_over_var']:.6f}", flush=True)
    for est in ("knn", "ridge"):
        b = out["scores"]["base40"][est]["J_T"]
        e = out["scores"]["expanded"][est]["J_T"]
        out["scores"].setdefault("gain_pct", {})[est] = 100.0 * (1 - e / b)
        print(f"[r5-d3] {est}: expanded vs base40 -> {100*(1-e/b):+.2f} %", flush=True)

    out["runtime_s"] = time.time() - t0
    sha = _write_atomic(Path(a.out) / "r5_attr_screen.json", out)
    print(f"\n[r5-d3] record {Path(a.out)/'r5_attr_screen.json'}\n[r5-d3] sha256 {sha}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
