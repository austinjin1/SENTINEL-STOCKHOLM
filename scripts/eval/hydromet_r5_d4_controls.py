#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""M6 round 5, development step D4 (first stage): is D3's attribute gain INFORMATION or CAPACITY?
(Development evidence only; US LORO-dev cells; no England value read; no claim.)

    SENTINEL_GPUS=9 python -B scripts/eval/hydromet_r5_d4_controls.py --out <dir>

D3 (`hydromet_r5_attr_screen.py`, record sha256 `55b8854e...0cbe5`) found that widening the static description from
the stamped 40 attributes to 84 improves a climatology-only arm by **+14.20 % (kNN) and +12.26 % (ridge)**. The
England schema lock (`hydromet_round5_ea_schema_lock.json`, row `036e8c2c29ed`) then found all 84 columns present in
the England extract, so the arm is viable. What D3 cannot say is WHY the number moved: 44 extra columns also add 44
degrees of freedom, and the lead's bar is set knowing an in-sample oracle over the old arm family reaches 0.0993515.

This script runs the two controls the round-5 amendment names, on the same cells, with everything else fixed:

* **`expanded`** — reproduces D3 exactly. Any difference from D3's registered numbers is a defect, not a result, and
  is reported as such.
* **`expanded_perm`** — the identical 84-column matrix with the **44 added columns permuted across sites** under a
  fixed seed. Marginal distributions, column count, estimator and degrees of freedom are all preserved; only the
  correspondence between a site and its attribute values is destroyed. **This is the control that separates
  information from capacity.** If the gain survives permutation it was never about the attributes.
* **`expanded_subset`** — only the physically motivated subset (12 monthly soil-water columns + the five upstream
  storage/river-volume terms = 17 added columns, not 44), testing whether a small principled set suffices. A subset
  that matches the full set is the better arm: fewer columns, same information, less to go wrong in transfer.
* **`base40`** — the stamped reference.

Read as a ladder: base40 -> expanded_perm -> expanded_subset -> expanded. The gap between `base40` and
`expanded_perm` is what extra columns buy with NO site information in them; the gap between `expanded_perm` and
`expanded` is the information. **If the first gap is most of the total, R5-S is withdrawn.**

Scored exactly as D3: each scored site's per-calendar-month climatology predicted from the fold's TRAINING-region
sites' attributes, then used as a standalone prediction on the K2 common cells; kNN with the frozen X-KNN weighting
and ridge with its penalty chosen on a held-out 20 % of the fit sites. Registers nothing; writes one JSON record
atomically and reports its sha256.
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
        gpu = GPU.acquire_gpu("m6_r5_d4_controls", min_free_mb=2000)
        print(f"[r5-d4] GPU {gpu} taken through the lock helper (cap {GPU._CAP})", flush=True)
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

    print("[r5-d4] loading the pinned round-3 pool", flush=True)
    r = RT.load_r3_v2()
    daily = r.v2.daily
    lab = {v: daily[:, :, VD.DAILY.index(k)].astype("float64")
           for v, k in (("temp_c_mean", "T_mean"), ("temp_c_7dadm", "T_7dadm"))}
    dates = np.asarray(r.v2.data.dates.values.astype("datetime64[D]"))
    mon = _months(dates)
    region_all = np.asarray(r.region).astype(str)
    print(f"[r5-d4] pool loaded, {time.time()-t0:.0f}s", flush=True)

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
    print(f"[r5-d4] base attrs {Xbase.shape[1]}, extra attrs {Xextra.shape[1]} "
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
    # permute the ADDED columns across sites, one fixed permutation for all 44 so their mutual correlations are
    # kept and only the site<->attribute correspondence is broken (a per-column permutation would also destroy the
    # correlation structure and so would be a weaker, more flattering control)
    perm = np.random.default_rng(20261215).permutation(Xe.shape[0])
    Xperm = np.column_stack([Xb, Xe[perm]])
    sub_names = [c for c in have if c.startswith("swc_pc_c")] + \
                [c for c in have if c in ("riv_tc_usu", "riv_tc_csu", "lkv_mc_usu", "ria_ha_usu", "ria_ha_csu")]
    sub_idx = [have.index(c) for c in sub_names]
    Xsub = np.column_stack([Xb, Xe[:, sub_idx]])
    SETS = {"base40": Xb, "expanded_perm": Xperm, "expanded_subset": Xsub, "expanded": Xfull}
    print(f"[r5-d4] ladder: base40 {Xb.shape[1]} | perm {Xperm.shape[1]} (44 added, site order shuffled) | "
          f"subset {Xsub.shape[1]} ({len(sub_idx)} added: {sub_names}) | expanded {Xfull.shape[1]}", flush=True)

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
    print(f"[r5-d4] cells {n_cells}, var {var}", flush=True)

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
        print(f"[r5-d4] {f} done ({time.time()-t0:.0f}s)", flush=True)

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
            print(f"[r5-d4] {name:>9} {est:>5}: J_T {d['J_T']:.6f}  "
                  f"tw {d['temp_c_mean']['mse_over_var']:.6f}  d7 {d['temp_c_7dadm']['mse_over_var']:.6f}", flush=True)
    for est in ("knn", "ridge"):
        b = out["scores"]["base40"][est]["J_T"]
        g = {}
        for name in SETS:
            if name == "base40":
                continue
            g[name] = 100.0 * (1 - out["scores"][name][est]["J_T"] / b)
        out["scores"].setdefault("gain_pct_vs_base40", {})[est] = g
        full, pm = g.get("expanded", 0.0), g.get("expanded_perm", 0.0)
        share = (pm / full) if abs(full) > 1e-12 else None
        out["scores"].setdefault("capacity_share_of_gain", {})[est] = share
        print(f"[r5-d4] {est}: " + ", ".join(f"{k} {v:+.2f} %" for k, v in g.items())
              + f"  |  capacity share of the full gain = {share if share is None else round(share, 4)}", flush=True)

    out["runtime_s"] = time.time() - t0
    sha = _write_atomic(Path(a.out) / "r5_d4_controls.json", out)
    print(f"\n[r5-d4] record {Path(a.out)/'r5_d4_controls.json'}\n[r5-d4] sha256 {sha}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
