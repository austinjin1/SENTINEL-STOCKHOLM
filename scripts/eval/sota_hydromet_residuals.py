#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Shared-residual diagnostic on the M6 inner rows (reading rule: ``docs/preregistration/hydromet_sota_residual_diagnostic.md``,
sha256 recorded in every output; written and locked before this script existed).

    python -B scripts/eval/sota_hydromet_residuals.py --stage predict    # cache one residual array per model (CPU)
    python -B scripts/eval/sota_hydromet_residuals.py --stage analyse    # S, K, R2_cv and the verdict per endpoint

Three unrelated families (v1 EA-LSTM seeds, the frozen forcing-GBM bag, the frozen physics members), 256 reference
inner sites x train block, the 4 primary endpoints read separately. No fit, no GPU, no validation or test row, no
England row, no arch-v2 artefact. The diagnostic licenses nothing: it is not a result about model skill, so it writes
no registry row, and G-DO stays closed whatever it returns.

The three statistics (S, K, R2_cv) are invariant to a per-endpoint linear rescaling of the residuals, so predictions
are compared in their original units; no target scaler enters the verdict.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

RULE_FILE = "docs/preregistration/hydromet_sota_residual_diagnostic.md"
ADDENDUM_FILE = "docs/preregistration/hydromet_sota_residual_diagnostic_addendum_01.md"
PRIMARY = ("temp_c_mean", "temp_c_7dadm", "do_mgl_mean", "do_mgl_min")
MIN_DAYS, MIN_GROUPS = 60, 15                      # rule §4 and §7
S_MIN, K_MIN, R2_MIN = 0.50, 0.50, 0.20            # rule §6, "shared and structured"
K_LOW, R2_LOW = 0.33, 0.10                         # rule §6, "idiosyncratic / no headroom"

# One column per covariate declared in rule §5; substitutions are declared in the output, never widened afterwards.
COVARIATES = {"area_log10": ("wsareasqkm", "log10"), "baseflow_index": ("bfiws", None),
              "dam_storage_log1p": ("damnidstorws", "log1p"), "snow_proxy_tmin": ("tmin9120ws", None),
              "urban_effluent_proxy": ("pctimp2019ws", None), "canopy_forest_pct": ("@forest", None),
              "elevation_m": ("elev_m", None), "mean_annual_air_temp": ("tmean9120ws", None)}
COV_NOTE = ("snow fraction and effluent fraction have no US layer in the pinned pool: tmin9120ws and pctimp2019ws "
            "stand in for them, and canopy is the sum of the three 2019 forest classes. One column per declared "
            "covariate, fixed before the computation; no covariate was added after seeing a number.")


def _rule_sha() -> dict:
    from sentinel.core import paths
    from sentinel.core.registry import file_sha256

    p = paths.REPO_ROOT / RULE_FILE
    if not p.is_file():
        raise SystemExit(f"{RULE_FILE} is missing: the reading rule must exist before any number of this diagnostic")
    st = p.stat()
    return {"file": RULE_FILE, "sha256": file_sha256(p), "mtime": time.strftime("%Y-%m-%d %H:%M:%S %Z",
                                                                                time.localtime(st.st_mtime))}


def _addendum_sha() -> dict:
    """Addendum 01 names the eight covariate columns and fixes the wording each verdict route gets."""
    from sentinel.core import paths
    from sentinel.core.registry import file_sha256

    p = paths.REPO_ROOT / ADDENDUM_FILE
    if not p.is_file():
        raise SystemExit(f"{ADDENDUM_FILE} is missing: the covariate addendum must exist before the verdict is computed")
    st = p.stat()
    return {"file": ADDENDUM_FILE, "sha256": file_sha256(p),
            "mtime": time.strftime("%Y-%m-%d %H:%M:%S %Z", time.localtime(st.st_mtime))}


def _inner_cell(log=print):
    """Reference inner cell: the 256 inner sites x train block, from the lever loader with every option off."""
    from sentinel.hydromet_sota.data import load_lever_train

    data, fit_idx, inner_idx, _w, _aux, info = load_lever_train(log=log)
    si = np.asarray(inner_idx, int)
    ti = np.flatnonzero(data.block_mask("train"))
    log(f"[resid] inner cell: {len(si)} sites x {len(ti)} days (train block); fit sites {len(fit_idx)}")
    return data, si, ti, info


def cmd_predict(a) -> int:
    from sentinel.hydromet_sota import runner as SR
    from sentinel.models.hydromet import runner as HR
    from sentinel.models.hydromet.baselines import BaselineBase
    from sentinel.models.hydromet.data import FORCING_VARS
    from sentinel.models.hydromet.features import FeatureSet
    from sentinel.models.hydromet.lstm import HydroMetEALSTM
    from sentinel.core import paths

    HR.env_threads(6)
    od = SR.run_dir(a.out)
    (od / "cache").mkdir(parents=True, exist_ok=True)
    H = paths.RUNS_ROOT / "hydromet"
    jobs = []
    for k in range(3):
        jobs.append(("F1_neural", f"ealstm_ws_v1_s{k}", "lstm", H / f"ealstm_ws_v1_s{k}" / f"g0_s{k}" / "ealstm_ws_best.pt"))
        jobs.append(("F2_gbm", f"forcing_gbm_ws_bag_s{k}", "gbm", H / f"gbmwsbag_v1_s{k}" / "models" / f"forcing_gbm_ws_bag_s{k}.pkl"))
    for nm in ("air2stream_regional_ws", "dosat_ratio[air2stream_regional]_ws"):
        jobs.append(("F3_physics", nm, "phys", H / "basews_v1" / "models" / f"{nm}.pkl"))
    if a.models:
        want = set(a.models.split(","))
        jobs = [j for j in jobs if j[1] in want]
    todo = [j for j in jobs if not (od / "cache" / f"{j[1]}.npz").exists()]
    print(f"[resid] {len(jobs)} models, {len(todo)} to predict")
    if not todo:
        return 0
    data, si, ti, info = _inner_cell()
    obs = np.stack([data.y[si][:, ti, data.vi(v)] for v in PRIMARY], axis=-1).astype("float32")
    groups = np.asarray(data.basin_group)[si]
    np.savez_compressed(od / "cache" / "_cell.npz", obs=obs, sites=np.asarray(data.sites, object)[si],
                        dates=np.asarray(data.dates)[ti].astype("datetime64[D]"), groups=groups.astype(str),
                        targets=np.array(PRIMARY), approved=_approved(data, si, ti))
    fs = fsp = dphys = None
    for fam, name, kind, path in todo:
        t0 = time.time()
        if not Path(path).exists():
            print(f"[resid] MISSING {name}: {path}")
            continue
        if kind == "lstm":
            pred = HydroMetEALSTM.load(path).predict(data, si, ti, device="cpu")
        else:
            if kind == "gbm":
                fs = fs if fs is not None else FeatureSet.build(data, lag=0)
                pred = BaselineBase.load(path).predict(data, fs, si, ti)
            else:
                if dphys is None:
                    import copy as _c

                    dphys = _c.copy(data)
                    dphys.forc = data.forc[:, :, len(FORCING_VARS):]
                    fsp = FeatureSet.build(dphys, lag=0)
                pred = BaselineBase.load(path).predict(dphys, fsp, si, ti)
        arr = np.full(obs.shape, np.nan, dtype="float32")
        have = []
        for j, v in enumerate(PRIMARY):
            if v in pred:
                arr[:, :, j] = np.asarray(pred[v], dtype="float32")
                have.append(v)
        np.savez_compressed(od / "cache" / f"{name}.npz", pred=arr, family=fam, name=name, targets=np.array(have))
        print(f"[resid] {name}: {have} in {(time.time() - t0) / 60:.1f} min")
    return 0


def _approved(data, si, ti) -> np.ndarray:
    """Approved-observation mask per endpoint, from the same call the evaluation code uses
    (``evaluate.common_mask`` -> ``data.target_mask(v, block, site_idx, approved_only=True)``)."""
    si, ti = np.asarray(si, int), np.asarray(ti, int)
    out = np.zeros((len(si), len(ti), len(PRIMARY)), dtype=bool)
    for j, v in enumerate(PRIMARY):
        out[:, :, j] = data.target_mask(v, "train", si, approved_only=True)[si][:, ti]
    return out


def _components(c, site_id, month):
    """Exact nested decomposition of Var[c] into between-site, seasonal and day-scale parts (cell-weighted)."""
    df = pd.DataFrame({"c": c, "s": site_id, "m": month})
    ms = df.groupby("s")["c"].transform("mean")
    msm = df.groupby(["s", "m"])["c"].transform("mean")
    mu = df["c"].mean()
    between, seasonal, day = (ms - mu).to_numpy(), (msm - ms).to_numpy(), (df["c"] - msm).to_numpy()
    tot = float(np.var(c))
    parts = {k: float(np.mean(x ** 2)) for k, x in (("between_site", between), ("seasonal", seasonal), ("day_scale", day))}
    frac = {k: (v / tot if tot > 0 else np.nan) for k, v in parts.items()}
    return tot, parts, frac


def _r2_cv(y, X, groups) -> tuple:
    """Leave-one-basin-group-out OLS R^2 on held-out sites (and the in-sample R^2, which decides nothing)."""
    y = np.asarray(y, float)
    X = np.asarray(X, float)
    keep = np.isfinite(y) & np.isfinite(X).all(axis=1)
    y, X, g = y[keep], X[keep], np.asarray(groups)[keep]
    if len(y) < 20 or len(set(g)) < 3:
        return np.nan, np.nan, int(len(y))
    X = (X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1.0)
    A = np.column_stack([np.ones(len(y)), X])
    pred = np.full(len(y), np.nan)
    for gg in sorted(set(g)):
        tr, te = g != gg, g == gg
        if tr.sum() <= A.shape[1]:
            continue
        beta, *_ = np.linalg.lstsq(A[tr], y[tr], rcond=None)
        pred[te] = A[te] @ beta
    ok = np.isfinite(pred)
    sse = float(np.sum((y[ok] - pred[ok]) ** 2))
    sst = float(np.sum((y[ok] - y[ok].mean()) ** 2))
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    ins = 1.0 - float(np.sum((y - A @ beta) ** 2)) / float(np.sum((y - y.mean()) ** 2))
    return (1.0 - sse / sst if sst > 0 else np.nan), ins, int(ok.sum())


def _stats(res: dict, keep_cells, site_id, month, cov, groups_site, site_order):
    """S, the component fractions and R2_cv for one endpoint on the already-masked cells."""
    fam_r = {f: r[keep_cells] for f, r in res.items()}
    c = np.mean(np.stack(list(fam_r.values())), axis=0)
    S = float(np.var(c) / np.mean([np.var(r) for r in fam_r.values()]))
    tot, parts, frac = _components(c, site_id, month)
    K = float(frac["between_site"] + frac["seasonal"])
    site_mean = pd.Series(c).groupby(pd.Series(site_id)).mean()
    y = site_mean.reindex(site_order).to_numpy()
    r2cv, r2in, n_used = _r2_cv(y, cov, groups_site)
    return {"S": S, "K": K, "frac": frac, "var_common": tot,
            "var_family_mean": float(np.mean([np.var(r) for r in fam_r.values()])),
            "R2_cv": r2cv, "R2_in_sample": r2in, "n_sites_in_regression": n_used}, c


REPORTED = {   # addendum 01 §3: the route decides the wording, read from the file and not from memory
    ("shared_and_structured", "thresholds_met"):
        "shared and structured (found despite a proxy for snow fraction and half of urban/effluent: reading strengthened)",
    ("idiosyncratic_no_headroom", "S_below_min"):
        "idiosyncratic: the surviving error is not shared across families; the covariates play no part in this verdict",
    ("idiosyncratic_no_headroom", "K_and_R2_low"):
        "NO HEADROOM DETECTABLE WITH THE COVARIATES AVAILABLE (R2_cv route; never report as 'no headroom')",
    ("indeterminate", "none"): "indeterminate; not resolved by trying other covariates",
}


def verdict(S, K, r2) -> tuple:
    """(label, route). The route is recorded because addendum 01 §3 makes the reading depend on it: a no-headroom
    verdict reached through R2_cv is reported as 'no headroom detectable with the covariates available'."""
    fin = all(np.isfinite(x) for x in (S, K, r2))
    if fin and S >= S_MIN and K >= K_MIN and r2 >= R2_MIN:
        return "shared_and_structured", "thresholds_met"
    if np.isfinite(S) and S < S_MIN:
        return "idiosyncratic_no_headroom", "S_below_min"
    if np.isfinite(K) and np.isfinite(r2) and K < K_LOW and r2 < R2_LOW:
        return "idiosyncratic_no_headroom", "K_and_R2_low"
    return "indeterminate", "none"


def cmd_analyse(a) -> int:
    from sentinel.hydromet_sota import runner as SR

    od = SR.run_dir(a.out)
    cd = od / "cache"
    cell = np.load(cd / "_cell.npz", allow_pickle=True)
    obs, approved = cell["obs"], cell["approved"]
    sites, dates, groups = cell["sites"], cell["dates"], cell["groups"]
    month = pd.DatetimeIndex(dates).month.to_numpy()
    fams: dict = {}
    for f in sorted(cd.glob("*.npz")):
        if f.name == "_cell.npz":
            continue
        z = np.load(f, allow_pickle=True)
        fams.setdefault(str(z["family"]), {})[str(z["name"])] = z["pred"]
    print("[resid] families: " + "; ".join(f"{k}: {sorted(v)}" for k, v in fams.items()))
    cov_cols, missing = {}, []
    stat = _static_table(sites)
    for nm, (col, tr) in COVARIATES.items():
        x = _forest(stat) if col == "@forest" else (stat[col].to_numpy(float) if col in stat else None)
        if x is None:
            missing.append(col)
            continue
        cov_cols[nm] = np.log10(np.maximum(x, 1e-6)) if tr == "log10" else (np.log1p(np.maximum(x, 0)) if tr == "log1p" else x)
    cov = np.column_stack([cov_cols[k] for k in sorted(cov_cols)]) if cov_cols else np.zeros((len(sites), 0))
    rows, details = [], {}
    for j, v in enumerate(PRIMARY):
        fam_pred = {}
        for fam, members in fams.items():
            got = [p[:, :, j] for p in members.values() if np.isfinite(p[:, :, j]).any()]
            if got:
                fam_pred[fam] = np.mean(np.stack(got), axis=0)
        ok = approved[:, :, j].copy()
        for p in fam_pred.values():
            ok &= np.isfinite(p)
        n_days = ok.sum(axis=1)
        site_ok = n_days >= MIN_DAYS
        ok &= site_ok[:, None]
        n_groups = len(set(groups[site_ok]))
        base = {"endpoint": v, "n_families": len(fam_pred), "families": ",".join(sorted(fam_pred)),
                "n_sites": int(site_ok.sum()), "n_groups": n_groups, "n_cells": int(ok.sum())}
        if len(fam_pred) < 3 or n_groups < MIN_GROUPS:
            rows.append({**base, "verdict": "not_computable", "verdict_route": "n/a",
                         "reported_wording": "not computable; reported as such, not as a verdict",
                         "why": f"{len(fam_pred)} families, {n_groups} groups (rule §7)"})
            continue
        res = {f: (p - obs[:, :, j]) for f, p in fam_pred.items()}
        si_idx = np.repeat(np.arange(len(sites)), ok.shape[1]).reshape(ok.shape)[ok]
        mo = np.tile(month, (len(sites), 1))[ok]
        order = [i for i in range(len(sites)) if site_ok[i]]
        st, c = _stats(res, ok, si_idx, mo, cov[order] if cov.size else cov, groups[order], order)
        boot = _bootstrap(res, ok, si_idx, mo, cov, groups, order, a.n_boot)
        lab, route = verdict(st["S"], st["K"], st["R2_cv"])
        rows.append({**base, **{k: st[k] for k in ("S", "K", "R2_cv", "R2_in_sample", "var_common", "var_family_mean",
                                                   "n_sites_in_regression")},
                     **{f"frac_{k}": v2 for k, v2 in st["frac"].items()}, **boot,
                     "verdict": lab, "verdict_route": route, "reported_wording": REPORTED[(lab, route)]})
        details[v] = {"site_mean_common_residual": float(np.mean(c)), "site_mean_abs": float(np.mean(np.abs(c)))}
    df = pd.DataFrame(rows)
    df.to_csv(od / "per_endpoint.csv", index=False)
    out = {"rule": _rule_sha(), "thresholds": {"S_MIN": S_MIN, "K_MIN": K_MIN, "R2_MIN": R2_MIN, "K_LOW": K_LOW,
                                               "R2_LOW": R2_LOW, "MIN_DAYS": MIN_DAYS, "MIN_GROUPS": MIN_GROUPS},
           "covariates": sorted(cov_cols), "covariates_missing": missing, "covariate_note": COV_NOTE,
           "addendum": _addendum_sha(),
           "n_boot": a.n_boot, "families": {k: sorted(v) for k, v in fams.items()}, "details": details,
           "licenses": "nothing; not a validation number, no registry row, G-DO stays closed",
           "bound": ("discharge has only ever been an auxiliary target, never an input, so 'no headroom' is "
                     "established for labels and for architecture within our input set, not for inputs"),
           "rows": rows}
    (od / "summary.json").write_text(json.dumps(out, indent=1, default=float))
    with pd.option_context("display.width", 220, "display.max_columns", 30):
        cols = [c for c in ("endpoint", "n_families", "n_sites", "n_groups", "n_cells", "S", "S_lo", "S_hi", "K",
                            "K_lo", "K_hi", "R2_cv", "R2_cv_lo", "R2_cv_hi", "verdict", "verdict_route")
                if c in df.columns]
        print(df[cols].round(4).to_string(index=False))
    return 0


def _bootstrap(res, ok, si_idx, mo, cov, groups, order, n_boot) -> dict:
    """Percentile bootstrap over basin groups for S, K and R2_cv (rule §5)."""
    if n_boot <= 0:
        return {}
    rng = np.random.default_rng(0)
    gs = np.asarray(groups)[order]
    uniq = sorted(set(gs))
    site_pos = {i: k for k, i in enumerate(order)}
    cell_site = np.array([site_pos[i] for i in si_idx])
    out = {"S": [], "K": [], "R2_cv": []}
    for _ in range(int(n_boot)):
        pick = rng.choice(len(uniq), size=len(uniq), replace=True)
        sel_sites = np.concatenate([np.flatnonzero(gs == uniq[p]) for p in pick])
        m = np.isin(cell_site, sel_sites)
        if m.sum() < 100:
            continue
        fam_r = {f: r[ok][m] for f, r in res.items()}
        c = np.mean(np.stack(list(fam_r.values())), axis=0)
        S = float(np.var(c) / np.mean([np.var(r) for r in fam_r.values()]))
        _, _, frac = _components(c, si_idx[m], mo[m])
        out["S"].append(S)
        out["K"].append(float(frac["between_site"] + frac["seasonal"]))
        if cov.size:
            sm = pd.Series(c).groupby(pd.Series(si_idx[m])).mean()
            idx = list(sm.index)
            r2, _, _ = _r2_cv(sm.to_numpy(), cov[idx], np.asarray(groups)[idx])
            out["R2_cv"].append(r2)
    q = {}
    for k, v in out.items():
        v = [x for x in v if np.isfinite(x)]
        if v:
            q[f"{k}_lo"], q[f"{k}_hi"] = float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))
    return q


def _static_table(sites) -> pd.DataFrame:
    from sentinel.models.hydromet import data as D

    st = D.load_static(list(sites)) if hasattr(D, "load_static") else None
    if st is None:
        from sentinel.hydromet_sota import data as SD

        st = SD.D.site_table().loc[list(sites)]
    return st


def _forest(stat) -> np.ndarray | None:
    cols = [c for c in ("pctdecid2019ws", "pctconif2019ws", "pctmxfst2019ws") if c in stat]
    return stat[cols].to_numpy(float).sum(axis=1) if len(cols) == 3 else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", default="all", choices=["predict", "analyse", "all"])
    ap.add_argument("--out", default="residual_diag_v1")
    ap.add_argument("--models", default=None, help="comma-separated subset for the predict stage")
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    print(json.dumps(_rule_sha()))
    rc = 0
    if a.stage in ("predict", "all"):
        rc = cmd_predict(a)
    if rc == 0 and a.stage in ("analyse", "all"):
        rc = cmd_analyse(a)
    return rc


if __name__ == "__main__":
    sys.exit(main())
