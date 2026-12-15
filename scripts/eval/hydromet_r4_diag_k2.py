#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""M6 round 4, step 1: diagnose the round-3 K2 LORO-dev table (development evidence only).

    python -B scripts/eval/hydromet_r4_diag_k2.py --dry       # computes, prints; writes and registers nothing
    python -B scripts/eval/hydromet_r4_diag_k2.py --register  # under the latest round-4 code-pin entry

Inputs are exactly the 54 seed-0 ``pred_scored.npz`` files of the stamped K2 input manifest (each file's sha256 is
checked against ``gates/k2_input_manifest.json``) and the round-3 pool labels (US, train-role sonde sites, train block)
loaded by the pinned round-3 loader. No fit is made, no new split is read, England is never touched.

Every number is computed on the K2 common cells (all nine models finite, approved observation, >= 60 days per site and
endpoint), so the pooled J_T reproduces the registered K2 table (asserted to 1e-9). Reported:
* per fold x endpoint J (fold variance, as K2) and each fold's share of the pooled SSE;
* the exact decomposition of each model's MSE into site offset, seasonal and day-to-day anomaly parts;
* SSE and bias by season; error on each site's hottest 10 % of observed days;
* per-site wins (G1c against Pc, Pc-Q and C1-B) by fold and by terciles of catchment attributes;
* lag-1 autocorrelation of the anomaly residual, and the correlation of G1c's and Pc's residuals;
* equal-weight averages of pairs of existing predictions (no weight is fitted).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys

import numpy as np

MODELS = ["c1_B", "free_head_B", "g1c", "g2c", "g1c_ta", "pc", "pcq", "rtd_fixed", "rtd_published"]
ENDPOINTS = (("temp_c_mean", "tw"), ("temp_c_7dadm", "d7"))
AVERAGES = {"avg_g1c_pc": ("g1c", "pc"), "avg_g1c_pcq": ("g1c", "pcq"), "avg_g1c_c1B": ("g1c", "c1_B"),
            "avg_g1c_g2c": ("g1c", "g2c"), "avg_g1c_pc_c1B": ("g1c", "pc", "c1_B")}
ATTRS = ["UPLAND_SKM", "dis_m3_pyr", "dor_pc_pva", "lka_pc_use", "snw_pc_uyr", "elev_m", "gwt_cm_cav", "for_pc_use",
         "urb_pc_use", "tmp_dc_cyr", "ari_ix_uav"]
PAIRS = [("g1c", "pc"), ("g1c", "pcq"), ("g1c", "c1_B"), ("c1_B", "pc")]


def _sha(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--dry", action="store_true")
    g.add_argument("--register", action="store_true")
    a = ap.parse_args()
    from sentinel.core import paths
    from sentinel.hydromet_sota.r4 import pins as P4

    if a.register:
        entry_sha, _, entry_row = P4.verify_entry(must_pin=[P4.rel_of(__file__), "sentinel/hydromet_sota/r4/diag.py"])
    else:
        entry_sha, entry_row = None, None
    r3 = paths.RUNS_ROOT / "hydromet" / "round3"
    man = json.loads((r3 / "gates" / "k2_input_manifest.json").read_text())
    if not man.get("all_ok") or man.get("n_files") != 54:
        raise SystemExit("the K2 input manifest is not all_ok over 54 files")
    want_sha = {(f["model"], f["fold"]): f["sha256"] for f in man["files"]}
    k2 = json.loads((r3 / "k2" / "k2_result.json").read_text())
    cfg = json.loads((paths.REPO_ROOT / "configs/hydromet_sota/r3/round3_config.json").read_text())
    folds = list(cfg["loro_dev"]["regions"])

    from sentinel.hydromet_sota.gso_mt import data as VD
    from sentinel.hydromet_sota.r3 import k2 as K
    from sentinel.hydromet_sota.r3 import rtd as RT
    from sentinel.hydromet_sota.r3.loro import fold_sets
    from sentinel.hydromet_sota.r4 import diag as D

    r = RT.load_r3_v2()
    daily = r.v2.daily
    lab = {"temp_c_mean": daily[:, :, VD.DAILY.index("T_mean")], "temp_c_7dadm": daily[:, :, VD.DAILY.index("T_7dadm")]}
    dates = np.asarray(r.v2.data.dates.values.astype("datetime64[D]"))
    loro = r3 / "loro"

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
        obs = {v: lab[v][scored] for v in lab}
        folds_in[f] = {"obs": obs, "preds": preds}
        per[f] = {"scored": scored, "mask": K.common_masks(obs, preds)}

    ref = K.pooled_jt(folds_in)
    for m in MODELS:
        if abs(ref["J_T"][m] - k2["J_T"][m]) > 1e-9:
            raise SystemExit(f"{m}: J_T {ref['J_T'][m]} does not reproduce K2 {k2['J_T'][m]}")
    print("K2 J_T reproduced for all 9 models (|diff| <= 1e-9)")

    # pooled variances per endpoint (the K2 denominators)
    var = {}
    for v, _ in ENDPOINTS:
        o = np.concatenate([folds_in[f]["obs"][v][per[f]["mask"][v]].astype("float64") for f in folds])
        var[v] = float(np.var(o))

    allm = MODELS + list(AVERAGES)

    def pred_of(f, m, key):
        if m in AVERAGES:
            return np.mean([folds_in[f]["preds"][x][key].astype("float64") for x in AVERAGES[m]], axis=0)
        return folds_in[f]["preds"][m][key].astype("float64")

    out = {"inputs": {"k2_manifest_sha256": _sha(r3 / "gates" / "k2_input_manifest.json"),
                      "k2_result_sha256": _sha(r3 / "k2" / "k2_result.json")},
           "var_pooled": var, "n_cells": ref["n_cells"], "J_T_reproduced": ref["J_T"]}
    dec, seas, hot, lag, by_fold_ep, jt_avg, fold_dec = {}, {}, {}, {}, {}, {}, {}
    site_rows = []          # (fold, site, endpoint, model -> mse)
    resid_keep = {}
    for m in allm:
        acc = {v: {"n": 0, "sse": 0.0, "site": 0.0, "season": 0.0, "anom": 0.0} for v, _ in ENDPOINTS}
        sacc = {v: {s: {"n": 0, "sse": 0.0, "esum": 0.0} for s in D.SEASONS} for v, _ in ENDPOINTS}
        hacc = {v: {"n": 0, "sse": 0.0, "esum": 0.0} for v, _ in ENDPOINTS}
        lnum = {v: [] for v, _ in ENDPOINTS}
        for f in folds:
            for v, key in ENDPOINTS:
                mk = per[f]["mask"][v]
                o = folds_in[f]["obs"][v].astype("float64")
                e = np.where(mk, pred_of(f, m, key) - o, 0.0)
                d = D.decompose(e, mk, dates)
                for k in ("n", "sse", "site", "season", "anom"):
                    acc[v][k] += d[k]
                fold_dec.setdefault(m, {}).setdefault(f, {})[v] = {
                    "rmse_c": float(np.sqrt(d["sse"] / d["n"])), "rmse_site_c": float(np.sqrt(d["site"] / d["n"])),
                    "rmse_season_c": float(np.sqrt(d["season"] / d["n"])),
                    "rmse_anom_c": float(np.sqrt(d["anom"] / d["n"])), "n": d["n"]}
                lnum[v].append((d["resid"], mk))
                if m in ("g1c", "pc", "pcq", "c1_B"):
                    resid_keep[(m, f, v)] = d["resid"]
                st = D.season_table(e, mk, dates)
                for s in D.SEASONS:
                    sacc[v][s]["n"] += st[s]["n"]
                    sacc[v][s]["sse"] += st[s]["sse"]
                    sacc[v][s]["esum"] += (st[s]["bias"] or 0.0) * st[s]["n"]
                q90 = np.nanpercentile(np.where(mk, o, np.nan), 90, axis=1)
                hm = mk & (o >= q90[:, None])
                hacc[v]["n"] += int(hm.sum())
                hacc[v]["sse"] += float((e[hm] ** 2).sum())
                hacc[v]["esum"] += float(e[hm].sum())
                fm = D.site_mse(e, mk)
                ov = np.array([np.var(o[i][mk[i]]) if mk[i].any() else np.nan for i in range(len(o))])
                for i, sidx in enumerate(per[f]["scored"]):
                    if np.isfinite(fm[i]):
                        site_rows.append((f, int(sidx), v, m, float(fm[i]), int(mk[i].sum()),
                                          float(1.0 - fm[i] / ov[i]) if ov[i] > 0 else np.nan))
                by_fold_ep.setdefault(m, {}).setdefault(f, {})[v] = float(np.mean(e[mk] ** 2) / np.var(o[mk]))
        dec[m] = {v: {"mse_over_var": acc[v]["sse"] / acc[v]["n"] / var[v],
                      "share_site": acc[v]["site"] / acc[v]["sse"], "share_season": acc[v]["season"] / acc[v]["sse"],
                      "share_anom": acc[v]["anom"] / acc[v]["sse"],
                      "rmse_c": float(np.sqrt(acc[v]["sse"] / acc[v]["n"])),
                      "rmse_site_c": float(np.sqrt(acc[v]["site"] / acc[v]["n"])),
                      "rmse_season_c": float(np.sqrt(acc[v]["season"] / acc[v]["n"])),
                      "rmse_anom_c": float(np.sqrt(acc[v]["anom"] / acc[v]["n"]))} for v, _ in ENDPOINTS}
        jt_avg[m] = float(np.mean([dec[m][v]["mse_over_var"] for v, _ in ENDPOINTS]))
        seas[m] = {v: {s: {"rmse_c": float(np.sqrt(sacc[v][s]["sse"] / sacc[v][s]["n"])),
                           "bias_c": sacc[v][s]["esum"] / sacc[v][s]["n"],
                           "share_sse": sacc[v][s]["sse"] / acc[v]["sse"], "n": sacc[v][s]["n"]}
                       for s in D.SEASONS} for v, _ in ENDPOINTS}
        hot[m] = {v: {"rmse_c": float(np.sqrt(hacc[v]["sse"] / hacc[v]["n"])), "bias_c": hacc[v]["esum"] / hacc[v]["n"],
                      "n": hacc[v]["n"]} for v, _ in ENDPOINTS}
        lag[m] = {}
        for v, _ in ENDPOINTS:
            pa, pb = [], []
            for rs_, mk in lnum[v]:
                pair = mk[:, 1:] & mk[:, :-1]
                pa.append(rs_[:, 1:][pair])
                pb.append(rs_[:, :-1][pair])
            lag[m][v] = float(np.corrcoef(np.concatenate(pa), np.concatenate(pb))[0, 1])
    for m in MODELS:
        if abs(jt_avg[m] - k2["J_T"][m]) > 1e-9:
            raise SystemExit(f"{m}: decomposition total {jt_avg[m]} does not reproduce K2")
    out.update({"decomposition": dec, "J_T_incl_averages": jt_avg, "season": seas, "hot10": hot, "lag1_anom": lag,
                "by_fold_endpoint": by_fold_ep})

    # residual correlation of G1c with physics / C1-B (anomaly part), pooled
    rc = {}
    for x, y in [("g1c", "pc"), ("g1c", "c1_B"), ("pc", "c1_B"), ("g1c", "pcq")]:
        rc[f"{x}~{y}"] = {}
        for v, _ in ENDPOINTS:
            xs = np.concatenate([resid_keep[(x, f, v)][per[f]["mask"][v]] for f in folds])
            ys = np.concatenate([resid_keep[(y, f, v)][per[f]["mask"][v]] for f in folds])
            rc[f"{x}~{y}"][v] = float(np.corrcoef(xs, ys)[0, 1])
    out["anom_resid_corr"] = rc

    # per-site wins
    import pandas as pd

    sr = pd.DataFrame(site_rows, columns=["fold", "sidx", "endpoint", "model", "mse", "n", "nse"])
    wide = sr.pivot_table(index=["fold", "sidx", "endpoint"], columns="model", values="mse").reset_index()
    wins = {}
    for x, y in PAIRS:
        wins[f"{x}<{y}"] = {}
        for v, _ in ENDPOINTS:
            w = wide[wide.endpoint == v]
            wins[f"{x}<{y}"][v] = {"all": {"n_sites": int(len(w)), "share": float((w[x] < w[y]).mean())}}
            for f in folds:
                wf = w[w.fold == f]
                wins[f"{x}<{y}"][v][f] = {"n_sites": int(len(wf)), "share": float((wf[x] < wf[y]).mean())}
    out["site_wins"] = wins
    med = {}
    for m in allm:
        med[m] = {}
        for v, _ in ENDPOINTS:
            q = sr[(sr.model == m) & (sr.endpoint == v)]
            med[m][v] = {"median_site_rmse_c": float(np.median(np.sqrt(q.mse))), "median_site_nse": float(np.nanmedian(q.nse)),
                         "n_sites": int(len(q))}
    out["per_site_medians"] = med
    out["fold_decomposition"] = fold_dec

    st = r.static
    attr = {}
    w = wide[wide.endpoint == "temp_c_mean"].copy()
    for c in ATTRS:
        if c not in st.columns:
            continue
        vals = st[c].to_numpy(float)[w.sidx.to_numpy()]
        ok = np.isfinite(vals)
        qs = np.nanquantile(vals[ok], [1 / 3, 2 / 3])
        b = np.where(vals <= qs[0], 0, np.where(vals <= qs[1], 1, 2))
        attr[c] = {"cuts": [float(q) for q in qs], "bins": {}}
        for k in range(3):
            sel = ok & (b == k)
            ws = w[sel]
            attr[c]["bins"][str(k)] = {
                "n_sites": int(sel.sum()),
                "median_site_nmse": {m: float(np.median(ws[m]) / var["temp_c_mean"]) for m in ("g1c", "pc", "pcq", "c1_B")},
                "mean_site_nmse": {m: float(np.mean(ws[m]) / var["temp_c_mean"]) for m in ("g1c", "pc", "pcq", "c1_B")},
                "share_g1c_beats_pc": float((ws["g1c"] < ws["pc"]).mean()),
                "share_g1c_beats_c1B": float((ws["g1c"] < ws["c1_B"]).mean())}
    out["attr_terciles_temp_c_mean"] = attr

    def r4(x):
        return round(x, 4)

    print("\nJ_T (pooled common cells) incl. equal-weight averages:")
    for m in sorted(jt_avg, key=jt_avg.get):
        print(f"  {m:16s} {jt_avg[m]:.4f}")
    print("\nDecomposition, temp_c_mean | temp_c_7dadm: RMSE °C (site / season / anomaly) and SSE shares")
    for m in allm:
        s = " | ".join(f"{dec[m][v]['rmse_c']:.3f} ({dec[m][v]['rmse_site_c']:.3f}/{dec[m][v]['rmse_season_c']:.3f}/"
                       f"{dec[m][v]['rmse_anom_c']:.3f}) sh {r4(dec[m][v]['share_site'])}/{r4(dec[m][v]['share_season'])}"
                       f"/{r4(dec[m][v]['share_anom'])}" for v, _ in ENDPOINTS)
        print(f"  {m:16s} {s}")
    print("\nSeason RMSE °C / bias °C, temp_c_mean:")
    for m in ("g1c", "g2c", "pc", "pcq", "c1_B", "avg_g1c_pc"):
        print(f"  {m:12s} " + "  ".join(f"{s} {seas[m]['temp_c_mean'][s]['rmse_c']:.3f}/{seas[m]['temp_c_mean'][s]['bias_c']:+.3f}"
                                      for s in D.SEASONS))
    print("\nHottest 10 % days RMSE / bias °C (mean | 7dadm):")
    for m in ("g1c", "g2c", "pc", "pcq", "c1_B", "avg_g1c_pc"):
        print(f"  {m:12s} " + " | ".join(f"{hot[m][v]['rmse_c']:.3f}/{hot[m][v]['bias_c']:+.3f}" for v, _ in ENDPOINTS))
    print("\nlag-1 autocorrelation of the anomaly residual (mean | 7dadm):")
    for m in ("g1c", "g2c", "pc", "pcq", "c1_B", "rtd_published"):
        print(f"  {m:14s} {lag[m]['temp_c_mean']:.3f} | {lag[m]['temp_c_7dadm']:.3f}")
    print("\nper-site medians (RMSE °C / NSE), mean | 7dadm:")
    for m in allm:
        print(f"  {m:16s} " + " | ".join(f"{med[m][v]['median_site_rmse_c']:.3f}/{med[m][v]['median_site_nse']:.3f} "
                                         f"(n{med[m][v]['n_sites']})" for v, _ in ENDPOINTS))
    print("\nper-fold RMSE °C (site/season/anom), temp_c_mean:")
    for f in folds:
        print(f"  {f:22s} " + "  ".join(f"{m} {fold_dec[m][f]['temp_c_mean']['rmse_c']:.2f}"
                                       f"({fold_dec[m][f]['temp_c_mean']['rmse_site_c']:.2f}/"
                                       f"{fold_dec[m][f]['temp_c_mean']['rmse_season_c']:.2f}/"
                                       f"{fold_dec[m][f]['temp_c_mean']['rmse_anom_c']:.2f})" for m in ("g1c", "pc", "c1_B")))
    print("\nanomaly residual correlations:", json.dumps(rc))
    print("\nsite wins (temp_c_mean):", json.dumps({k: {f: v['temp_c_mean'][f]['share'] for f in ['all'] + folds}
                                                  for k, v in wins.items()}, indent=0))
    print("\nattribute terciles (temp_c_mean; median site nMSE g1c/pc/c1_B; share g1c<pc):")
    for c, d in attr.items():
        print(f"  {c:12s} cuts {[round(q, 3) for q in d['cuts']]}  " + "  ".join(
            f"[{k}] n{b['n_sites']} {b['median_site_nmse']['g1c']:.3f}/{b['median_site_nmse']['pc']:.3f}/"
            f"{b['median_site_nmse']['c1_B']:.3f} w{b['share_g1c_beats_pc']:.2f}" for k, b in d["bins"].items()))

    if not a.register:
        return 0
    from sentinel.core.registry import log_result

    odir = paths.RUNS_ROOT / "hydromet" / "round4" / "diag"
    odir.mkdir(parents=True, exist_ok=True)
    rec = odir / "diag_k2.json"
    if rec.exists():
        raise SystemExit(f"{rec} exists: a record is never rewritten")
    out.update({"code_pin_entry_sha256": entry_sha, "code_pin_entry_row": entry_row, "pre_review": True})
    rec.write_text(json.dumps(out, indent=1))
    rsha = _sha(rec)
    ex = {"pre_review": True, "code_pin_entry_sha256": entry_sha, "code_pin_entry_row": entry_row,
          "record_sha256": rsha}
    split = "LORO-dev scored rows, six folds pooled, K2 common cells (development cell; round-3 seed-0 predictions)"
    for m in allm:
        for v, _ in ENDPOINTS:
            for part in ("share_site", "share_season", "share_anom"):
                log_result(workstream="M6-hydromet", experiment="M6R4/diag_k2", model=m, metric=f"{part}.{v}",
                           value=float(dec[m][v][part]), split=split, artifacts=[str(rec)],
                           notes="exact MSE decomposition on the K2 cells", extra=ex)
        if m in AVERAGES:
            log_result(workstream="M6-hydromet", experiment="M6R4/diag_k2", model=m, metric="J_T_pooled_common",
                       value=float(jt_avg[m]), split=split, artifacts=[str(rec)],
                       notes=f"equal-weight average of {AVERAGES[m]} (no weight fitted); post-hoc diagnostic", extra=ex)
    print(f"\nrecord {rec} sha256 {rsha}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
