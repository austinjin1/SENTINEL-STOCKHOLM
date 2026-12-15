#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""M6 round 5, development step D1: where is the headroom? (development evidence only; pre-pin).

    SENTINEL_GPUS=0 python -B scripts/eval/hydromet_r5_headroom.py --out <dir> [--folds R1_northeast,...]

Round 4 closed under G-S STOP: the best arm (R4-A nested = A1) reached pooled LORO-dev J_T 0.102738 against a bar of
0.0989422, and beat the no-physics donor-climatology control X-KNN by 0.08 %. Every one of the nine K2 arms lies
within 0.013 J_T of every other, although the nine span four unrelated model families (boosted trees, an
entity-aware LSTM with a process head, a lumped air2stream ODE, and a published deep net). This script asks, on the
SAME K2 common cells, whether that clustering is a property of the arms or of the information they are given, and it
bounds each candidate round-5 mechanism BEFORE any round-5 arm is fitted.

Inputs are exactly the 54 seed-0 ``pred_scored.npz`` files of the stamped round-3 K2 input manifest (each file's
sha256 is re-checked against ``gates/k2_input_manifest.json``) and the round-3 pool labels loaded by the pinned
round-3 loader. **No fit is made, no new split is read, no England path and no test-role site is touched.** Every
number is computed on the K2 common cells, so the pooled J_T of each arm reproduces the registered K2 table.

Five blocks. Blocks B, C and D are deliberately OPTIMISTIC oracle bounds computed in-sample on the development
cells: they are ceilings on what a mechanism could ever deliver here, never estimates of generalisation. A mechanism
whose oracle ceiling does not clear the bar cannot clear it when fitted honestly, which is the point of computing
them first.

* **H-A, endpoint identity.** Is ``temp_c_7dadm`` exactly the strict trailing 7-day mean of ``temp_c_max``? If so,
  the harder endpoint is a deterministic functional of a daily-maximum series, and an arm may predict that series
  and compose the endpoint instead of regressing the endpoint directly.
* **H-B, the oracle ladder.** J_T for an arm after an oracle removes (1) each site's mean error, then (2) each
  site's mean error within each calendar month. This is the ceiling of "perfect site information" and of "perfect
  site-and-season information" — the two components the round-4 diagnosis found to carry about 80 % of the error.
* **H-C, the arm-family exhaustion test.** The best convex combination of all nine K2 arms, with weights fitted
  in-sample on the very cells it is scored on (an oracle no honest stack can match; round 4's cross-fitted X-STACK
  scored 0.101995 and the parameter-free X-EW 0.100961), and the best unconstrained affine combination. If the
  in-sample oracle over the whole family cannot reach 0.0989422, no reweighting of these nine arms ever will, and
  round 5 must change the information rather than the combination.
* **H-D, the composition ceiling for 7-DADMax.** Compose the endpoint as trailing7(tw_pred + A), with A an oracle
  per-site, per-calendar-month mean observed diel amplitude (``temp_c_max − temp_c_mean``), and compare with the
  arm's own 7-DADMax. This bounds the gain from composing the endpoint through an amplitude rather than regressing
  it (G1c's ``derived`` form) or adding a frozen monthly offset (the Pc rule).
* **H-E, the spatial anomaly-transfer pre-check.** THE round-5 candidate. Every K2 arm predicts a site from that
  site's own forcings and static attributes; the donor arms of round 4 added either a MODELLED donor series (A1) or
  an observed donor CLIMATOLOGY (X-KNN), and both are attribute-space neighbours. None was given the day-resolved
  observed anomaly of geographically nearby gauged sites. For each scored site this block correlates G1c's anomaly
  residual with the contemporaneous observed anomaly of its nearest labelled sites in the TRAINING regions (donors
  are outside the held-out region, so fold k reads no region-k label it should not), binned by great-circle
  distance. A correlation that rises as distance falls says the day-to-day error that every family shares is
  spatially structured, hence carried by information that is available and unused; a flat profile kills the
  mechanism before it costs a GPU-hour.

Heavy linear algebra (the pooled Gram matrices of H-C and the cross-site correlation of H-E) runs in float64 torch on
one GPU taken through ``sentinel.core.gpu`` (never GPU 2, always the lead's cap). The script writes one JSON record
atomically and registers NOTHING: round 5 has no code-pin entry yet, so this is explicitly pre-pin development
evidence and its sha256 is reported for the log.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

MODELS = ["c1_B", "free_head_B", "g1c", "g2c", "g1c_ta", "pc", "pcq", "rtd_fixed", "rtd_published"]
ENDPOINTS = (("temp_c_mean", "tw"), ("temp_c_7dadm", "d7"))
# The two arms the gate turned on: G1c was the strongest single baseline, X-EW the parameter-free average that
# became the bar. X-EW is recomputed here from its two members, not read from a file.
XEW = ("g1c", "pcq")
BAR = 0.09894224          # the stamped round-4 G-S bar on the K2 cells, quoted for reference only
DIST_BINS_KM = [0, 25, 50, 100, 200, 400, 800, 1e9]
MIN_DAYS = 60             # r3.loro.MIN_DAYS, the per-site, per-endpoint cell floor of J_T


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
    """Strict trailing 7-day mean along axis 1: NaN unless all 7 days are finite. Mirrors
    ``sentinel.models.hydromet.data.trailing_mean_strict(x, 7)``; written out so this diagnostic does not depend on
    a round-4-pinned import for its own identity check."""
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


def _demean(e: np.ndarray, mask: np.ndarray, by: np.ndarray | None, mon: np.ndarray):
    """Remove, within each site (and each calendar month when ``by`` is the month vector), the masked mean of ``e``.
    Returns the corrected error. Cells outside the mask are left at 0 and never scored."""
    e = np.where(mask, e, 0.0).astype("float64")
    w = mask.astype("float64")
    out = np.zeros_like(e)
    groups = [slice(None)] if by is None else [mon == m for m in range(1, 13)]
    for cols in groups:
        ww, ee = w[:, cols], e[:, cols]
        n = ww.sum(1)
        mu = np.divide(ee.sum(1), n, out=np.zeros_like(n), where=n > 0)
        out[:, cols] = np.where(mask[:, cols], ee - mu[:, None], 0.0)
    return out


def _haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance (km) between two coordinate arrays, broadcast to (len(lat1), len(lat2))."""
    r1, r2 = np.radians(np.asarray(lat1, "float64")), np.radians(np.asarray(lat2, "float64"))
    d_lat = r2[None, :] - r1[:, None]
    d_lon = np.radians(np.asarray(lon2, "float64"))[None, :] - np.radians(np.asarray(lon1, "float64"))[:, None]
    a = np.sin(d_lat / 2) ** 2 + np.cos(r1)[:, None] * np.cos(r2)[None, :] * np.sin(d_lon / 2) ** 2
    return 6371.0088 * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def simplex_qp(G: np.ndarray, c: np.ndarray, iters: int = 200000, tol: float = 1e-14) -> np.ndarray:
    """argmin_w w'Gw - 2c'w subject to w >= 0, sum(w) = 1, by projected gradient with exact simplex projection.

    ``G`` is the (m, m) Gram matrix of the predictions and ``c`` the (m,) prediction-observation inner products, both
    already divided by the cell count, so the objective is the MSE up to the constant mean(y^2). The problem is
    convex and only m = 9 dimensional; the projection is Duchi et al.'s exact O(m log m) algorithm, so the iterate is
    feasible at every step and the result is checked against a brute-force vertex/edge scan by the caller."""
    m = G.shape[0]
    L = float(np.linalg.eigvalsh(G).max()) * 2.0 or 1.0
    w = np.full(m, 1.0 / m)
    for _ in range(iters):
        g = 2.0 * (G @ w - c)
        w_new = _project_simplex(w - g / L)
        if np.abs(w_new - w).max() < tol:
            w = w_new
            break
        w = w_new
    return w


def _project_simplex(v: np.ndarray) -> np.ndarray:
    u = np.sort(v)[::-1]
    css = np.cumsum(u) - 1.0
    rho = np.nonzero(u - css / np.arange(1, len(v) + 1) > 0)[0][-1]
    return np.maximum(v - css[rho] / (rho + 1.0), 0.0)


def _obj(G, c, w, my2):
    return float(w @ G @ w - 2.0 * (c @ w) + my2)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="output directory for the JSON record")
    ap.add_argument("--folds", default=None, help="comma-separated subset of LORO-dev folds (default: all six)")
    ap.add_argument("--donors", type=int, default=25, help="nearest training-region donors per scored site (H-E)")
    ap.add_argument("--no-gpu", action="store_true", help="skip the GPU take (CPU float64 only; for a smoke run)")
    a = ap.parse_args()

    t0 = time.time()
    from pathlib import Path

    from sentinel.core import paths

    gpu = None
    if not a.no_gpu:
        from sentinel.core import gpu as GPU
        gpu = GPU.acquire_gpu("m6_r5_headroom", min_free_mb=2000)
        print(f"[r5] GPU {gpu} taken through the lock helper (cap {GPU._CAP})", flush=True)
    import torch
    dev = f"cuda:0" if gpu is not None else "cpu"   # CUDA_VISIBLE_DEVICES was set by the helper
    print(f"[r5] torch device {dev}", flush=True)

    r3 = paths.RUNS_ROOT / "hydromet" / "round3"
    man_p = r3 / "gates" / "k2_input_manifest.json"
    man = json.loads(man_p.read_text())
    if not man.get("all_ok") or man.get("n_files") != 54:
        raise SystemExit("the K2 input manifest is not all_ok over 54 files")
    want_sha = {(f["model"], f["fold"]): f["sha256"] for f in man["files"]}
    k2 = json.loads((r3 / "k2" / "k2_result.json").read_text())
    cfg = json.loads((paths.REPO_ROOT / "configs/hydromet_sota/r3/round3_config.json").read_text())
    folds = list(cfg["loro_dev"]["regions"])
    if a.folds:
        folds = [f for f in folds if f in set(a.folds.split(","))]

    from sentinel.hydromet_sota.gso_mt import data as VD
    from sentinel.hydromet_sota.r3 import k2 as K
    from sentinel.hydromet_sota.r3 import rtd as RT
    from sentinel.hydromet_sota.r3.loro import fold_sets

    print("[r5] loading the pinned round-3 pool (several minutes)", flush=True)
    r = RT.load_r3_v2()
    daily = r.v2.daily
    lab = {v: daily[:, :, VD.DAILY.index(k)] for v, k in
           (("temp_c_mean", "T_mean"), ("temp_c_7dadm", "T_7dadm"), ("temp_c_max", "T_max"))}
    dates = np.asarray(r.v2.data.dates.values.astype("datetime64[D]"))
    mon = _months(dates)
    loro = r3 / "loro"
    print(f"[r5] pool loaded, {len(r.sites)} sites x {len(dates)} days, {time.time()-t0:.0f}s", flush=True)

    import pandas as pd
    loc = pd.read_parquet(paths.PROCESSED / "hydromet_r3_pool" / "locations.parquet").set_index("site")
    lat_all = loc.reindex(r.sites)["lat"].to_numpy("float64")
    lon_all = loc.reindex(r.sites)["lon"].to_numpy("float64")
    region_all = np.asarray(r.region).astype(str)

    # ---------------------------------------------------------------- load the 54 manifest-checked prediction files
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
        print(f"[r5] {f}: {len(scored)} scored sites, "
              f"{int(per[f]['mask']['temp_c_mean'].sum())} tw / {int(per[f]['mask']['temp_c_7dadm'].sum())} d7 cells",
              flush=True)

    # Reproduce the registered K2 J_T, so every later number is known to sit on the same cells.
    repro = {}
    if set(folds) == set(cfg["loro_dev"]["regions"]):
        ref = K.pooled_jt(folds_in)
        for m in MODELS:
            d = abs(ref["J_T"][m] - k2["J_T"][m])
            if d > 1e-9:
                raise SystemExit(f"{m}: J_T {ref['J_T'][m]} does not reproduce K2 {k2['J_T'][m]}")
            repro[m] = {"J_T": float(ref["J_T"][m]), "k2": float(k2["J_T"][m]), "abs_diff": float(d)}
        print("[r5] K2 J_T reproduced for all 9 arms (|diff| <= 1e-9)", flush=True)

    # Pooled observation variance per endpoint: the J_T denominators, on the K2 cells.
    var, n_cells = {}, {}
    for v, _ in ENDPOINTS:
        o = np.concatenate([folds_in[f]["obs"][v][per[f]["mask"][v]].astype("float64") for f in folds])
        var[v], n_cells[v] = float(np.var(o)), int(o.size)
    print(f"[r5] pooled cells {n_cells}, var {var}", flush=True)

    def pred_of(f, m, key):
        if m == "x_ew":
            return np.mean([folds_in[f]["preds"][x][key].astype("float64") for x in XEW], axis=0)
        return folds_in[f]["preds"][m][key].astype("float64")

    def pooled_j(get) -> dict:
        """Pooled MSE/Var per endpoint and their mean (J_T), from a callable (fold, endpoint-key) -> error array."""
        out = {}
        for v, key in ENDPOINTS:
            ss, n = 0.0, 0
            for f in folds:
                mk = per[f]["mask"][v]
                e = get(f, key)[mk]
                ss += float((e.astype("float64") ** 2).sum())
                n += int(mk.sum())
            out[v] = (ss / n) / var[v]
        out["J_T"] = float(np.mean([out[v] for v, _ in ENDPOINTS]))
        return out

    rec: dict = {"what": "M6 round-5 development headroom analysis (pre-pin; development cells only)",
                 "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                 "folds": folds, "gpu_index": gpu, "torch_device": dev,
                 "inputs": {"k2_manifest_sha256": _sha(man_p), "k2_result_sha256": _sha(r3 / "k2" / "k2_result.json"),
                            "pool_pins": r.info.get("pool_pins") if hasattr(r, "info") else None},
                 "k2_reproduction": repro, "n_cells": n_cells, "obs_var": var,
                 "reference_bar_on_k2_cells": BAR,
                 "caveat": ("H-B, H-C and H-D are in-sample ORACLE ceilings on the development cells. They bound "
                            "what a mechanism could deliver here and estimate no generalisation. H-E is a "
                            "correlation pre-check, not a fitted model. Nothing here is a claim."),
                 "arms_as_is": {}}

    for m in MODELS + ["x_ew"]:
        rec["arms_as_is"][m] = pooled_j(lambda f, key, m=m: pred_of(f, m, key) - folds_in[f]["obs"][
            "temp_c_mean" if key == "tw" else "temp_c_7dadm"])
    print("[r5] as-is J_T: " + ", ".join(f"{m} {rec['arms_as_is'][m]['J_T']:.6f}" for m in ("g1c", "x_ew")), flush=True)

    # ------------------------------------------------------------------------------- H-A: the endpoint identity
    ident = {"per_fold": {}}
    worst, tot, matched = 0.0, 0, 0
    for f in folds:
        sc = per[f]["scored"]
        tmax, d7o = lab["temp_c_max"][sc].astype("float64"), lab["temp_c_7dadm"][sc].astype("float64")
        comp = _trail7_strict(tmax)
        both = np.isfinite(comp) & np.isfinite(d7o)
        dmax = float(np.abs(comp[both] - d7o[both]).max()) if both.any() else float("nan")
        ident["per_fold"][f] = {"n_both_finite": int(both.sum()), "n_d7_finite": int(np.isfinite(d7o).sum()),
                                "max_abs_diff_c": dmax,
                                "frac_d7_cells_reconstructed": float(both.sum() / max(1, np.isfinite(d7o).sum()))}
        if both.any():
            worst = max(worst, dmax)
        tot += int(np.isfinite(d7o).sum())
        matched += int(both.sum())
    ident["max_abs_diff_c_all_folds"] = worst
    ident["n_d7_finite_all_folds"] = tot
    ident["n_reconstructed_all_folds"] = matched
    ident["identity_holds"] = bool(worst < 1e-5)
    ident["reading"] = ("temp_c_7dadm is the strict trailing 7-day mean of temp_c_max over the cells where both are "
                        "finite" if worst < 1e-5 else "the trailing-7 identity does NOT hold; check the label build")
    rec["H_A_endpoint_identity"] = ident
    print(f"[r5] H-A: max|d7 - trailing7(Tmax)| = {worst:.3e} C over {matched}/{tot} d7 cells", flush=True)

    # --------------------------------------------------- H-B: the oracle ladder (perfect site / site+season info)
    ladder = {}
    for m in ("g1c", "pcq", "c1_B", "x_ew"):
        err = {}
        for f in folds:
            for v, key in ENDPOINTS:
                err[(f, key)] = pred_of(f, m, key) - folds_in[f]["obs"][v].astype("float64")
        as_is = pooled_j(lambda f, key: err[(f, key)])
        o_site = pooled_j(lambda f, key: _demean(err[(f, key)], per[f]["mask"]["temp_c_mean" if key == "tw" else
                                                                             "temp_c_7dadm"], None, mon))
        o_ssn = pooled_j(lambda f, key: _demean(err[(f, key)], per[f]["mask"]["temp_c_mean" if key == "tw" else
                                                                             "temp_c_7dadm"], mon, mon))
        ladder[m] = {"as_is": as_is, "oracle_site_offset": o_site, "oracle_site_and_month": o_ssn,
                     "gain_site_offset_pct": 100.0 * (1 - o_site["J_T"] / as_is["J_T"]),
                     "gain_site_and_month_pct": 100.0 * (1 - o_ssn["J_T"] / as_is["J_T"]),
                     "site_offset_alone_clears_bar": bool(o_site["J_T"] <= BAR)}
        print(f"[r5] H-B {m}: as-is {as_is['J_T']:.6f} -> oracle site {o_site['J_T']:.6f} "
              f"-> oracle site+month {o_ssn['J_T']:.6f}", flush=True)
    rec["H_B_oracle_ladder"] = ladder

    # ------------------------------------------------- H-C: the arm-family exhaustion test (in-sample oracle stack)
    exhaust = {}
    for v, key in ENDPOINTS:
        P = np.concatenate([np.stack([pred_of(f, m, key)[per[f]["mask"][v]] for m in MODELS], 1) for f in folds], 0)
        y = np.concatenate([folds_in[f]["obs"][v][per[f]["mask"][v]].astype("float64") for f in folds], 0)
        n = y.size
        Pt = torch.as_tensor(P, dtype=torch.float64, device=dev)
        yt = torch.as_tensor(y, dtype=torch.float64, device=dev)
        G = (Pt.T @ Pt / n).cpu().numpy()
        c = (Pt.T @ yt / n).cpu().numpy()
        my2 = float((yt @ yt / n).cpu())
        # affine (intercept + unconstrained weights): the most generous linear oracle of all
        Pa = torch.cat([Pt, torch.ones((n, 1), dtype=torch.float64, device=dev)], 1)
        Ga = (Pa.T @ Pa / n).cpu().numpy()
        ca = (Pa.T @ yt / n).cpu().numpy()
        wa = np.linalg.solve(Ga + 1e-12 * np.eye(Ga.shape[0]), ca)
        mse_aff = float(wa @ Ga @ wa - 2 * ca @ wa + my2)
        del Pt, yt, Pa
        if dev != "cpu":
            torch.cuda.empty_cache()
        w = simplex_qp(G, c)
        mse_cvx = _obj(G, c, w, my2)
        # brute-force check of the convex optimum against every single arm and every equal pair
        vertex = {MODELS[i]: _obj(G, c, np.eye(len(MODELS))[i], my2) for i in range(len(MODELS))}
        best_vertex = min(vertex.values())
        pair_best = min(_obj(G, c, (np.eye(len(MODELS))[i] + np.eye(len(MODELS))[j]) / 2, my2)
                        for i in range(len(MODELS)) for j in range(i + 1, len(MODELS)))
        exhaust[v] = {"n": int(n), "mse_best_single_arm": best_vertex / var[v],
                      "mse_best_equal_pair": pair_best / var[v],
                      "mse_oracle_convex": mse_cvx / var[v], "mse_oracle_affine": mse_aff / var[v],
                      "convex_weights": {MODELS[i]: float(w[i]) for i in range(len(MODELS))},
                      "affine_intercept_c": float(wa[-1]),
                      "convex_not_worse_than_vertex": bool(mse_cvx <= best_vertex + 1e-12),
                      "convex_not_worse_than_pair": bool(mse_cvx <= pair_best + 1e-12)}
        print(f"[r5] H-C {v}: best single {best_vertex/var[v]:.6f}, best equal pair {pair_best/var[v]:.6f}, "
              f"oracle convex {mse_cvx/var[v]:.6f}, oracle affine {mse_aff/var[v]:.6f}", flush=True)
    exhaust["J_T_oracle_convex"] = float(np.mean([exhaust[v]["mse_oracle_convex"] for v, _ in ENDPOINTS]))
    exhaust["J_T_oracle_affine"] = float(np.mean([exhaust[v]["mse_oracle_affine"] for v, _ in ENDPOINTS]))
    exhaust["oracle_convex_clears_bar"] = bool(exhaust["J_T_oracle_convex"] <= BAR)
    exhaust["oracle_affine_clears_bar"] = bool(exhaust["J_T_oracle_affine"] <= BAR)
    exhaust["reading"] = ("An in-sample oracle reweighting of all nine K2 arms is scored on the cells its weights "
                          "were fitted on, so it is a strict ceiling for any honest stack of this family. If it does "
                          "not clear the bar, the family is exhausted and round 5 must change the information.")
    rec["H_C_family_exhaustion"] = exhaust
    print(f"[r5] H-C: J_T oracle convex {exhaust['J_T_oracle_convex']:.6f}, affine "
          f"{exhaust['J_T_oracle_affine']:.6f}, bar {BAR} -> clears: convex "
          f"{exhaust['oracle_convex_clears_bar']}, affine {exhaust['oracle_affine_clears_bar']}", flush=True)

    # ------------------------------------------------------- H-D: the 7-DADMax composition ceiling via amplitude
    comp_out = {}
    for m in ("g1c", "pcq", "x_ew"):
        ss_own, ss_cmp, nn = 0.0, 0.0, 0
        for f in folds:
            sc, mk = per[f]["scored"], per[f]["mask"]["temp_c_7dadm"]
            tmean_o = lab["temp_c_mean"][sc].astype("float64")
            amp_o = lab["temp_c_max"][sc].astype("float64") - tmean_o          # observed diel amplitude
            # oracle per-site, per-calendar-month mean amplitude, broadcast back to every day of that month
            aw = np.isfinite(amp_o)
            A = np.zeros_like(amp_o)
            for mm in range(1, 13):
                cols = mon == mm
                w_ = aw[:, cols].astype("float64")
                nmm = w_.sum(1)
                mu = np.divide(np.where(aw[:, cols], amp_o[:, cols], 0.0).sum(1), nmm,
                               out=np.zeros_like(nmm), where=nmm > 0)
                A[:, cols] = mu[:, None]
            d7_hat = _trail7_strict(pred_of(f, m, "tw") + A)
            d7_obs = folds_in[f]["obs"]["temp_c_7dadm"].astype("float64")
            use = mk & np.isfinite(d7_hat)
            ss_cmp += float(((d7_hat[use] - d7_obs[use]) ** 2).sum())
            ss_own += float(((pred_of(f, m, "d7")[use] - d7_obs[use]) ** 2).sum())
            nn += int(use.sum())
        comp_out[m] = {"n_cells_compared": nn,
                       "coverage_of_d7_cells": nn / n_cells["temp_c_7dadm"],
                       "mse_over_var_own_d7": (ss_own / nn) / var["temp_c_7dadm"],
                       "mse_over_var_composed": (ss_cmp / nn) / var["temp_c_7dadm"]}
        comp_out[m]["gain_pct"] = 100.0 * (1 - comp_out[m]["mse_over_var_composed"] /
                                          comp_out[m]["mse_over_var_own_d7"])
        print(f"[r5] H-D {m}: own d7 {comp_out[m]['mse_over_var_own_d7']:.6f} -> oracle-amplitude composed "
              f"{comp_out[m]['mse_over_var_composed']:.6f} ({comp_out[m]['gain_pct']:+.2f} %) on {nn} cells "
              f"({100*comp_out[m]['coverage_of_d7_cells']:.1f} % of d7 cells)", flush=True)
    comp_out["reading"] = ("Both arms are re-scored on the SAME restricted cell set (those where the composed series "
                           "is also finite), so the two columns are comparable; the coverage field states the "
                           "denominator against the full d7 cell count.")
    rec["H_D_composition_ceiling"] = comp_out

    # --------------------------------------------- H-E: spatial structure of the shared day-to-day error (the lever)
    spat = {"donors_per_site": a.donors, "per_fold": {}, "bins_km": DIST_BINS_KM}
    pooled_pairs = {i: [[], []] for i in range(len(DIST_BINS_KM) - 1)}
    for f in folds:
        sc = per[f]["scored"]
        mk = per[f]["mask"]["temp_c_mean"]
        # the scored sites' residual anomaly: G1c's error with site and site-month means removed
        err = pred_of(f, "g1c", "tw") - folds_in[f]["obs"]["temp_c_mean"].astype("float64")
        resid = _demean(_demean(err, mk, None, mon), mk, mon, mon)
        # donor pool: labelled sites OUTSIDE the held-out region (fold k reads no region-k label here)
        cand = np.flatnonzero((region_all != f) & np.isfinite(lat_all) & np.isfinite(lon_all))
        obs_all = lab["temp_c_mean"].astype("float64")
        dmask = np.isfinite(obs_all[cand])
        enough = dmask.sum(1) >= 365
        cand = cand[enough]
        dmask = dmask[enough]
        # donor anomaly: observed minus the donor's own site-month climatology (no scored-site label involved)
        dobs = obs_all[cand]
        danom = _demean(_demean(dobs, dmask, None, mon), dmask, mon, mon)
        D = _haversine_km(lat_all[sc], lon_all[sc], lat_all[cand], lon_all[cand])
        order = np.argsort(D, axis=1)[:, :a.donors]
        rows = []
        for i in range(len(sc)):
            js = order[i]
            for j in js:
                both = mk[i] & dmask[j]
                if both.sum() < MIN_DAYS:
                    continue
                x, yv = resid[i][both], danom[j][both]
                if x.std() < 1e-9 or yv.std() < 1e-9:
                    continue
                cval = float(np.corrcoef(x, yv)[0, 1])
                dkm = float(D[i, j])
                b = int(np.digitize(dkm, DIST_BINS_KM) - 1)
                b = min(max(b, 0), len(DIST_BINS_KM) - 2)
                pooled_pairs[b][0].append(cval)
                pooled_pairs[b][1].append(dkm)
                rows.append((dkm, cval))
        if rows:
            dk = np.array([x[0] for x in rows])
            cc = np.array([x[1] for x in rows])
            spat["per_fold"][f] = {"n_pairs": len(rows), "median_distance_km": float(np.median(dk)),
                                  "mean_corr": float(cc.mean()), "median_corr": float(np.median(cc)),
                                  "frac_pairs_corr_gt_0_3": float((cc > 0.3).mean())}
            print(f"[r5] H-E {f}: {len(rows)} site-donor pairs, median corr {np.median(cc):+.3f}, "
                  f"median distance {np.median(dk):.0f} km", flush=True)
    spat["by_distance_bin"] = {}
    for b in range(len(DIST_BINS_KM) - 1):
        cs = np.array(pooled_pairs[b][0])
        if cs.size:
            spat["by_distance_bin"][f"{DIST_BINS_KM[b]:.0f}-{DIST_BINS_KM[b+1]:.0f}km"] = {
                "n_pairs": int(cs.size), "mean_corr": float(cs.mean()), "median_corr": float(np.median(cs)),
                "q90_corr": float(np.quantile(cs, 0.9))}
    allc = np.array([c for b in pooled_pairs for c in pooled_pairs[b][0]])
    spat["n_pairs_total"] = int(allc.size)
    spat["median_corr_all_pairs"] = float(np.median(allc)) if allc.size else None
    spat["reading"] = ("Correlation between a scored site's G1c anomaly residual and the contemporaneous observed "
                       "anomaly of its nearest labelled training-region sites. A profile that rises as distance "
                       "falls means the day-to-day error every arm family shares is spatially structured, so the "
                       "day-resolved observed donor anomaly carries information no round-3 or round-4 arm was "
                       "given: A1 used a MODELLED donor series and X-KNN an observed donor CLIMATOLOGY, neither of "
                       "which can express a given day's regional anomaly. A flat profile kills the mechanism.")
    rec["H_E_spatial_anomaly_transfer"] = spat
    print("[r5] H-E by distance: " + ", ".join(
        f"{k} n={v['n_pairs']} med={v['median_corr']:+.3f}" for k, v in spat["by_distance_bin"].items()), flush=True)

    rec["runtime_s"] = time.time() - t0
    out = Path(a.out)
    sha = _write_atomic(out / "r5_headroom.json", rec)
    print(f"\n[r5] record {out/'r5_headroom.json'}\n[r5] sha256 {sha}\n[r5] {time.time()-t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
