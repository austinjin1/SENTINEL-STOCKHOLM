#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""M6 round 5, D4 stage: X-KNN-S — the donor-climatology lookup with donors selected on the EXPANDED attributes.
(Development evidence only; US LORO-dev cells; no England value read; no claim.)

    python -B scripts/eval/hydromet_r5/xknn_s.py --out <dir>        # CPU; add --gpu to take a card

**Why this stage is first among the remaining D4 work.** X-KNN — a lookup table with no fitted model — scored
0.10282337813362369 on the K2 cells, which is **lower than all nine round-4 arms**, G1c included. Under gate G-T
criterion 4 the round-5 arm must beat **X-KNN-S**, the same lookup with donors chosen on the wider attribute set. So
X-KNN-S is not a side control: it is R5-S's real opponent, and it is the cheapest thing in D4 to compute, because it
fits nothing. If widening the attributes helps the lookup as much as it helps the arm, the round has found a better
attribute table rather than a better method, and that is a finding the lead should have before any GBM is refit.

**The rule, taken from the frozen code and not re-invented.** Donors for fold k are that fold's air2stream
calibration candidates with NSE >= 0.5 (`$RUNS/hydromet/round4/donor_phys/calib_<fold>.npz`, the same files round 4
used, each checked by sha256 against its `_info.json`). Attributes are standardised over fold k's donors
(`nanmean`/`nanstd`, zero std -> 1, NaN -> 0 after standardising), exactly as
`models.hydromet.baselines.Air2StreamRegional.fit` does. The prediction for a scored site is the weighted mean of its
`n_d = 10` nearest donors' **observed train-block monthly means**, weights `1 / (d + 0.1)`. Attribute transforms for
the stamped 40 reuse the frozen `r3.train.static_matrix` with its `LOG1P` set, so the 40-attribute configuration is
the frozen rule and nothing else.

**Self-validation.** The 40-attribute configuration must reproduce the registered X-KNN J_T
(`0.10282337813362369`, row `89e24968bd4a`) to within 1e-9. It is asserted, not merely printed: if it fails, the
expanded numbers are a reimplementation artefact and the script exits non-zero before writing anything.

**Configurations**, per lead ruling 01's condition that the D4 configuration is not quietly re-unified:

* `base40` — the stamped 40. The validation case.
* `expanded` — 40 + 44. The **sensitivity**, and the configuration kNN needs, because D4 found a Euclidean donor
  metric is unbalanced by a 17-column subset.
* `expanded_subset` — 40 + 17 (12 monthly soil-water + 5 upstream storage). **Primary for ridge, not for kNN**; run
  here so the comparison exists for both.
* `expanded_perm` — 40 + the 44 permuted across sites under a fixed seed. The information-versus-capacity control.

New columns are log1p-transformed by the same heuristic D3/D4 used (non-negative and max > 1e3), which is stated
rather than inherited: the frozen `LOG1P` set names only columns among the 40.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time

import numpy as np

ENDPOINTS = (("temp_c_mean", "tw"), ("temp_c_7dadm", "d7"))
MODELS = ["c1_B", "free_head_B", "g1c", "g2c", "g1c_ta", "pc", "pcq", "rtd_fixed", "rtd_published"]
N_D = 10
MIN_NSE = 0.5
XKNN_REGISTERED = 0.10282337813362369          # row 89e24968bd4a
EXTRA = (["swc_pc_c%02d" % m for m in range(1, 13)]
         + ["tmp_dc_c%02d" % m for m in range(1, 13)]
         + ["riv_tc_usu", "riv_tc_csu", "lkv_mc_usu", "ria_ha_usu", "ria_ha_csu",
            "dis_m3_pmn", "dis_m3_pmx", "DIST_UP_KM", "DIST_DN_KM",
            "inu_pc_umn", "inu_pc_umx", "inu_pc_ult",
            "gla_pc_use", "wet_pc_ug2", "swc_pc_uyr", "cly_pc_cav", "slt_pc_uav", "soc_th_cav",
            "ele_mt_cmn", "ele_mt_cmx"])
SUBSET = ["swc_pc_c%02d" % m for m in range(1, 13)] + ["riv_tc_usu", "riv_tc_csu", "lkv_mc_usu",
                                                       "ria_ha_usu", "ria_ha_csu"]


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


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu", action="store_true", help="take a card through the lock helper (not needed; CPU is fine)")
    a = ap.parse_args()

    t0 = time.time()
    from pathlib import Path

    import pandas as pd

    from sentinel.core import paths

    gpu = None
    if a.gpu:
        from sentinel.core import gpu as GPU
        gpu = GPU.acquire_gpu("m6_r5_xknn_s", min_free_mb=2000)
        print(f"[xknn-s] GPU {gpu} taken through the lock helper", flush=True)

    r3 = paths.RUNS_ROOT / "hydromet" / "round3"
    r4 = paths.RUNS_ROOT / "hydromet" / "round4"
    man = json.loads((r3 / "gates" / "k2_input_manifest.json").read_text())
    if not man.get("all_ok") or man.get("n_files") != 54:
        raise SystemExit("the K2 input manifest is not all_ok over 54 files")
    want_sha = {(f["model"], f["fold"]): f["sha256"] for f in man["files"]}
    cfg = json.loads((paths.REPO_ROOT / "configs/hydromet_sota/r3/round3_config.json").read_text())
    folds = list(cfg["loro_dev"]["regions"])

    from sentinel.hydromet_sota.gso_mt import data as VD
    from sentinel.hydromet_sota.r3 import k2 as K
    from sentinel.hydromet_sota.r3 import rtd as RT
    from sentinel.hydromet_sota.r3.loro import fold_sets
    from sentinel.hydromet_sota.r3.train import static_matrix

    print("[xknn-s] loading the pinned round-3 pool", flush=True)
    r = RT.load_r3_v2()
    daily = r.v2.daily
    lab = {v: daily[:, :, VD.DAILY.index(k)].astype("float64")
           for v, k in (("temp_c_mean", "T_mean"), ("temp_c_7dadm", "T_7dadm"))}
    months = r.v2.data.dates.month.to_numpy()
    region_all = np.asarray(r.region).astype(str)
    print(f"[xknn-s] pool loaded, {time.time()-t0:.0f}s", flush=True)

    # ---- attribute matrices -------------------------------------------------------------------------------
    base_cols = [c for c in r.static.columns if c != "elev_m"]
    Xb = static_matrix(r.static, base_cols)                       # frozen transform for the stamped 40
    atlas = pd.read_parquet(paths.PROCESSED / "hydromet_sota" / "riveratlas_us_sites.parquet")
    atlas = atlas.drop_duplicates("site_key").set_index("site_key")
    ak = set(atlas.index.astype(str))

    def _resolve(s):
        for c in (s, "USGS-" + s, "USGS-0" + s):
            if c in ak:
                return c
        return None

    mapped = [_resolve(str(s)) for s in r.sites]
    if any(m is None for m in mapped):
        raise SystemExit("the RiverATLAS table does not join every pool site; refusing a partial join")
    have = [c for c in EXTRA if c in atlas.columns]
    if len(have) != len(EXTRA):
        raise SystemExit(f"missing RiverATLAS columns: {[c for c in EXTRA if c not in atlas.columns]}")
    Xe = atlas.reindex(pd.Index(mapped))[have].to_numpy("float64")
    for j in range(Xe.shape[1]):                                  # the stated heuristic for the NEW columns
        col = Xe[:, j]
        if np.isfinite(col).any() and np.nanmin(col) >= 0 and np.nanmax(col) > 1e3:
            Xe[:, j] = np.log1p(np.clip(col, 0, None))
    perm = np.random.default_rng(20261215).permutation(Xe.shape[0])
    sub_idx = [have.index(c) for c in SUBSET]
    SETS = {"base40": Xb,
            "expanded": np.column_stack([Xb, Xe]),
            "expanded_subset": np.column_stack([Xb, Xe[:, sub_idx]]),
            "expanded_perm": np.column_stack([Xb, Xe[perm]])}
    print("[xknn-s] configurations: " + ", ".join(f"{k} ({v.shape[1]} cols)" for k, v in SETS.items()), flush=True)

    # ---- K2 cells -----------------------------------------------------------------------------------------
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
        obs = {v: lab[v][scored] for v, _ in ENDPOINTS}
        folds_in[f] = {"obs": obs}
        per[f] = {"scored": scored, "mask": K.common_masks(obs, preds)}
    var = {}
    for v, _ in ENDPOINTS:
        o = np.concatenate([folds_in[f]["obs"][v][per[f]["mask"][v]] for f in folds])
        var[v] = float(np.var(o))

    # ---- the lookup ---------------------------------------------------------------------------------------
    acc = {name: {v: [0.0, 0] for v, _ in ENDPOINTS} for name in SETS}
    donor_info = {}
    for f in folds:
        cal_p = r4 / "donor_phys" / f"calib_{f}.npz"
        info = json.loads((r4 / "donor_phys" / f"calib_{f}_info.json").read_text())
        if _sha(cal_p) != info["calib_sha256"]:
            raise SystemExit(f"{cal_p.name}: sha256 differs from its _info.json")
        cal = np.load(cal_p)
        cidx = np.asarray(cal["idx"], int)
        if (region_all[cidx] == f).any():
            raise SystemExit(f"fold {f}: a calibration donor lies in the held-out region")
        good = np.isfinite(cal["nse"]) & (cal["nse"] >= MIN_NSE)
        donors = cidx[good]
        sc = per[f]["scored"]
        donor_info[f] = {"n_candidates": int(len(cidx)), "n_donors": int(good.sum()), "n_scored": int(len(sc))}

        clim = {}
        for v, _ in ENDPOINTS:
            y = lab[v][donors]
            c = np.full((len(donors), 13), np.nan)
            for m in range(1, 13):
                sel = months == m
                with np.errstate(all="ignore"):
                    c[:, m] = np.nanmean(np.where(np.isfinite(y[:, sel]), y[:, sel], np.nan), axis=1)
            clim[v] = c

        for name, X in SETS.items():
            Xd = X[donors]
            with np.errstate(all="ignore"):
                mu, sd = np.nanmean(Xd, 0), np.nanstd(Xd, 0)
            sd = np.where(np.isfinite(sd) & (sd > 0), sd, 1.0)
            Dx = np.nan_to_num((Xd - mu) / sd, nan=0.0)
            Qx = np.nan_to_num((X[sc] - mu) / sd, nan=0.0)
            dist = np.sqrt(((Qx[:, None, :] - Dx[None, :, :]) ** 2).sum(-1))
            nn = np.argsort(dist, axis=1)[:, :N_D]
            w = 1.0 / (np.take_along_axis(dist, nn, 1) + 0.1)
            for v, _ in ENDPOINTS:
                cm = clim[v][nn]                                   # (n_scored, N_D, 13)
                ok = np.isfinite(cm)
                ww = np.where(ok, w[:, :, None], 0.0)
                num = (np.where(ok, cm, 0.0) * ww).sum(1)
                den = ww.sum(1)
                monthly = np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0)   # (n_scored, 13)
                pred = monthly[:, months]
                mk = per[f]["mask"][v]
                use = mk & np.isfinite(pred)
                acc[name][v][0] += float(((pred[use] - folds_in[f]["obs"][v][use]) ** 2).sum())
                acc[name][v][1] += int(use.sum())
        print(f"[xknn-s] {f}: {donor_info[f]['n_donors']}/{donor_info[f]['n_candidates']} donors, "
              f"{len(sc)} scored ({time.time()-t0:.0f}s)", flush=True)

    scores = {}
    for name in SETS:
        d = {}
        for v, _ in ENDPOINTS:
            s, n = acc[name][v]
            d[v] = {"mse_over_var": (s / n) / var[v], "n": n}
        d["J_T"] = float(np.mean([d[v]["mse_over_var"] for v, _ in ENDPOINTS]))
        scores[name] = d
        print(f"[xknn-s] {name:>16}: J_T {d['J_T']:.9f}  tw {d['temp_c_mean']['mse_over_var']:.6f}  "
              f"d7 {d['temp_c_7dadm']['mse_over_var']:.6f}", flush=True)

    # ---- self-validation: the 40-attribute case IS the registered X-KNN -------------------------------------
    diff = abs(scores["base40"]["J_T"] - XKNN_REGISTERED)
    print(f"\n[xknn-s] base40 J_T {scores['base40']['J_T']!r} against registered {XKNN_REGISTERED!r}: "
          f"|diff| = {diff:.3e}", flush=True)
    if diff > 1e-9:
        raise SystemExit(
            f"base40 does not reproduce the registered X-KNN J_T to 1e-9 (|diff| = {diff:.3e}). The expanded "
            "numbers would be a reimplementation artefact, so nothing is written.")
    print("[xknn-s] self-validation PASSED: the 40-attribute lookup is the frozen rule", flush=True)

    base = scores["base40"]["J_T"]
    gains = {k: 100.0 * (1 - scores[k]["J_T"] / base) for k in SETS if k != "base40"}
    print("[xknn-s] vs base40: " + ", ".join(f"{k} {v:+.2f} %" for k, v in gains.items()), flush=True)

    out = {"what": "M6 round-5 D4: X-KNN-S, donor-climatology lookup with donors selected on the expanded "
                   "attributes (development cells only; no fit; no claim)",
           "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "gpu_index": gpu, "obs_var": var, "donor_rule": {"n_d": N_D, "min_nse": MIN_NSE,
                                                           "weights": "1/(d+0.1)",
                                                           "standardised_over": "fold k's donors"},
           "donors_per_fold": donor_info, "n_base_attrs": int(Xb.shape[1]), "n_extra_attrs": int(Xe.shape[1]),
           "extra_names": have, "subset_names": SUBSET,
           "self_validation": {"registered_xknn_J_T": XKNN_REGISTERED, "base40_J_T": scores["base40"]["J_T"],
                               "abs_diff": diff, "passed": True, "registered_row": "89e24968bd4a"},
           "scores": scores, "gain_pct_vs_base40": gains,
           "caveat": ("X-KNN-S fits nothing: it is a lookup table, and under G-T criterion 4 it is the arm's "
                      "opponent rather than a baseline to clear. The expanded configuration is kNN's, per lead "
                      "ruling 01: the 17-column subset is ridge's primary and is reported here only for "
                      "comparison. Development cells, re-used; no generalisation is estimated."),
           "runtime_s": time.time() - t0}
    sha = _write_atomic(Path(a.out) / "r5_xknn_s.json", out)
    print(f"\n[xknn-s] record {Path(a.out)/'r5_xknn_s.json'}\n[xknn-s] sha256 {sha}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
