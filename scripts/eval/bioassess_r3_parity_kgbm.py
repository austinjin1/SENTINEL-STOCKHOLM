#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Round-3 parity check K-GBM for SENTINEL-Biota (lead rulings 2026-12-07, M5 "NOW", and A4).

**Status: a POST-HOC, DESCRIPTIVE check on the spent M5-X track.** It is never a re-claim, never a test number, and
never a validation number on a round-3 arm. It uses the M5-X **development** design only:
* X-U: UK <= 2015 training, UK 2016–20 `pool_fit` pseudo-test, leave-one-area-out;
* X-L: NLA 2007/12 + NRSA training, NLA 2017 pseudo-test.

No test row of any block is read.

**The question.** Does the BioSet member `bsx_flat_geo_same` keep its single-model edge against a **tuned** LightGBM
given the same information?
* Same rows: every labelled same-continent training row of the fold, with no row cap.
* Same inputs: Hellinger community, count descriptors, source and method one-hots, and geography (lat, lon,
  elevation). This is the `rf_community_geography` featurizer. BioSet's `geography=True` context is the same
  geography and descriptors.
* Same folds and labels: `folds_dev_v1.json`, variant "same".

**Tuning.** Done once per (block, target) on the training-era rows only: the union of the folds' training ids, which
by the time-out or cycle-out rule contains no pseudo-test row.
* 24 settings: the yaml `gbm` setting, plus 23 seeded random draws (seed 20261207) over the space of the round-3
  plan, R3-2.
* Inner 3-fold CV grouped by region (`ag_eco9`), with early stopping (100 rounds; up to 5,000 trees) on the inner
  fold.
* Selection by mean inner L2.
* Refit on each outer fold's labelled training rows with n_trees = round(1.1 × the mean best iteration).

**Work units.** One LightGBM fit is one unit. Units are resumable, and each process stops before `--max-minutes`
(the 2-hour job rule). Each worker owns a list of targets. `score` runs once, after all units are done.

**Outputs.** `$SENTINEL_RUNS/bioassess/round3/kgbm/`. Registry rows go to experiment `bioassess_round3/parity_kgbm`,
written from this file only, inside `TrainingRun`.

    python -B scripts/eval/bioassess_r3_parity_kgbm.py work --targets X-U:uk_ph,X-U:uk_log10_chloride_mg_l
    python -B scripts/eval/bioassess_r3_parity_kgbm.py score --log
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from sentinel.core import paths
from sentinel.core.registry import file_sha256, log_result
from sentinel.core.runlog import TrainingRun
from sentinel.models.bioassess import xdev as XD
from sentinel.models.bioassess import xtrack as X

WORKSTREAM = "bioassess"
EXPERIMENT = "bioassess_round3/parity_kgbm"
OUT = paths.RUNS_ROOT / "bioassess" / "round3" / "kgbm"
FOLDS_FILE = XD.DEV_DIR / "folds_dev_v1.json"
STORED = XD.DEV_DIR / "preds"
BIOSET = "bsx_flat_geo_same"
N_SETTINGS, SPACE_SEED, INNER_K, MAX_TREES, ES_ROUNDS = 24, 20261207, 3, 5000, 100
SPACE = {"num_leaves": [31, 63, 127, 255], "learning_rate": [0.02, 0.05], "min_child_samples": [10, 20, 50, 100],
         "colsample_bytree": [0.1, 0.2, 0.3, 0.5], "subsample": [0.7, 0.8, 1.0], "reg_lambda": [0.0, 1.0, 10.0],
         "objective": ["regression", "huber"]}
NOTE = ("Round-3 parity check K-GBM (lead rulings 2026-12-07, M5 NOW; A4). POST-HOC DESCRIPTIVE check on the spent "
        "M5-X DEVELOPMENT design (no test row read); never a re-claim and not a validation number on a round-3 arm. "
        "Tuned LightGBM, same rows (all labelled same-continent training rows, no cap), same inputs as BioSet "
        "(community + descriptors + one-hots + geography), same folds.")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def settings() -> list[dict]:
    """Setting 0 = the stamped yaml LightGBM (its tree count replaced by early stopping); 1..23 seeded draws."""
    base = {k: v for k, v in XD.GBM_PARAMS.items() if k not in ("n_estimators", "verbose")}
    base.setdefault("objective", "regression")
    rng = np.random.default_rng(SPACE_SEED)
    out = [base]
    while len(out) < N_SETTINGS:
        s = {k: v[int(rng.integers(len(v)))] for k, v in SPACE.items()}
        s = {**s, "subsample_freq": 1 if s["subsample"] < 1 else 0}
        if s not in out:
            out.append(s)
    return out


def featurizer(block):
    return XD.XFeaturizer(block, numeric=XD.GEO)        # = rf_community_geography (community + desc + one-hots + geo)


def lgbm(setting: dict, n_estimators: int, n_jobs: int):
    import lightgbm as lgb
    return lgb.LGBMRegressor(**setting, n_estimators=n_estimators, random_state=0, n_jobs=n_jobs, verbose=-1,
                             metric="l2")                  # one metric for every objective: early stopping on L2


class Ctx:
    def __init__(self):
        self.S, self.frozen, self.D = XD.load_context()
        self.folds = XD.read_folds(FOLDS_FILE, self.S, self.frozen)
        self.TM = XD.TaxonMatrix(self.D)
        self.cache: dict = {}

    def pool(self, block, target):
        """Training-era rows: union of the block's dev training ids (no pseudo-test row by construction)."""
        ids = pd.Index(sorted(set().union(*[set(fo.train) for fo in self.folds[block]])))
        test_all = set().union(*[set(fo.test) for fo in self.folds[block]])
        if set(ids) & test_all:
            raise AssertionError("tuning pool overlaps a pseudo-test row")
        y = XD.labels(self.D, block, target, ids, "same")
        return ids[np.isfinite(y)], y[np.isfinite(y)]


def unit_path(*parts) -> Path:
    return OUT / "units" / "__".join(p.replace(":", "_").replace("/", "_") for p in parts)


def tune_units(block, target):
    return [(s, k) for s in range(N_SETTINGS) for k in range(INNER_K)]


def run_tune_unit(C: Ctx, block, target, s, k, n_jobs) -> dict:
    from sklearn.model_selection import GroupKFold
    import lightgbm as lgb

    key = ("tune", block, target)
    if key not in C.cache:
        ids, y = C.pool(block, target)
        fz = featurizer(block).fit(C.TM, C.D, ids)
        Xp = fz.transform(C.TM, C.D, ids).astype(np.float32)
        groups = C.D.samples.loc[ids, "ag_eco9"].astype(str).to_numpy()
        splits = list(GroupKFold(n_splits=INNER_K).split(Xp, y, groups))
        C.cache = {key: (Xp, y, splits, len(ids), len(fz.taxa_))}
    Xp, y, splits, n, n_taxa = C.cache[key]
    tr, va = splits[k]
    m = lgbm(settings()[s], MAX_TREES, n_jobs)
    m.fit(Xp[tr], y[tr], eval_set=[(Xp[va], y[va])],
          callbacks=[lgb.early_stopping(ES_ROUNDS, first_metric_only=True, verbose=False)])
    best = int(m.best_iteration_ or MAX_TREES)
    l2 = float(m.best_score_["valid_0"]["l2"])
    return {"block": block, "target": target, "setting": s, "inner_fold": k, "best_iter": best, "l2": l2,
            "n_pool": int(n), "n_taxa": int(n_taxa)}


def chosen(block, target) -> dict | None:
    rows = []
    for s, k in tune_units(block, target):
        f = unit_path("tune", block, target, f"s{s:02d}", f"k{k}").with_suffix(".json")
        if not f.exists():
            return None
        rows.append(json.loads(f.read_text()))
    df = pd.DataFrame(rows)
    agg = df.groupby("setting").agg(l2=("l2", "mean"), best_iter=("best_iter", "mean")).reset_index()
    best = agg.sort_values(["l2", "setting"]).iloc[0]
    return {"setting": int(best["setting"]), "params": settings()[int(best["setting"])],
            "n_trees": max(50, int(round(1.1 * float(best["best_iter"])))), "inner_l2": float(best["l2"]),
            "n_pool": int(df["n_pool"].iloc[0])}


def run_outer_unit(C: Ctx, block, target, fo, ch: dict, n_jobs) -> pd.DataFrame:
    X.assert_fit_ids(XD.keys_of(fo.train), C.S, C.frozen)          # fit guard (M5-X protocol §7)
    y_all = XD.labels(C.D, block, target, fo.train, "same")
    lab = fo.train[np.isfinite(y_all)]
    y = y_all[np.isfinite(y_all)]
    if set(lab) & set(fo.test):
        raise AssertionError("train and test ids overlap")
    fz = featurizer(block).fit(C.TM, C.D, lab)
    m = lgbm(ch["params"], ch["n_trees"], n_jobs)
    m.fit(fz.transform(C.TM, C.D, lab).astype(np.float32), y)
    p = m.predict(fz.transform(C.TM, C.D, fo.test).astype(np.float32))
    return pd.DataFrame({target: p, "fold": fo.g, "n_train": len(lab)}, index=fo.test)


def cmd_work(a) -> int:
    t0 = time.time()
    deadline = t0 + 60 * a.max_minutes
    pairs = [tuple(x.split(":", 1)) for x in a.targets.split(",")]
    (OUT / "units").mkdir(parents=True, exist_ok=True)
    cfg = {"targets": a.targets, "n_jobs": a.n_jobs, "max_minutes": a.max_minutes,
           "script_sha256": file_sha256(Path(__file__)), "folds_sha256": file_sha256(FOLDS_FILE)}
    with TrainingRun(WORKSTREAM, f"{EXPERIMENT}/work", config=cfg, data=["nars_streams", "nars_lakes", "uk_ea_ecology"],
                     plan_ref="LEAD_RULINGS_ROUND3_20261207.md B (M5 NOW: parity check)", iteration="post-hoc",
                     artifacts_dir=str(OUT)) as run:
        C, done, last = Ctx(), 0, 0.0
        for block, target in pairs:
            for s, k in tune_units(block, target):
                f = unit_path("tune", block, target, f"s{s:02d}", f"k{k}").with_suffix(".json")
                if f.exists():
                    continue
                if time.time() + max(last, 60) > deadline:
                    run.note(f"time budget reached after {done} units")
                    log("time budget reached; exit 3")
                    return 3
                u0 = time.time()
                r = run_tune_unit(C, block, target, s, k, a.n_jobs)
                f.write_text(json.dumps(r))
                last, done = time.time() - u0, done + 1
                log(f"tune {block} {target} s{s:02d} k{k} best_iter {r['best_iter']} ({last:.0f}s)")
            ch = chosen(block, target)
            (OUT / "units" / f"chosen__{block}__{target}.json").write_text(json.dumps(ch))
            for fo in C.folds[block]:
                f = unit_path("outer", block, target, fo.g).with_suffix(".parquet")
                if f.exists():
                    continue
                if time.time() + max(last, 60) > deadline:
                    run.note(f"time budget reached after {done} units")
                    log("time budget reached; exit 3")
                    return 3
                u0 = time.time()
                run_outer_unit(C, block, target, fo, ch, a.n_jobs).to_parquet(f)
                last, done = time.time() - u0, done + 1
                log(f"outer {block} {target} {fo.g} ({last:.0f}s)")
        run.metric("units_done_this_chunk", done)
    log("all units of these targets done")
    return 0


def cmd_score(a) -> int:
    from sentinel.models.bioassess import evaluate as EV

    cfg = {"script_sha256": file_sha256(Path(__file__)), "folds_sha256": file_sha256(FOLDS_FILE), "n_boot": a.n_boot}
    with TrainingRun(WORKSTREAM, f"{EXPERIMENT}/score", config=cfg, data=["nars_streams", "nars_lakes", "uk_ea_ecology"],
                     plan_ref="LEAD_RULINGS_ROUND3_20261207.md B (M5 NOW: parity check)", iteration="post-hoc",
                     artifacts_dir=str(OUT)) as run:
        S, frozen, D = XD.load_context()
        folds = XD.read_folds(FOLDS_FILE, S, frozen)
        summary = {"note": NOTE, "blocks": {}}
        for block in a.blocks.split(","):
            ids = pd.Index(np.concatenate([fo.test for fo in folds[block]]))
            region = D.samples.loc[ids, "ag_eco9"].astype(str).to_numpy()
            cluster = D.samples.loc[ids, "location_id"].astype(str).to_numpy()
            bio = pd.read_parquet(STORED / block / f"{BIOSET}__same__s0.parquet").reindex(ids)
            gbm_stored = pd.read_parquet(STORED / block / "gbm_community__same__s0.parquet").reindex(ids)
            rows, P = [], pd.DataFrame(index=ids)
            for t in XD.TARGETS[block]:
                parts = [pd.read_parquet(unit_path("outer", block, t, fo.g).with_suffix(".parquet"))
                         for fo in folds[block]]
                P[t] = pd.concat(parts)[t].reindex(ids)
                y = XD.labels(D, block, t, ids, "same")
                sc = XD.score(y, P[t].to_numpy(float), region, cluster, n_boot=a.n_boot)
                sb = XD.score(y, bio[t].to_numpy(float), region, cluster, n_boot=a.n_boot)
                d = EV.paired_vs(y, bio[t].to_numpy(float), P[t].to_numpy(float), region, cluster,
                                 metric="r2_anomaly", n_boot=a.n_boot)
                d2 = EV.paired_vs(y, P[t].to_numpy(float), gbm_stored[t].to_numpy(float), region, cluster,
                                  metric="r2_anomaly", n_boot=a.n_boot)
                ch = json.loads((OUT / "units" / f"chosen__{block}__{t}.json").read_text())
                rows.append({"target": t, "n": int(sc["n"]), "lgbm_tuned_r2a": sc["r2_anomaly"],
                             "bioset_r2a": sb["r2_anomaly"], "bioset_minus_lgbm": d["diff"],
                             "ci": [d["ci_low"], d["ci_high"]], "lgbm_tuned_minus_stored_gbm": d2["diff"],
                             "ci_vs_stored_gbm": [d2["ci_low"], d2["ci_high"]], "chosen": ch})
                if a.log:
                    common = dict(workstream=WORKSTREAM, experiment=EXPERIMENT, split=f"{block}_dev (M5-X, spent track)",
                                  target=t, n=int(sc["n"]), data_manifests=["nars_streams", "nars_lakes", "uk_ea_ecology"],
                                  artifacts=[str(OUT)], notes=NOTE)
                    log_result(**common, model="LightGBM-tuned[community+geography] (uncapped)", metric="r2_anomaly",
                               value=float(sc["r2_anomaly"]), ci_low=sc["ci"]["r2_anomaly"]["ci_low"],
                               ci_high=sc["ci"]["r2_anomaly"]["ci_high"], is_baseline=True,
                               ci_method=f"location-cluster bootstrap B={a.n_boot}",
                               extra={"chosen_setting": ch, "post_hoc_descriptive": True})
                    log_result(**common, model=f"{BIOSET} - LightGBM-tuned", metric="delta_r2_anomaly_parity",
                               value=float(d["diff"]), ci_low=float(d["ci_low"]), ci_high=float(d["ci_high"]),
                               ci_method=f"paired location-cluster bootstrap B={a.n_boot}",
                               extra={"p_two_sided": float(d["p_value"]), "post_hoc_descriptive": True})
            P.to_parquet(OUT / f"lgbm_tuned__{block}__same__s0.parquet")
            df = pd.DataFrame(rows)
            mean_d = float(df["bioset_minus_lgbm"].mean())
            summary["blocks"][block] = {"per_target": rows, "mean_bioset_minus_lgbm": mean_d,
                                        "rule_K_GBM": ("edge NOT shown against a tuned GBM with the same inputs"
                                                       if mean_d <= 0.002 else "edge survives a tuned GBM (descriptive)")}
            run.metric(f"mean_bioset_minus_lgbm_{block}", mean_d)
            log(block, json.dumps({"mean_bioset_minus_lgbm": round(mean_d, 4)}))
        (OUT / "parity_kgbm_summary.json").write_text(json.dumps(summary, indent=1, default=float))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("work")
    w.add_argument("--targets", required=True, help="comma list of BLOCK:target")
    w.add_argument("--max-minutes", type=float, default=100.0)
    w.add_argument("--n-jobs", type=int, default=6)
    s = sub.add_parser("score")
    s.add_argument("--blocks", default="X-U,X-L")
    s.add_argument("--n-boot", type=int, default=10000)
    s.add_argument("--log", action="store_true")
    a = ap.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "6")
    return cmd_work(a) if a.cmd == "work" else cmd_score(a)


if __name__ == "__main__":
    sys.exit(main())
