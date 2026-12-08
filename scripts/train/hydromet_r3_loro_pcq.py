#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""LORO-dev fits of the Pc-Q reference (amendment §6: "Pc-Q is the flow-scaled pair with the fold's clean-stop Q̂")
for several folds in one job: the frozen ``Air2StreamQ`` (θ^a4 flow scaling; its own ``set_qhat`` builds θ from the
fold's clean-stop Q̂) and the frozen ``WeightedDOSatRatio`` over its Tw, donors over the schema statics
(``sentinel.hydromet_sota.r3.refs.PcQSchema``). Same folds, donor contract, outputs and rows as Pc.

    SENTINEL_GPUS=8 python -B scripts/train/hydromet_r3_loro_pcq.py --fold R1_northeast --fold R2_southeast

The fold's Q̂ (``scripts/data/hydromet_r3_qhat.py``) must exist; its provenance (clean stop), sha256 and site order
are checked. The pool is loaded once and the GPU is taken only after loading. K4 (lead ruling (c), 2026-12-08): Pc
and Pc-Q share §9's "Pc" line (≈ 1 GPU-h), counted as card-hold time over ``loro/pc`` and ``loro/pcq``; a comparator
is never stopped automatically: past twice the line the job writes a report (``loro/pcq/k4_report.txt``) and
continues (about 3 GPU-h in all is acceptable to the lead). Threads: 4 (lead CPU rule, 2026-12-08).

Fold k (``sentinel.hydromet_sota.r3.loro``, identical for every arm): the frozen ``fit(data, fs, fit_idx, inner_idx)``
takes the fold's fit locations and its early-stopping sonde sites; both are donor candidates (Pc has nothing to stop),
and only locations with >= 365 observed daily means can calibrate, so grab-only locations never become donors. The
scored sites (FINAL train-role sonde sites of region k) are predicted over the train block. DO: the frozen
``WeightedDOSatRatio`` over Pc's Tw, its monthly ratio fitted on the fold's training DO rows.

A development cell (P3-1): every row carries ``extra.pre_review = true`` and the code-pin entry's sha256.
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np

STAGE_REPORT_GPU_MIN = 2 * 1.0 * 60


def stage_minutes(root) -> float:
    """Card-hold minutes of the "Pc" line (Pc and Pc-Q): finished folds by their record, a fold still running (or
    killed) since its start."""
    tot = 0.0
    for f in list(root.parent.joinpath("pc").glob("*/s0/progress.json")) + list(root.glob("*/s0/progress.json")):
        try:
            d = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        done = (f.parent / "DONE").exists() or "started" not in d
        tot += float(d.get("gpu_min", 0.0)) if done else (time.time() - float(d["started"])) / 60
    return tot


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fold", action="append", required=True)
    ap.add_argument("--entry", default=None, help="code-pin entry (default: the latest registered version)")
    a = ap.parse_args()
    from sentinel.core import gpu as GPU
    from sentinel.core import paths
    from sentinel.core.registry import log_result
    from sentinel.core.runlog import TrainingRun
    from sentinel.hydromet_sota.r3 import pins as PINS

    must = [PINS.rel_of(__file__), "$RUNS/hydromet/round3/gates/stop_rule_K2.json"]
    entry_sha, _, entry_row = PINS.verify_entry(a.entry, must_pin=must)
    cfg = json.loads((paths.REPO_ROOT / "configs/hydromet_sota/r3/round3_config.json").read_text())
    bad = [f for f in a.fold if f not in cfg["loro_dev"]["regions"]]
    if bad:
        raise SystemExit(f"unknown folds {bad}")
    root = paths.RUNS_ROOT / "hydromet" / "round3" / "loro" / "pcq"
    qroot = paths.RUNS_ROOT / "hydromet" / "round3" / "qhat"
    noq = [f for f in a.fold if not (qroot / f / "s0" / "DONE").exists()]
    if noq:
        raise SystemExit(f"no clean-stop Q-hat for {noq}: Pc-Q fits after it exists")
    todo = [f for f in a.fold if not (root / f / "s0" / "DONE").exists()]
    if not todo:
        print("[pc] every requested fold is done")
        return 0
    import torch

    from sentinel.hydromet_sota.r3 import pool as P
    from sentinel.hydromet_sota.r3 import refs as R
    from sentinel.hydromet_sota.r3.loro import fold_sets, j_t

    torch.set_num_threads(4)
    pool = P.load_r3_pool()
    d, fs = R.PoolData(pool), R.PoolFS(pool)
    g = None
    for fold in todo:
        rdir = root / fold / "s0"
        rdir.mkdir(parents=True, exist_ok=True)
        used = stage_minutes(root)
        if used >= STAGE_REPORT_GPU_MIN:
            msg = (f"{time.strftime('%F %T %Z')} K4 REPORT: the Pc line (Pc + Pc-Q) has held cards for {used:.0f} min, "
                   f"past twice its declared 60 (lead ruling (c): comparators report, they are not stopped)\n")
            with open(root / "k4_report.txt", "a") as fh:
                fh.write(msg)
            print(msg.strip(), flush=True)
        if g is None:
            g = GPU.acquire_gpu(f"hydromet_r3_loro_pcq_{'_'.join(todo)}", min_free_mb=10000)
            PINS.verify_entry(a.entry, must_pin=must)        # again, after the wait for the card (review F12)
        # K4 ledger (review F13): a fold counts from its start, so a fold killed mid-way is not lost
        (rdir / "progress.json").write_text(json.dumps({"started": time.time(), "gpu_min": 0.0}))
        qhat = _load_qhat(qroot / fold / "s0", pool)
        _fit_fold(a, fold, rdir, pool, d, fs, g, entry_sha, entry_row, log_result, TrainingRun, fold_sets, j_t, R, qhat)
    return 0


def _load_qhat(qdir, pool):
    import hashlib

    info = json.loads((qdir / "qhat_info.json").read_text())
    if info.get("qhat_provenance") != "qhat_clean_stop":
        raise SystemExit(f"{qdir}: Q-hat is not a clean stop")
    if hashlib.sha256((qdir / "qhat_log.npy").read_bytes()).hexdigest() != info["qhat_sha256"]:
        raise SystemExit(f"{qdir}: qhat_log.npy differs from its recorded sha256")
    if json.loads((qdir / "sites.json").read_text()) != list(pool.sites):
        raise SystemExit(f"{qdir}: Q-hat site order differs from the pool's")
    return np.load(qdir / "qhat_log.npy"), info


def _fit_fold(a, fold, rdir, pool, d, fs, g, entry_sha, entry_row, log_result, TrainingRun, fold_sets, j_t, R, qhat):
    t0 = time.time()
    qlog, qinfo = qhat
    run_cfg = {"arm": "pcq", "fold": fold, "seed": 0, "code_pin_entry_sha256": entry_sha,
               "code_pin_entry_row": entry_row, "pre_review": True, "gpu": g, "qhat_sha256": qinfo["qhat_sha256"],
               "frozen": "sentinel.hydromet_sota.physics.Air2StreamQ + WeightedDOSatRatio; donors over the 40 schema "
                         "statics; theta from Air2StreamQ.set_qhat on the fold's clean-stop Q-hat",
               "pc_kwargs": {"k_donors": 10, "iters": 300, "lr": 0.05, "min_obs": 365, "min_calib_nse": 0.5}}
    with TrainingRun("M6-hydromet", f"M6R3/loro_dev_v1 pcq {fold}", config=run_cfg,
                     data=["hydromet_r3_pool", "hydromet_sota_v2 pinned pool"], plan_ref="hydromet_round3_amendment.md §6",
                     iteration="round3-dev", artifacts_dir=str(rdir)) as run:
        fit_idx, es_idx, scored = fold_sets(pool, fold)
        pc = R.PcQSchema(R.schema_attr_cols(pool), qlog, device="cuda", threads=2, **run_cfg["pc_kwargs"])
        pc.fit(d, fs, fit_idx, es_idx)
        tall = np.arange(len(pool.dates))
        do = R.do_head(pc, "pcq").fit(d, fs, fit_idx, es_idx)
        preds = {}
        for name, idx in (("scored", scored), ("es", es_idx)):
            o = pc.predict(d, fs, idx, tall)
            od = do.predict(d, fs, idx, tall)
            preds[name] = {"tw": o["temp_c_mean"], "d7": o["temp_c_7dadm"], "do_mean": od["do_mgl_mean"],
                           "do_min": od["do_mgl_min"]}
            np.savez_compressed(rdir / f"pred_{name}.npz", sites=np.array([pool.sites[i] for i in idx]),
                                dates=np.asarray(pool.dates.values.astype("datetime64[D]")), **preds[name])
        es_jt = j_t(preds["es"], pool, es_idx)
        gpu_min = (time.time() - t0) / 60
        (rdir / "progress.json").write_text(json.dumps({"gpu_min": gpu_min}))
        info = {**run_cfg, "n_fit": int(len(fit_idx)), "n_es": int(len(es_idx)), "n_scored": int(len(scored)),
                "pc_info": pc.info, "do_info": do.info, "es_J_T": es_jt, "gpu_minutes": gpu_min,
                "pool_pins": pool.info["pool_pins"]}
        (rdir / "train_info.json").write_text(json.dumps(info, indent=1, default=str))
        if es_jt is None:
            raise SystemExit("[pcq] no early-stopping site has >= 60 scored days: nothing to register; check the fold")
        log_result(workstream="M6-hydromet", experiment="M6R3/loro_dev_v1", model=f"pcq.{fold}_s0", metric="es_J_T",
                   value=float(es_jt),
                   split="LORO-dev early-stopping groups (train-role, train block; development cell)",
                   n=int(len(es_idx)), artifacts=[str(rdir)],
                   notes="development row before the code review (lead rulings part 3, P3-1); Pc-Q steers nothing on "
                         "these groups (they are donor candidates), so this is a descriptive in-fold figure",
                   extra={"pre_review": True, "code_pin_entry_sha256": entry_sha, "code_pin_entry_row": entry_row,
                          "fold": fold, "seed": 0, "n_donors": pc.info.get("n_donors"),
                          "n_fit": int(len(fit_idx)), "n_scored": int(len(scored))})
        run.metric("es_J_T", float(es_jt))
        (rdir / "DONE").touch()


if __name__ == "__main__":
    sys.exit(main())
