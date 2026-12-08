#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""LORO-dev fit of the Pc reference (amendment §6): regional air2stream with its DO ratio, frozen code, donors over
the schema statics (``sentinel.hydromet_sota.r3.refs``).

    SENTINEL_GPUS=8 python -B scripts/train/hydromet_r3_loro_pc.py --fold R1_northeast

Fold k (``sentinel.hydromet_sota.r3.loro``, identical for every arm): the frozen ``fit(data, fs, fit_idx, inner_idx)``
takes the fold's fit locations and its early-stopping sonde sites; both are donor candidates (Pc has nothing to stop),
and only locations with >= 365 observed daily means can calibrate, so grab-only locations never become donors. The
scored sites (FINAL train-role sonde sites of region k) are predicted over the train block. DO: the frozen
``WeightedDOSatRatio`` over Pc's Tw, its monthly ratio fitted on the fold's training DO rows.

A development cell (P3-1): every row carries ``extra.pre_review = true`` and the code-pin entry's sha256. K4: the Pc
stage stops at twice its declared 1 GPU-h (``gates/stop_rule_K2.json``).
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np

STAGE_STOP_GPU_MIN = 2 * 1.0 * 60
EXIT_K4 = 3


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fold", required=True)
    ap.add_argument("--entry", default=None, help="code-pin entry (default: the latest registered version)")
    a = ap.parse_args()
    raise SystemExit("superseded by scripts/train/hydromet_r3_loro_pc_multi.py (re-review of v3, L2): it takes the GPU "
                     "only after loading and re-verifies the entry after the wait")
    from sentinel.core import gpu as GPU
    from sentinel.core import paths
    from sentinel.core.registry import log_result
    from sentinel.core.runlog import TrainingRun
    from sentinel.hydromet_sota.r3 import pins as PINS

    entry_sha, _, entry_row = PINS.verify_entry(
        a.entry, must_pin=[PINS.rel_of(__file__), "$RUNS/hydromet/round3/gates/stop_rule_K2.json"])
    cfg = json.loads((paths.REPO_ROOT / "configs/hydromet_sota/r3/round3_config.json").read_text())
    if a.fold not in cfg["loro_dev"]["regions"]:
        raise SystemExit(f"unknown fold {a.fold}")
    root = paths.RUNS_ROOT / "hydromet" / "round3" / "loro" / "pc"
    rdir = root / a.fold / "s0"
    rdir.mkdir(parents=True, exist_ok=True)
    if (rdir / "DONE").exists():
        print(f"[pc] {rdir} already done")
        return 0
    used = sum(float(json.loads(f.read_text()).get("gpu_min", 0)) for f in root.glob("*/s0/progress.json"))
    if used >= STAGE_STOP_GPU_MIN:
        print(f"[pc] K4: stage GPU time {used:.0f} min >= {STAGE_STOP_GPU_MIN:.0f}: STOP and report", flush=True)
        return EXIT_K4
    g = GPU.acquire_gpu(f"hydromet_r3_loro_pc_{a.fold}", min_free_mb=10000)
    t0 = time.time()
    import torch

    from sentinel.hydromet_sota.r3 import pool as P
    from sentinel.hydromet_sota.r3 import refs as R
    from sentinel.hydromet_sota.r3.loro import fold_sets, j_t

    torch.set_num_threads(6)
    run_cfg = {"arm": "pc", "fold": a.fold, "seed": 0, "code_pin_entry_sha256": entry_sha,
               "code_pin_entry_row": entry_row, "pre_review": True, "gpu": g,
               "frozen": "sentinel.models.hydromet.baselines.Air2StreamRegional + sentinel.hydromet_sota.physics."
                         "WeightedDOSatRatio; donors over the 40 schema statics",
               "pc_kwargs": {"k_donors": 10, "iters": 300, "lr": 0.05, "min_obs": 365, "min_calib_nse": 0.5}}
    with TrainingRun("M6-hydromet", f"M6R3/loro_dev_v1 pc {a.fold}", config=run_cfg,
                     data=["hydromet_r3_pool", "hydromet_sota_v2 pinned pool"], plan_ref="hydromet_round3_amendment.md §6",
                     iteration="round3-dev", artifacts_dir=str(rdir)) as run:
        pool = P.load_r3_pool()
        fit_idx, es_idx, scored = fold_sets(pool, a.fold)
        d, fs = R.PoolData(pool), R.PoolFS(pool)
        pc = R.PcSchema(R.schema_attr_cols(pool), device="cuda", threads=2, **run_cfg["pc_kwargs"])
        pc.fit(d, fs, fit_idx, es_idx)
        tall = np.arange(len(pool.dates))
        do = R.do_head(pc, "pc").fit(d, fs, fit_idx, es_idx)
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
            raise SystemExit("[pc] no early-stopping site has >= 60 scored days: nothing to register; check the fold")
        log_result(workstream="M6-hydromet", experiment="M6R3/loro_dev_v1", model=f"pc.{a.fold}_s0", metric="es_J_T",
                   value=float(es_jt),
                   split="LORO-dev early-stopping groups (train-role, train block; development cell)",
                   n=int(len(es_idx)), artifacts=[str(rdir)],
                   notes="development row before the code review (lead rulings part 3, P3-1); Pc steers nothing on "
                         "these groups (they are donor candidates), so this is a descriptive in-fold figure",
                   extra={"pre_review": True, "code_pin_entry_sha256": entry_sha, "code_pin_entry_row": entry_row,
                          "fold": a.fold, "seed": 0, "n_donors": pc.info.get("n_donors"),
                          "n_fit": int(len(fit_idx)), "n_scored": int(len(scored))})
        run.metric("es_J_T", float(es_jt))
        (rdir / "DONE").touch()
    return 0


if __name__ == "__main__":
    sys.exit(main())
