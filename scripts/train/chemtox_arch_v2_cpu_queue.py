#!/usr/bin/env python
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""The sequential CPU queue for the M4 arch-v2 pool validation — lead ruling 2026-11-14, option
(c): every CPU entry, every declared configuration, every fold; one 6-thread job; nothing cut.

Bounds and reporting, as ruled
------------------------------
* **Bound 106 CPU-hours** of wall clock for this sequential job (measured upper 84.7 h + 25 %
  prediction-and-scoring allowance). At the bound the queue **stops and reports**; it does not
  run on. Resumable: finished (entry, config, fold) cells are skipped on restart.
* **Central estimate 40.6 h**, from the measured default-configuration fit times. The progress file
  tracks cumulative actual hours against the cumulative central and upper estimates of the work
  completed so far, so the lead can see early which way it is tracking.
* Progress in ``$RUNS/chemtox/arch_v2/pool/select/QUEUE_<stamp>/progress.log`` and
  ``status.json`` (rewritten after every cell), disk floor 60 GB checked before every cell.
* Threads: 6 (campaign rule 5), applied to every estimator and to the BLAS/OpenMP environment.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path


def _env_threads(n: int) -> None:
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = str(n)


#: measured per-fit seconds at the default configuration (probe 20261113T163215 / 165734) and at
#: the most expensive configuration (upper sweep 2026-11-13/14); T6 uppers are T1 ratios (assumed)
CENTRAL = {("T1", "r1_monotone_gbm"): 33.9, ("T1", "r2_aft_gbm"): 25.3, ("T1", "r3_multitask_stack_gbm"): 109.6,
           ("T1", "rx_lightgbm"): 63.4, ("T1", "rx_catboost"): 51.2, ("T1", "xgboost_emb"): 40.1,
           ("T1", "rf_emb"): 428.9, ("T1", "lightgbm_noemb"): 3.6,
           ("T6", "r1_monotone_gbm"): 30.9, ("T6", "r2_aft_gbm"): 31.7, ("T6", "r3_multitask_stack_gbm"): 71.9,
           ("T6", "rx_lightgbm_dur"): 52.7, ("T6", "xgboost_emb_dur"): 40.8, ("T6", "rf_emb_dur"): 375.2,
           ("T6", "nearest_duration_carry_forward"): 6.5}
UPPER = {("T1", "r1_monotone_gbm"): 204.8, ("T1", "r2_aft_gbm"): 69.3, ("T1", "r3_multitask_stack_gbm"): 225.2,
         ("T1", "rx_lightgbm"): 204.8, ("T1", "rx_catboost"): 681.6, ("T1", "xgboost_emb"): 109.9,
         ("T1", "rf_emb"): 428.9, ("T1", "lightgbm_noemb"): 21.6,
         ("T6", "r1_monotone_gbm"): 30.9 * 6.04, ("T6", "r2_aft_gbm"): 31.7 * 2.74,
         ("T6", "r3_multitask_stack_gbm"): 71.9 * 2.05, ("T6", "rx_lightgbm_dur"): 52.7 * 3.23,
         ("T6", "xgboost_emb_dur"): 40.8 * 2.74, ("T6", "rf_emb_dur"): 375.2,
         ("T6", "nearest_duration_carry_forward"): 6.5}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tracks", nargs="+", default=["T1", "T6"], choices=["T1", "T6"])
    ap.add_argument("--entries", nargs="*", default=None)
    ap.add_argument("--max-hours", type=float, default=106.0, help="stop-and-report bound (lead ruling)")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    _env_threads(args.threads)

    from sentinel.core import paths
    from sentinel.models.chemtox import arch_v2_driver as D

    t_start = time.perf_counter()
    stamp = time.strftime("%Y%m%dT%H%M%S")
    qdir = D.SELECT_ROOT / f"QUEUE_{stamp}"
    qdir.mkdir(parents=True, exist_ok=False)
    log = open(qdir / "progress.log", "a", buffering=1)

    def say(msg: str) -> None:
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        log.write(line + "\n")

    jobs = D.job_list(args.tracks, entries=args.entries)
    say(f"pid {os.getpid()} threads {args.threads} bound {args.max_hours} h; {len(jobs)} cells "
        f"(entry x config x fold) in declared order; central estimate 40.6 h, measured upper 84.7 h "
        f"(+25 % scoring allowance = the bound)")
    ctx = D.load_context()
    say(f"pins {ctx.pinned['pins_sha256'][:16]} verified; pool {len(ctx.pool)} rows; "
        f"embedding {len(ctx.emb_cols)}-d")

    status = {"pid": os.getpid(), "started": stamp, "bound_hours": args.max_hours, "cells_total": len(jobs),
              "done": 0, "skipped": 0, "failed": 0, "stopped_at_bound": False,
              "actual_hours": 0.0, "central_hours_of_work_done": 0.0, "upper_hours_of_work_done": 0.0,
              "tracking": None, "last": None}

    def write_status() -> None:
        status["actual_hours"] = round((time.perf_counter() - t_start) / 3600, 3)
        c, u = status["central_hours_of_work_done"], status["upper_hours_of_work_done"]
        if c > 0:
            ratio = status["actual_hours"] / c
            status["tracking"] = {"actual_over_central": round(ratio, 2),
                                  "actual_over_upper": round(status["actual_hours"] / u, 2) if u else None,
                                  "reading": "tracking the CENTRE" if ratio <= 1.25 else
                                             "between centre and upper" if status["actual_hours"] <= u else
                                             "ABOVE the measured upper"}
        (qdir / "status.json").write_text(json.dumps(status, indent=1, default=str) + "\n")

    for k, job in enumerate(jobs):
        elapsed_h = (time.perf_counter() - t_start) / 3600
        if elapsed_h >= args.max_hours:
            status["stopped_at_bound"] = True
            say(f"BOUND {args.max_hours} h reached after {k} of {len(jobs)} cells; stopping and reporting")
            break
        free_gb = shutil.disk_usage("/").free / 1e9
        if free_gb < 60:
            say(f"STOP: {free_gb:.1f} GB free on / is below the 60 GB floor (kill rule 6)")
            break
        res = D.run_fold(ctx, track=job["track"], entry=job["entry"], config_index=job["config_index"],
                         fold_name=job["fold"], seed=args.seed, threads=args.threads, say=say)
        status[res["status"]] += 1
        if res["status"] != "skipped":
            key = (job["track"], job["entry"])
            status["central_hours_of_work_done"] += CENTRAL.get(key, 0.0) / 3600
            status["upper_hours_of_work_done"] += UPPER.get(key, 0.0) / 3600
        status["last"] = {**job, **{k2: v for k2, v in res.items() if k2 != "error"}}
        write_status()
        if (k + 1) % 20 == 0 and status["tracking"]:
            say(f"progress {k + 1}/{len(jobs)} cells; actual {status['actual_hours']} h vs central "
                f"{status['central_hours_of_work_done']:.2f} h of work done "
                f"(x{status['tracking']['actual_over_central']}, {status['tracking']['reading']})")
    write_status()
    say(f"queue finished: done {status['done']} skipped {status['skipped']} failed {status['failed']} "
        f"in {status['actual_hours']} h; stopped_at_bound={status['stopped_at_bound']}")
    log.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
