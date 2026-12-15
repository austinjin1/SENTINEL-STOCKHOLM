#!/usr/bin/env python
"""Re-run ``r3_multitask_stack_gbm`` on FOLD-CLEAN auxiliary rows — the C2 fix (D6, NOW).

CPU only, one sequential job, <= 6 threads, resumable by DONE markers. Chunked with
``--max-hours`` so no job exceeds the 2 h ceiling (ruling A8, no exceptions): the script stops
between cells when the bound is reached and exits 0, and the next invocation resumes.

    python -B scripts/train/chemtox_arch_v3_rerun.py --tracks T1 T6 --max-hours 1.9 --threads 6

Every row is written by :mod:`sentinel.models.chemtox.arch_v3` through ``registry.log_result``
from this script file (rule A7), inside a ``TrainingRun``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("MKL_NUM_THREADS", "6")

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sentinel.core.runlog import TrainingRun                      # noqa: E402
from sentinel.models.chemtox import arch_v2_driver as D           # noqa: E402
from sentinel.models.chemtox import arch_v3 as V3                 # noqa: E402
from sentinel.models.chemtox import arch_v3_aux as AUX            # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tracks", nargs="+", default=["T1", "T6"], choices=["T1", "T6"])
    ap.add_argument("--max-hours", type=float, default=1.9,
                    help="stop between cells once this is reached (A8 ceiling is 2 h)")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--dry-run", action="store_true", help="print the cell list and exit")
    args = ap.parse_args()

    if args.max_hours > 2.0:
        raise SystemExit("A8: no job may exceed 2 h; --max-hours must be <= 2.0")
    if args.threads > 6:
        raise SystemExit("A8: at most 6 CPU threads per job")

    cells = V3.cell_list(tuple(args.tracks))
    V3.RUN_ROOT.mkdir(parents=True, exist_ok=True)
    status_path = V3.RUN_ROOT / "status.json"

    if args.dry_run:
        print(json.dumps({"n_cells": len(cells), "first": cells[:3], "last": cells[-3:],
                          "run_root": str(V3.RUN_ROOT)}, indent=1))
        return 0

    t0 = time.time()
    done = skipped = failed = 0
    fold_reports: dict[str, dict] = {}

    with TrainingRun(
        workstream=V3.WORKSTREAM, experiment=V3.EXPERIMENT,
        config={"arm": V3.ARM, "tracks": args.tracks, "n_cells": len(cells),
                "threads": args.threads, "max_hours": args.max_hours,
                "fix": "C2 per-fold auxiliary rebuild",
                "registered_prediction": V3.PREDICTION},
        data=["chemtox_t1t6_split_v2.parquet:ab71aace46260980a6f011a561c2280f"
              "e0025226978508daa57f96493c5323a3"],
        plan_ref="docs/plans/round3/LEAD_RULINGS_ROUND3_20261207.md#D6",
        artifacts_dir=str(V3.RUN_ROOT),
    ) as run:
        run.note("C2 fix: fold-clean auxiliary rows via arch_v3_aux; pinned readers unchanged")
        ctx = V3.FoldCleanContext(*D.load_context_parts()) if hasattr(D, "load_context_parts") \
            else None
        if ctx is None:
            base = D.load_context()
            ctx = V3.FoldCleanContext(base.pool, base.emb_rep, base.pinned, base.cfg)
        run.note(f"pool rows {len(ctx.pool)}; pins {ctx.pinned['pins_sha256'][:16]}")

        for cell in cells:
            if (time.time() - t0) / 3600.0 >= args.max_hours:
                print(f"BOUND {args.max_hours} h reached after {done + skipped + failed} "
                      f"of {len(cells)} cells; stopping and reporting")
                break
            res = V3.run_cell(ctx, track=cell["track"], config_index=cell["config_index"],
                              fold_name=cell["fold_name"], seed=cell["seed"],
                              threads=args.threads)
            if res["status"] == "done":
                done += 1
            elif res["status"] == "skipped":
                skipped += 1
            else:
                failed += 1
            status_path.write_text(json.dumps(
                {"done": done, "skipped": skipped, "failed": failed, "total": len(cells),
                 "elapsed_h": round((time.time() - t0) / 3600.0, 3)}, indent=1) + "\n")

        # GF: the C2 regression guard, on whatever folds this chunk touched
        for (target, track, fold), (_rows, rep) in ctx._fold_aux.items():
            fold_reports.setdefault(track, {})[fold] = rep
        for track, reps in fold_reports.items():
            try:
                AUX.counters_differ_across_folds(reps)
                run.note(f"{track}: fold-clean auxiliary counts differ across "
                         f"{len(reps)} folds (C2 guard passed)")
            except AUX.FoldLeakError as exc:
                run.note(f"{track}: C2 GUARD FAILED — {exc}")
                raise

        run.metric("cells_done", done)
        run.metric("cells_failed", failed)
        run.note(f"done {done}, skipped {skipped}, failed {failed} of {len(cells)}")

    print(json.dumps({"done": done, "skipped": skipped, "failed": failed,
                      "total": len(cells), "run_root": str(V3.RUN_ROOT)}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
