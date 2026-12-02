#!/usr/bin/env python
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""M4 arch-v2 pool-validation driver for ONE CPU entry x one configuration x the chosen folds.
The shared body lives in ``sentinel.models.chemtox.arch_v2_driver`` (also used by the sequential
queue ``chemtox_arch_v2_cpu_queue.py``); this script is the single-configuration entry point.

Rules enforced by the driver module: rows only through the guard; folds from ``arch_v2_folds``;
configurations from ``arch_v2_grid``; no re-fit of a registered cell; GPU entries refused; a fit
failure registered, never hidden; the T6b fold scored as its own cell. ``--dry-run`` loads, prints
the plan and fits nothing.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time


def _env_threads(n: int) -> None:
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = str(n)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--track", required=True, choices=["T1", "T6"])
    ap.add_argument("--entry", required=True)
    ap.add_argument("--config-index", type=int, default=0)
    ap.add_argument("--folds", nargs="*", default=None, help="fold names (default: every fold of the track)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--max-minutes", type=float, default=110.0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    _env_threads(args.threads)

    from sentinel.models.chemtox import arch_v2_arms as ARMS
    from sentinel.models.chemtox import arch_v2_driver as D
    from sentinel.models.chemtox import arch_v2_grid as GRID
    from sentinel.models.chemtox import arch_v2_harness as H

    t_start = time.perf_counter()
    cfg = ARMS.load_config()
    es = ARMS.entries(cfg, args.track)
    if args.entry not in es:
        print(f"{args.entry!r} is not an entry of {args.track}", file=sys.stderr); return 2
    if es[args.entry].get("gpu"):
        print(f"{args.entry} is a GPU entry; this CPU driver refuses it (§5.7)", file=sys.stderr); return 2
    if args.entry not in H.CPU_ENTRIES[args.track]:
        print(f"{args.entry} is not fitted by this harness", file=sys.stderr); return 2
    n_cfg = len(GRID.grid(args.entry, args.track)) if args.entry in GRID._FAMILY else 1
    if not 0 <= args.config_index < n_cfg:
        print(f"config index {args.config_index} outside the {n_cfg} declared configurations", file=sys.stderr)
        return 2
    if shutil.disk_usage("/").free / 1e9 < 60:
        print("STOP: below the 60 GB disk floor (kill rule 6)", file=sys.stderr); return 2

    ctx = D.load_context()
    folds = list(ctx.folds[args.track])
    if args.folds:
        folds = [f for f in folds if f in set(args.folds)]
    base = D.SELECT_ROOT / args.track / args.entry / f"c{args.config_index:02d}"
    base.mkdir(parents=True, exist_ok=True)
    log = open(base / f"progress_s{args.seed}.log", "a", buffering=1)

    def say(msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True); log.write(line + "\n")

    say(f"pid {os.getpid()} {args.track}/{args.entry} config {args.config_index} seed {args.seed} "
        f"threads {args.threads}; pins {ctx.pinned['pins_sha256'][:16]}; folds {folds}; dry_run={args.dry_run}")
    if args.dry_run:
        for f in folds:
            say(f"plan {f}: {json.dumps(ctx.folds[args.track][f].counts(ctx.pool))}")
        say("dry run: nothing fitted"); return 0
    for f in folds:
        if (time.perf_counter() - t_start) / 60.0 >= args.max_minutes:
            say(f"bound reached before {f}; stopping"); break
        D.run_fold(ctx, track=args.track, entry=args.entry, config_index=args.config_index,
                   fold_name=f, seed=args.seed, threads=args.threads, say=say)
    say(f"done in {(time.perf_counter() - t_start) / 60:.1f} min")
    log.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
