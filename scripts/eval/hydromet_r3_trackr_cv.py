#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Score track R's pre-registered CV cell ``M6R/cv_v1`` (protocol §10 of the frozen ``hydromet_protocol.md``),
as authorised by the round-3 lead rulings of 2026-12-07 (section B, M6: "Score Track R (M6R/cv_v1) on CPU").

    python -B scripts/eval/hydromet_r3_trackr_cv.py [--dry]

This is a thin wrapper that holds the ``TrainingRun`` record (lead ruling A7) and calls the **frozen** scorer
``scripts/eval/hydromet_score.py`` as a subprocess, unchanged, with the command fixed in protocol §10 and the
handoff: ``--track-r cv --primary`` over every ``trackr_*`` prediction directory except the ``trackr_*_full_*`` refits
(never in the track-R family: delta re-review D4), comparators fixed by
``docs/preregistration/hydromet_track_r_comparators.json``, primary family ``ealstm`` and ``ealstm_gbmblend``
(Holm over 8). The registry rows are written by the frozen scorer itself (its own code record), under experiment
``M6R/cv_v1``. Threads: OMP/MKL/OpenBLAS = 6 (the frozen scorer's ``env_threads(8)`` keeps the smaller value).
The CV cell is descriptive (its val-role × val-block part was used in six selection cycles); it carries no claim.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

FOLDS_SHA = "142341a9d0379f2b50c90bdc72508cce8aa24d78d79db855aba9f1065f92a6c8"
COMP = "docs/preregistration/hydromet_track_r_comparators.json"
SCORER = "scripts/eval/hydromet_score.py"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry", action="store_true", help="print the command and the checks; do not score")
    a = ap.parse_args()
    from sentinel.core import paths
    from sentinel.core.registry import file_sha256
    from sentinel.core.runlog import TrainingRun

    from sentinel.models.hydromet import tracks as TR

    repo, runs = paths.REPO_ROOT, paths.RUNS_ROOT / "hydromet"
    body = TR.load_folds()           # re-derives the canonical body sha256 and refuses any mismatch (frozen check)
    if body["sha256"] != FOLDS_SHA:
        raise SystemExit("track-R fold file is not the frozen one")
    dirs = sorted(d for d in runs.glob("trackr_R*") if d.is_dir() and "_full_" not in d.name)
    missing = [d.name for d in dirs if not (d / "predictions" / ".done").exists()]
    if len(dirs) != 42 or missing:
        raise SystemExit(f"expected 42 finished fold directories (6 folds x base, ealstm s0-2, gbmbag s0-2); got "
                         f"{len(dirs)}, unfinished {missing}")
    out = runs / "round3" / "trackr_cv_v1"
    if (out / "summary_val_val.csv").exists():
        raise SystemExit(f"{out} already holds a scored CV cell; M6R/cv_v1 is scored once")
    cmd = [sys.executable, "-B", str(repo / SCORER), "--config", str(repo / "configs" / "hydromet" / "common.yaml"),
           "--track-r", "cv", "--block", "val", "--roles", "val", "--primary", "--comparators", str(repo / COMP),
           "--models", "ealstm,ealstm_gbmblend", "--register", "--experiment", "M6R/cv_v1", "--out", str(out),
           "--predictions", *[str(d / "predictions") for d in dirs]]
    cfg = {"scorer": f"{SCORER} sha256 {file_sha256(repo / SCORER)}", "comparators": f"{COMP} sha256 "
           f"{file_sha256(repo / COMP)}", "folds_sha256": FOLDS_SHA, "n_prediction_dirs": len(dirs),
           "family": "ealstm, ealstm_gbmblend (Holm over 8)", "excluded": "trackr_*_full_* (D4)",
           "experiment": "M6R/cv_v1", "threads": 6}
    print(json.dumps(cfg, indent=1))
    if a.dry:
        print(" ".join(cmd[:20]), "...")
        return 0
    env = {**os.environ, "OMP_NUM_THREADS": "6", "MKL_NUM_THREADS": "6", "OPENBLAS_NUM_THREADS": "6"}
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with TrainingRun("M6-hydromet", "M6R/cv_v1 (track R CV scoring)", config=cfg,
                     data=["sonde_daily", "track-R fold predictions (42 dirs)"],
                     plan_ref="docs/plans/round3/LEAD_RULINGS_ROUND3_20261207.md §B M6; hydromet_protocol.md §10",
                     iteration="round3", artifacts_dir=str(out)) as run:
        rc = subprocess.run(cmd, cwd=str(repo), env=env).returncode
        run.metric("rc", rc)
        run.metric("minutes", (time.time() - t0) / 60)
        if rc != 0:
            raise RuntimeError(f"frozen scorer exited rc {rc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
