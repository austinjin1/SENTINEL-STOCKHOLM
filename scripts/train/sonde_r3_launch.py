#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Run one M1 driver command inside ``TrainingRun``, without editing the driver.

Authority:
- round-3 rulings A7 ("every run is inside TrainingRun");
- `docs/plans/round3/M1_round3_plan.md` §3 D-5;
- `docs/preregistration/sonde_round3_lead_rulings.md` S5 and S6.

The stamped round-v2 drivers (`scripts/train/sonde_v2_*.py`) are 0444 and pinned by stamp row `00643e95cffb`, so
they cannot be edited to add a run log. This launcher wraps a call to one of them:
1. It records the code: `registry.snapshot_code()` plus a byte copy and sha256 of the driver, and the stamped
   round-v2 code snapshot sha256 (`parity.code_snapshot_sha256()`).
2. It runs the driver unchanged, as a child process with this interpreter (`-B`) and the inherited environment.
3. It records the exit code and duration in the run log (`TRAINING_LOG.md` / `logs/training_runs.jsonl`).

It changes nothing that is computed.

Usage:

    python -B scripts/train/sonde_r3_launch.py --name step1_gbm_p3 -- scripts/train/sonde_v2_step1.py --phase gbm
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from sentinel.core import paths  # noqa: E402
from sentinel.core.registry import snapshot_code  # noqa: E402
from sentinel.core.runlog import TrainingRun  # noqa: E402

ENV_KEYS = ("SENTINEL_GPUS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
            "CUDA_VISIBLE_DEVICES")


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    if not cmd or not cmd[0].endswith(".py"):
        raise SystemExit("give the driver script (a .py file under scripts/) and its arguments after --")
    driver = (REPO / cmd[0]).resolve()
    if not driver.is_file() or REPO / "scripts" not in driver.parents:
        raise SystemExit(f"{driver} is not a script under scripts/")
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    dest = paths.RUNS_ROOT / "sonde" / "round3" / "runlog" / f"{stamp}_{a.name}"
    dest.mkdir(parents=True, exist_ok=False)
    snapshot_code(dest)
    shutil.copy2(driver, dest / driver.name)
    from sentinel.models.sonde_v2 import parity
    cfg = {"cmd": [sys.executable, "-B", *cmd], "driver": str(driver.relative_to(REPO)),
           "driver_sha256": _sha(driver), "v2_code_snapshot_sha256": parity.code_snapshot_sha256(),
           "env": {k: os.environ.get(k) for k in ENV_KEYS if os.environ.get(k) is not None},
           "log_dir": str(dest)}
    (dest / "launch.json").write_text(__import__("json").dumps(cfg, indent=1))
    with TrainingRun("M1-sonde", f"sonde_r3_launch/{a.name}", config=cfg,
                     plan_ref="sonde_round3_lead_rulings.md S5/S6; round-3 A7", artifacts_dir=str(dest)) as run:
        t0 = time.time()
        with open(dest / "stdout.log", "w") as fh:
            rc = subprocess.call([sys.executable, "-B", *cmd], cwd=str(REPO), stdout=fh, stderr=subprocess.STDOUT)
        run.metric("exit_code", float(rc))
        run.metric("wall_min", (time.time() - t0) / 60)
        run.note(f"driver {cfg['driver']} sha256 {cfg['driver_sha256'][:16]}…; exit {rc}")
    print(f"exit {rc}; log {dest}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
