#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Run the architecture-round-v2 arms (orbit_arch_v2_amendment.md §3; round-3 amendment §2.1-2.2) with resume: the
Atlas queue (``scripts/train/orbitv3_atlas_queue.py``) for ``scripts/train/orbitv2_arm.py``.

Jobs, in order (A0 first: the §3.6 selection needs its validation score):
- ``a0``: units 0-2 x inits 0-2 (9 networks);
- ``a1_c3``, ``a1_c2``, ``a1_c1``: units 0-2 x inits 0-2 (9 networks each).

Each worker runs one network in a subprocess with 4 threads; the arm script locks one card through the shared helper
(``pipeline.setup_gpu``). ``--gpus`` narrows the cards (never GPU 2: the host cap excludes it). Exit code 75 (time
budget reached, checkpoint written) re-runs the same command; any other non-zero code stops that job and is reported.
A claim file ``<job>.claim`` holds the pid of the process running a job, so a second or restarted queue never runs a
job twice; a fresh queue resumes every job without DONE from its checkpoint.

    nohup setsid python -B scripts/train/orbitv2_arm_queue.py --workers 7 --gpus 0,1,3,4,5,6,7 &
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RUN_ROOT = Path(os.environ.get("SENTINEL_RUNS", "/home/bcheng/STOCKHOLM/sentinel_runs")) / "orbit" / "v2"
LOG = RUN_ROOT / "queue"
ARMS = ("a0", "a1_c3", "a1_c2", "a1_c1")
JOBS = [(arm, u, i) for arm in ARMS for u in (0, 1, 2) for i in (0, 1, 2)]
GPUS = None


def _alive(pid: int) -> bool:
    return Path(f"/proc/{pid}").exists()


def run(job) -> dict:
    arm, u, i = job
    env = dict(os.environ, OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4",
               NUMEXPR_NUM_THREADS="4", PYTHONUNBUFFERED="1", PYTHONPYCACHEPREFIX=tempfile.mkdtemp())
    env.pop("SENTINEL_GPUS", None)
    if GPUS:
        env["SENTINEL_GPUS"] = GPUS
    LOG.mkdir(parents=True, exist_ok=True)
    name = f"{arm}_u{u}i{i}"
    out, claim = LOG / f"{name}.log", LOG / f"{name}.claim"
    done = RUN_ROOT / arm / f"u{u}i{i}" / "DONE"
    segments, rc = 0, None
    while True:
        if done.exists():
            return {"job": name, "rc": 0, "segments": segments, "log": str(out), "done": True,
                    "ended": time.strftime("%Y-%m-%dT%H:%M:%S")}
        if claim.exists():
            try:
                pid = int(claim.read_text().split()[0])
            except (ValueError, IndexError):
                pid = -1
            if pid > 0 and _alive(pid):
                time.sleep(60)
                continue
        if rc is not None and rc != 75:
            return {"job": name, "rc": rc, "segments": segments, "log": str(out),
                    "ended": time.strftime("%Y-%m-%dT%H:%M:%S")}
        segments += 1
        with open(out, "a") as fh:
            proc = subprocess.Popen([sys.executable, "-B", "scripts/train/orbitv2_arm.py", "--config",
                                     f"configs/orbit_v2/{arm}.yaml", "--unit", str(u), "--init", str(i)],
                                    cwd=REPO, env=env, stdout=fh, stderr=fh)
            claim.write_text(f"{proc.pid} {time.strftime('%Y-%m-%dT%H:%M:%S')}\n")
            rc = proc.wait()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--only", default=None, choices=list(ARMS), help="run one arm only")
    ap.add_argument("--gpus", default=None, help="narrow the cards, e.g. 0,1,3,4,5,6,7 (never 2)")
    a = ap.parse_args()
    global GPUS
    GPUS = a.gpus
    if GPUS and "2" in GPUS.split(","):
        raise SystemExit("GPU 2 is another user's card: never in the list")
    jobs = [j for j in JOBS if a.only is None or j[0] == a.only]
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        for rec in ex.map(run, jobs):
            print(json.dumps(rec), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
