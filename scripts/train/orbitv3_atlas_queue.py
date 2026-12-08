#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Run the SatWQ-Atlas networks of amendment §2.3 / §8 with resume (lead messages 2026-12-08: any card the lock helper
gives among the host cap 0, 1, 3-9 — never GPU 2 — in ≤ 2 h segments with 4 threads).

Jobs, in order:
- ``main``: units 0-2 × inits 0-2 (9 networks);
- ``a_a``, ``a_b``, ``a_c``: unit 0 × inits 0-2 (3 networks each).

(A-d) needs no job: the ``main`` unit-0 networks write ``preds_view_a_off.npz`` (O13).

Each worker runs ``scripts/train/orbitv3_atlas.py`` in a subprocess with 4 threads.
The training script locks one card through ``sentinel.core.gpu``. Exit code 75 (budget reached, checkpoint
written) re-runs the same command; any other non-zero code stops that job and is reported. ``--workers`` is the
number of GPUs used at once (default 3).

    nohup setsid python -B scripts/train/orbitv3_atlas_queue.py [--workers 3] [--only main] &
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
LOG = Path(os.environ.get("SENTINEL_RUNS", "/home/bcheng/STOCKHOLM/sentinel_runs")) / "orbit" / "v3" / "atlas" / "queue"
JOBS = [("main", u, i) for u in (0, 1, 2) for i in (0, 1, 2)] + \
       [(v, 0, i) for v in ("a_a", "a_b", "a_c") for i in (0, 1, 2)]


RUN_ROOT = LOG.parent
GPUS = None


def _alive(pid: int) -> bool:
    return Path(f"/proc/{pid}").exists()


def run(job) -> dict:
    """Run one network to completion. A claim file ``<job>.claim`` holds the pid of the process running it, so a second
    queue (or a restarted one) never runs a job twice: it waits while that pid is alive and resumes the job after it
    exits with 75."""
    v, u, i = job
    env = dict(os.environ, OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4",
               NUMEXPR_NUM_THREADS="4", PYTHONUNBUFFERED="1", PYTHONPYCACHEPREFIX=tempfile.mkdtemp())
    env.pop("SENTINEL_GPUS", None)          # the lock helper's host cap decides (GPU 2 is never in it; lead 2026-12-08)
    if GPUS:
        env["SENTINEL_GPUS"] = GPUS         # a narrower list on the lead's instruction (it can only narrow the cap)
    LOG.mkdir(parents=True, exist_ok=True)
    name = f"{v}_u{u}i{i}"
    out, claim = LOG / f"{name}.log", LOG / f"{name}.claim"
    done = RUN_ROOT / v / f"u{u}i{i}" / "DONE"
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
            proc = subprocess.Popen([sys.executable, "-B", "scripts/train/orbitv3_atlas.py", "--variant", v,
                                     "--unit", str(u), "--init", str(i)], cwd=REPO, env=env, stdout=fh, stderr=fh)
            claim.write_text(f"{proc.pid} {time.strftime('%Y-%m-%dT%H:%M:%S')}\n")
            rc = proc.wait()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--only", default=None, help="run one variant only")
    ap.add_argument("--gpus", default=None, help="narrow the cards, e.g. 0,1,3,4,5,6,7 (lead message 2026-12-08)")
    a = ap.parse_args()
    global GPUS
    GPUS = a.gpus
    jobs = [j for j in JOBS if a.only is None or j[0] == a.only]
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        for rec in ex.map(run, jobs):
            print(json.dumps(rec), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
