#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""M3 round 3, NOW item (a) of ``docs/plans/round3/LEAD_RULINGS_ROUND3_20261207.md`` §B (M3).

The family-G comparator ``xgb_clr_tuned`` (amendment ``microbe_arch_v2_amendment.md`` §6: "the stronger of tuned
and untuned") was stopped by its per-job bound on 2026-11-14T11:37:29Z with 18 of 19 fold shards written (shard
pid 4075296, rc 143, on fold 18 = domain D19; lane-f status file). No file of fold 18 and no registry row exists.

Three steps, in order, each only if the previous one ended with rc 0. Each step runs as a subprocess under
``timeout`` with the bound fixed in ``BOUNDS`` before any output of the step exists:

1. **Fold 18 alone** through the existing runner, unchanged: ``scripts/train/microbe_arch_v2_cv.py --models
   xgb_clr_tuned --shard-folds 18 --families G``. The runner, ``niche.py`` and ``archv2.py`` are hashed into every
   shard of the set and the merge needs one code state, so this script refuses unless the three files hash to the
   values recorded in ``fold00.json`` of the set.
2. **The one merge-and-score step** of the set: ``--models xgb_clr_tuned --merge-shards --families G``. It writes
   the development-LODO rows of the comparator through ``microbe_cv.score_and_log`` inside the runner's own
   ``TrainingRun``.
3. **The GEO power file**, once: ``scripts/eval/microbe_geo_power.py``, authorised at sha256 ``2eeabb69…`` by
   registry row ``ea81ee3cefbb`` "when lane f finishes" (log E42). This script refuses unless the file hashes to
   that value and the output file does not exist yet.

Bounds (lead rule of log E39: "a bound may be re-derived for a unit that has not started, on evidence from outside
that unit, before any of its own output exists"):

* Fold 18 is a new unit. The killed attempt left no file and no metric. The basis is the 18 finished folds of the
  same shard set: 46.4–51.5 min wall and 0.773–0.857 CPU-h each, at one thread (``fold00.json``–``fold17.json``).
  Bound = 1.5 × 51.5 min = 77.3 min, rounded up to **78 min**. Lead rule A8 caps any job at 2 h.
* Merge: earlier merges of this runner took 20–35 s (for example ``archv2_merge_rf_clr_tuned_G.log``). Bound
  **15 min**.
* GEO power file: expected ≤ 5 min and bound 15 min, as declared in log E41 and repeated in row ``ea81ee3cefbb``.
  Bound **15 min**.

This script writes **no registry row** of its own. The merge and the power script write theirs, from script files.
The whole chain is one ``TrainingRun``.

    cd SENTINEL-STOCKHOLM && PYTHONPATH=. python -B scripts/train/microbe_round3_fold18.py
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from sentinel.core import paths  # noqa: E402
from sentinel.core.runlog import TrainingRun  # noqa: E402

PY = sys.executable
RUNNER = "scripts/train/microbe_arch_v2_cv.py"
POWER = "scripts/eval/microbe_geo_power.py"
POWER_SHA256 = "2eeabb69d5cc63df9d3db0d8b2ef3d05e42dd2d86c66a3ad6354c8e37c5719fc"   # row ea81ee3cefbb
POWER_OUT = REPO / "docs" / "preregistration" / "microbe_geo_power.json"
SHARD_DIR = paths.RUNS_ROOT / "microbe" / "cv_archv2" / "lodo" / "_shards" / "xgb_clr_tuned__G"
FOLD = 18
N_FOLDS = 19
OUT = paths.RUNS_ROOT / "microbe" / "round3"
STATUS = OUT / "fold18_chain.status"
BOUNDS_S = {"shard": 78 * 60, "merge": 15 * 60, "power": 15 * 60}
BASIS = ("18 finished folds of the same set: wall 46.4-51.5 min, 0.773-0.857 CPU-h, 1 thread; "
         "bound 1.5 x 51.5 min = 77.3 -> 78 min (lead rule E39; A8 cap 2 h)")


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def status(line: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with open(STATUS, "a") as fh:
        fh.write(f"{_dt.datetime.now(_dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')} {line}\n")


def preflight() -> dict:
    meta0 = json.loads((SHARD_DIR / "fold00.json").read_text())
    pinned = meta0["code_sha256"]
    now = {k: sha256(REPO / k) for k in pinned}
    if now != pinned:
        raise SystemExit(f"code state differs from the shard set: {now} vs {pinned}; the merge would refuse")
    have = sorted(int(p.name[4:6]) for p in SHARD_DIR.glob("fold??.json"))
    if have != [i for i in range(N_FOLDS) if i != FOLD]:
        raise SystemExit(f"expected the 18 folds other than {FOLD}; found {have}")
    if any(SHARD_DIR.glob(f"fold{FOLD:02d}*")):
        raise SystemExit(f"files of fold {FOLD} exist under {SHARD_DIR}; a fold is fitted once")
    if POWER_OUT.exists():
        raise SystemExit(f"{POWER_OUT} exists; the GEO power file is written once")
    if sha256(REPO / POWER) != POWER_SHA256:
        raise SystemExit(f"{POWER} does not hash to the authorised {POWER_SHA256} (row ea81ee3cefbb)")
    return pinned


def step(name: str, cmd: list[str], threads: str, run: TrainingRun) -> int:
    env = {**os.environ, "PYTHONPATH": str(REPO)}
    for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[v] = threads
    full = ["timeout", "--signal=TERM", "--kill-after=60", f"{BOUNDS_S[name]}s", *cmd]
    log = OUT / f"fold18_chain_{name}.log"
    status(f"start {name} bound {BOUNDS_S[name]} s load {os.getloadavg()[0]:.2f} :: {' '.join(cmd)}")
    t0 = time.time()
    with open(log, "a") as fh:
        rc = subprocess.run(full, cwd=REPO, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
    wall = time.time() - t0
    status(f"end {name} rc={rc} wall {wall / 60:.1f} min" + (" (BOUND REACHED: timeout)" if rc in (124, 137) else ""))
    run.metric(f"{name}_rc", rc)
    run.metric(f"{name}_wall_min", wall / 60)
    return rc


def main() -> int:
    pinned = preflight()
    cfg = {"unit": "xgb_clr_tuned family G, lodo, fold 18 (D19), then merge, then GEO power file",
           "bounds_s": BOUNDS_S, "bound_basis": BASIS, "code_sha256": pinned, "power_sha256": POWER_SHA256,
           "authority": "LEAD_RULINGS_ROUND3_20261207 §B M3 NOW; rows ea81ee3cefbb (power), fa48ff4c72bf"}
    status(f"chain start pid {os.getpid()}")
    with TrainingRun("M3-microbe", "microbe_round3:xgb_clr_tuned_G_fold18+merge+geo_power", config=cfg,
                     data=["microbe_wq", "microbe_wq_geo"], iteration="round3",
                     plan_ref="LEAD_RULINGS_ROUND3_20261207 §B M3 (NOW); microbe_arch_v2_amendment §6, §7.3",
                     artifacts_dir=str(OUT)) as run:
        rc = step("shard", [PY, "-B", RUNNER, "--models", "xgb_clr_tuned", "--shard-folds", str(FOLD),
                            "--families", "G"], "1", run)
        if rc != 0 or not (SHARD_DIR / f"fold{FOLD:02d}.json").is_file():
            run.note(f"fold {FOLD} did not finish (rc {rc}); no merge, no power file")
            status("chain failed at shard")
            raise RuntimeError(f"fold {FOLD} shard rc {rc}")
        meta = json.loads((SHARD_DIR / f"fold{FOLD:02d}.json").read_text())
        run.metric("fold18_cpu_hours", meta["cpu_hours"])
        run.metric("fold18_wall_min", meta["wall_s"] / 60)
        rc = step("merge", [PY, "-B", RUNNER, "--models", "xgb_clr_tuned", "--merge-shards", "--families", "G"],
                  "1", run)
        if rc != 0:
            status("chain failed at merge")
            raise RuntimeError(f"merge rc {rc}")
        rc = step("power", [PY, "-B", POWER], "2", run)
        if rc != 0 or not POWER_OUT.is_file():
            status("chain failed at power")
            raise RuntimeError(f"GEO power file rc {rc}")
        run.note(f"GEO power file written: {POWER_OUT.name} sha256 {sha256(POWER_OUT)}")
        status(f"chain done; power file sha256 {sha256(POWER_OUT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
