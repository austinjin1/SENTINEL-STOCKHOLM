#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""DG-A checkpoint (lead ruling D4-3, 2026-12-08). It re-projects the R3-A budget line from the budget ledger after
DG-A's first job, and after any later job on request.

**What it reads, and nothing else:**
- `sentinel_runs/microbe/r3a/budget_ledger.jsonl` (every R3-A job's user + sys; `microbe_r3.budget.ledger`);
- the DG-A manifests, for the number of seed steps written.

It fits nothing and reads no label.

**Projection** (six-thread job-hours):
- the R3-A line so far,
- plus the DG-A job-hours per written seed step × the seed steps still to run (part a 57 units × 3, part b
  19 × 3),
- plus R3-A's England fit, counted as two DG-A units (6 seed steps).

The per-step figure counts each unit's preparation, and the preparation of any unit still in progress, so it errs
high.

**Record and exit.** One registry row: experiment `microbe_round3/r3a_reproject`, metric
`r3a_line_projection_job_hours`. Exit code 3 when the projection passes 30: the launcher then stops DG-A, and M3
reports to the lead (D4-3).

This is a reporting script outside the R3-A code pin: it changes no R3-A computation.

    PYTHONPATH=. python -B scripts/eval/microbe_r3_reproject.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from sentinel.core import paths  # noqa: E402

LIMIT = 30.0
TOTAL_STEPS = {"a": 57 * 3, "b": 19 * 3}
ENGLAND_FIT_STEPS = 6


def steps_written(part: str) -> int:
    mp = paths.RUNS_ROOT / "microbe" / "r3a" / "dga" / f"dga_manifest_{part}.json"
    if not mp.is_file():
        return 0
    return sum(len(e.get("seeds", {})) for e in json.loads(mp.read_text())["units"].values())


def main(argv=None) -> int:
    from sentinel.core.registry import log_result
    from sentinel.models.microbe_r3 import budget as BU

    led = BU.ledger(line="r3a")
    lines = BU.ledger_path().read_text().splitlines() if BU.ledger_path().is_file() else []
    rows = [json.loads(x) for x in lines]
    starts = {r["job"]: r for r in rows if r.get("kind") == "start" and "r3a_dga" in r.get("experiment", "")}
    ends = {r["job"]: r for r in rows if r.get("kind") == "end" and r["job"] in starts}
    dga_h = sum(float(r["job_hours_dg2"]) for r in ends.values())
    done = {p: steps_written(p) for p in TOTAL_STEPS}
    n_done = sum(done.values())
    if n_done == 0:
        raise SystemExit("no DG-A seed step is written yet: nothing to project from")
    per_step = dga_h / n_done
    remaining = sum(TOTAL_STEPS.values()) - n_done
    proj = led["job_hours_dg2"] + per_step * (remaining + ENGLAND_FIT_STEPS)
    extra = {"r3a_line_so_far": led["job_hours_dg2"], "open_jobs": led["open_jobs"], "dga_jobs_ended": len(ends),
             "dga_job_hours": dga_h, "seed_steps_written": done, "job_hours_per_seed_step": per_step,
             "seed_steps_remaining": remaining, "england_fit_steps_assumed": ENGLAND_FIT_STEPS, "limit": LIMIT,
             "stop": bool(proj > LIMIT), "rule": "lead ruling D4-3 (2026-12-08)"}
    row = log_result(workstream="M3-microbe", experiment="microbe_round3/r3a_reproject", model="r3a_seqshare_x",
                     metric="r3a_line_projection_job_hours", value=float(proj), split="neon_dev/budget",
                     extra=extra, notes="DG-A checkpoint: R3-A line re-projected from the budget ledger")
    print(json.dumps({"projection": proj, **extra, "row": row["id"]}, indent=1))
    return 3 if proj > LIMIT else 0


if __name__ == "__main__":
    sys.exit(main())
