# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""R3-A compute budget in six-thread job-hours (round-3 deviations 03, lead ruling DG-2; amendment §3.8).

**Unit.**
- Each R3-A job counts its CPU time (user + sys, the process and its children) divided by 6, in hours.
- The R3-A total is the sum over every R3-A job.
- Each job records its user + sys, its thread count and its wall time.
- GPU time is counted separately, as card-hold time against 2 GPU-h.

**Two lines (lead budget ruling of 2026-12-08, MB-1 to MB-3).** Each line sums ``metrics.job_hours_dg2`` over the
``TrainingRun`` entries (``logs/training_runs.jsonl``) whose experiment starts with one of its prefixes.
- **R3-A line** (:data:`R3A_PREFIXES`): R3-A's own stages, i.e. embeddings and clusters, nearest-neighbour
  reassignment, SeqBin and the -nn tables, DG-A with its comparator refits, and R3-A's fits and predictions.
  - The automatic kill applies to this line only. :func:`require_headroom` refuses a new R3-A job once it reaches
    35, or once the GPU hold time reaches 2 h.
- **Comparator line** (:data:`COMPARATOR_PREFIXES`): the classifier genus and the Warren recipe, the H3
  comparators.
  - They run in full as published and never trigger R3-A's kill.
  - :func:`comparator_check` compares the line with its projection 0.3 + 20.8·c, where c is fixed at the ids freeze.
    It flags a report to the lead when the line passes twice the projection.
"""

from __future__ import annotations

import json
import resource
import time
from pathlib import Path

CAP = 35.0
GPU_CAP_H = 2.0
R3A_PREFIXES = ("microbe_round3:r3a",)
COMPARATOR_PREFIXES = ("microbe_round3:ea_rdp", "microbe_round3:ea_prefit:search", "microbe_round3:ea_prefit:warren")
LINES = {"r3a": R3A_PREFIXES, "comparators": COMPARATOR_PREFIXES}


def snapshot() -> dict:
    s = resource.getrusage(resource.RUSAGE_SELF)
    c = resource.getrusage(resource.RUSAGE_CHILDREN)
    return {"cpu_s": s.ru_utime + s.ru_stime + c.ru_utime + c.ru_stime, "wall_s": time.time()}


def job_hours(cpu_s: float) -> float:
    return float(cpu_s) / 3600.0 / 6.0


def record(run, start: dict, threads: int, gpu_hold_s: float = 0.0) -> dict:
    """Write user + sys, threads, wall, the DG-2 job-hours and the GPU hold time into the ``TrainingRun``."""
    now = snapshot()
    cpu, wall = now["cpu_s"] - start["cpu_s"], now["wall_s"] - start["wall_s"]
    out = {"cpu_user_sys_s": cpu, "wall_s": wall, "threads": float(threads), "job_hours_dg2": job_hours(cpu),
           "gpu_hold_h": float(gpu_hold_s) / 3600.0}
    for k, v in out.items():
        run.metric(k, v)
    return out


def ledger(log_path: Path | None = None, line: str = "r3a") -> dict:
    """The total of one budget line (``r3a`` or ``comparators``)."""
    from sentinel.core import paths

    prefixes = LINES[line]
    f = Path(log_path) if log_path else paths.REPO_ROOT / "logs" / "training_runs.jsonl"
    total, gpu, n = 0.0, 0.0, 0
    if f.is_file():
        with f.open() as fh:
            for line in fh:
                if "job_hours_dg2" not in line:
                    continue
                r = json.loads(line)
                if r.get("workstream") == "M3-microbe" and str(r.get("experiment", "")).startswith(prefixes):
                    m = r.get("metrics") or {}
                    total += float(m.get("job_hours_dg2", 0.0))
                    gpu += float(m.get("gpu_hold_h", 0.0))
                    n += 1
    return {"line": line, "job_hours_dg2": total, "gpu_hold_h": gpu, "jobs": n}


def require_headroom(log_path: Path | None = None) -> dict:
    """R3-A's automatic kill (MB-1): the R3-A line only."""
    led = ledger(log_path, "r3a")
    if led["job_hours_dg2"] >= CAP or led["gpu_hold_h"] >= GPU_CAP_H:
        raise SystemExit(f"R3-A budget reached ({led}); the kill rule of amendment §3.8 stops R3-A")
    return led


def comparator_projection(c: int) -> float:
    """The comparator line's projection at the ids freeze (MB-2): 0.3 + 20.8·c six-thread job-hours."""
    return 0.3 + 20.8 * int(c)


def comparator_check(c: int, log_path: Path | None = None) -> dict:
    """The comparator line against twice its projection. It never stops anything (MB-2); ``report`` tells the
    caller to report to the lead."""
    led = ledger(log_path, "comparators")
    proj = comparator_projection(c)
    return {**led, "c": int(c), "projection": proj, "report": bool(led["job_hours_dg2"] > 2 * proj)}
