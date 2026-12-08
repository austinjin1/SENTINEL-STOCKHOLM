# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""R3-A compute budget in six-thread job-hours (round-3 deviations 03, lead ruling DG-2; budget ruling MB-1 to MB-3;
R3-A review F4 and F14).

**Unit.**
- Each job counts its CPU time (user + sys, the process and its children) divided by 6, in hours.
- Each job records its user + sys, its thread count and its wall time.
- GPU time is counted separately, as card-hold time.

**Two lines.**
- **R3-A** (:data:`R3A_PREFIXES`): embeddings and clusters, nearest-neighbour reassignment, SeqBin and the -nn
  tables, DG-A with its comparator refits, and R3-A's fits and predictions.
  - The automatic kill applies to this line only. :func:`require_headroom` refuses a new job at 35 job-hours or
    2 GPU-h.
- **Comparators** (:data:`COMPARATOR_PREFIXES`): the classifier genus and the Warren recipe. Never a kill.
  - :func:`comparator_check` flags a report when this line passes twice 0.3 + 20.8·c.

**Every started job is charged (F4).** :class:`Charge` wraps a job:
1. It writes a start row to the budget ledger (``budget_ledger.jsonl``) before any work.
2. It turns SIGTERM and SIGHUP into ``SystemExit``.
3. It writes the end row in ``finally``, so a failed or interrupted job is charged its real CPU time.

A start row with no end row (a job killed outright, or the host lost) is charged conservatively: wall time so far,
capped at the job's timeout, × threads / 6. Jobs that ran before the ledger existed are read from their
``TrainingRun`` metrics.
"""

from __future__ import annotations

import json
import os
import resource
import signal
import socket
import time
import uuid
from pathlib import Path

CAP = 35.0
GPU_CAP_H = 2.0
R3A_PREFIXES = ("microbe_round3:r3a",)
COMPARATOR_PREFIXES = ("microbe_round3:ea_rdp", "microbe_round3:ea_prefit:search", "microbe_round3:ea_prefit:warren")
LINES = {"r3a": R3A_PREFIXES, "comparators": COMPARATOR_PREFIXES}


def ledger_path() -> Path:
    from sentinel.core import paths

    return paths.RUNS_ROOT / "microbe" / "r3a" / "budget_ledger.jsonl"


def snapshot() -> dict:
    s = resource.getrusage(resource.RUSAGE_SELF)
    c = resource.getrusage(resource.RUSAGE_CHILDREN)
    return {"cpu_s": s.ru_utime + s.ru_stime + c.ru_utime + c.ru_stime, "wall_s": time.time()}


def job_hours(cpu_s: float) -> float:
    return float(cpu_s) / 3600.0 / 6.0


def record(run, start: dict, threads: int, gpu_hold_s: float = 0.0) -> dict:
    """User + sys, threads, wall, the DG-2 job-hours and the GPU hold time, as ``TrainingRun`` metrics."""
    now = snapshot()
    cpu, wall = now["cpu_s"] - start["cpu_s"], now["wall_s"] - start["wall_s"]
    out = {"cpu_user_sys_s": cpu, "wall_s": wall, "threads": float(threads), "job_hours_dg2": job_hours(cpu),
           "gpu_hold_h": float(gpu_hold_s) / 3600.0}
    if run is not None:
        for k, v in out.items():
            run.metric(k, v)
    return out


def _append(path: Path, rec: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as fh:
        fh.write(json.dumps(rec) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


class Charge:
    """``with Charge(experiment, threads, timeout_s, run=run): …`` — start row, signal handling, end row in
    ``finally``."""

    def __init__(self, experiment: str, threads: int, timeout_s: float, run=None, gpu_hold_s=None,
                 path: Path | None = None):
        self.experiment, self.threads, self.timeout_s, self.run = experiment, int(threads), float(timeout_s), run
        self.path = Path(path) if path else ledger_path()
        self.job = uuid.uuid4().hex[:12]
        self.gpu_hold_s = gpu_hold_s
        self._old = {}

    def __enter__(self):
        def _raise(signum, frame):
            raise SystemExit(f"signal {signum} during {self.experiment}")

        for sig in (signal.SIGTERM, signal.SIGHUP):
            self._old[sig] = signal.signal(sig, _raise)
        self.start = snapshot()
        _append(self.path, {"job": self.job, "kind": "start", "experiment": self.experiment, "threads": self.threads,
                            "timeout_s": self.timeout_s, "wall0": self.start["wall_s"], "pid": os.getpid(),
                            "host": socket.gethostname()})
        if self.run is not None:
            self.run.note(f"budget ledger job {self.job}")
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            gpu = self.gpu_hold_s() if callable(self.gpu_hold_s) else (self.gpu_hold_s or 0.0)
            out = record(self.run, self.start, self.threads, gpu)
            _append(self.path, {"job": self.job, "kind": "end", "experiment": self.experiment, **out,
                                "status": "ok" if exc_type is None else f"failed: {exc_type.__name__}"})
            if self.run is not None:
                self.run.metric("ledger_job", 1.0)
        finally:
            for sig, h in self._old.items():
                signal.signal(sig, h)
        return False


def ledger(log_path: Path | None = None, line: str = "r3a", *, ledger_file: Path | None = None,
           now: float | None = None) -> dict:
    """The total of one budget line: ended jobs at their CPU time, open jobs conservatively, and legacy jobs (before
    the ledger) from their ``TrainingRun`` metrics."""
    from sentinel.core import paths

    prefixes = LINES[line]
    total, gpu, n, n_open = 0.0, 0.0, 0, 0
    lf = Path(ledger_file) if ledger_file else ledger_path()
    starts, ends = {}, {}
    if lf.is_file():
        with lf.open() as fh:
            for raw in fh:
                r = json.loads(raw)
                if not str(r.get("experiment", "")).startswith(prefixes):
                    continue
                (starts if r.get("kind") == "start" else ends)[r["job"]] = r
    now = time.time() if now is None else now
    for job, st in starts.items():
        if job in ends:
            total += float(ends[job]["job_hours_dg2"])
            gpu += float(ends[job].get("gpu_hold_h", 0.0))
        else:                                              # killed outright or still running: charge conservatively
            total += min(max(now - float(st["wall0"]), 0.0), float(st["timeout_s"])) * float(st["threads"]) / 6 / 3600
            n_open += 1
        n += 1
    f = Path(log_path) if log_path else paths.REPO_ROOT / "logs" / "training_runs.jsonl"
    if f.is_file():                                        # legacy jobs, recorded before the ledger existed
        with f.open() as fh:
            for raw in fh:
                if "job_hours_dg2" not in raw:
                    continue
                r = json.loads(raw)
                m = r.get("metrics") or {}
                if r.get("workstream") == "M3-microbe" and str(r.get("experiment", "")).startswith(prefixes) \
                        and "ledger_job" not in m:
                    total += float(m.get("job_hours_dg2", 0.0))
                    gpu += float(m.get("gpu_hold_h", 0.0))
                    n += 1
    return {"line": line, "job_hours_dg2": total, "gpu_hold_h": gpu, "jobs": n, "open_jobs": n_open}


def require_headroom(log_path: Path | None = None, *, ledger_file: Path | None = None) -> dict:
    """R3-A's automatic kill (MB-1): the R3-A line only."""
    led = ledger(log_path, "r3a", ledger_file=ledger_file)
    if led["job_hours_dg2"] >= CAP or led["gpu_hold_h"] >= GPU_CAP_H:
        raise SystemExit(f"R3-A budget reached ({led}); the kill rule of amendment §3.8 stops R3-A")
    return led


def comparator_projection(c: int) -> float:
    """The comparator line's projection at the ids freeze (MB-2): 0.3 + 20.8·c six-thread job-hours."""
    return 0.3 + 20.8 * int(c)


def comparator_check(c: int, log_path: Path | None = None, *, ledger_file: Path | None = None) -> dict:
    """The comparator line against twice its projection; it never stops anything (MB-2)."""
    led = ledger(log_path, "comparators", ledger_file=ledger_file)
    proj = comparator_projection(c)
    return {**led, "c": int(c), "projection": proj, "report": bool(led["job_hours_dg2"] > 2 * proj)}
