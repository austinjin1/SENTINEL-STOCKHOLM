# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""M5-F comparator-development CPU ledger (amendment §7, G10: stop and report at 1,100 six-thread job-hours of
comparator development; the lead's unit ruling of 2026-12-08: a job counts (user + sys CPU seconds) / 6 / 3,600).

**What it counts.** Every process of the comparator-development line records its own CPU time, user + sys, and that
of the child processes it has waited for. The line covers:
- the UK comparator units;
- the comparator table;
- the MEMLMc probe and the TabPFN-2.5 / 3.5 runs;
- later, every French comparator job.

**Start-up overhead included.** Each process opens the ledger at start. The first entry it writes covers all its CPU
time since the process started: imports, data loading, featurization. Each later entry covers the time since the
previous entry. The process closes the ledger at normal exit, or on SIGTERM (`timeout`), recording the remainder. A
process killed with SIGKILL loses only its last open interval. Opening and closing balances are both written.

**The stop.** `check()` runs at every open and every entry.
- When the total reaches `LIMIT_JOB_HOURS` it writes `STOP` (a flag file) and raises `LedgerStop`. The job stops, and
  so does every later job, until the lead raises the limit.
- Raising the limit is a dated row of kind `limit` written by the lead, never by this code.
- The flag file names the total and asks for a report to the lead.

**The file.** `$RUNS/bioassess/round3/ledger/comparator_ledger.jsonl`: append-only, one JSON row per entry, written
under an exclusive `flock`. The opening balance (pre-ledger jobs, estimated conservatively from their wall time) is
one row written by `scripts/eval/bioassess_r3_ledger.py`.
"""
from __future__ import annotations

import atexit
import fcntl
import json
import os
import resource
import signal
import socket
import sys
import time
from pathlib import Path

from sentinel.core import paths

LEDGER_DIR = paths.RUNS_ROOT / "bioassess" / "round3" / "ledger"
LEDGER = LEDGER_DIR / "comparator_ledger.jsonl"
STOP_FLAG = LEDGER_DIR / "STOP"
LIMIT_JOB_HOURS = 1100.0
LINE = "comparator_development"


class LedgerStop(RuntimeError):
    """The comparator-development line reached its limit (G10): stop and report to the lead."""


def _cpu_now() -> float:
    a, b = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
    return a.ru_utime + a.ru_stime + b.ru_utime + b.ru_stime


def _append(row: dict, path: Path | None = None, blocking: bool = True) -> bool:
    """Append one row under an exclusive flock. ``blocking=False`` (the SIGTERM path): try for up to 5 s, then give
    up and report it, so a signal that lands while this process holds the lock cannot deadlock it. The loop scripts
    also use `timeout -k`, so a hung process is killed anyway. Returns whether the row was written."""
    path = Path(path) if path is not None else LEDGER
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as fh:
        if blocking:
            fcntl.flock(fh, fcntl.LOCK_EX)
        else:
            for _ in range(50):
                try:
                    fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    time.sleep(0.1)
            else:
                print("ledger: lock busy at SIGTERM; the last interval is not recorded", file=sys.stderr, flush=True)
                return False
        try:
            fh.write(json.dumps(row, default=str) + "\n")
            fh.flush()
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)
    return True


def rows(path: Path | None = None) -> list[dict]:
    path = Path(path) if path is not None else LEDGER
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        if line.strip():
            out.append(json.loads(line))
    return out


def limit(path: Path | None = None) -> float:
    """The current limit: `LIMIT_JOB_HOURS`, or the last `limit` row the lead wrote."""
    lim = LIMIT_JOB_HOURS
    for r in rows(path):
        if r.get("kind") == "limit" and r.get("written_by") == "lead":
            lim = float(r["job_hours"])
    return lim


def total_job_hours(path: Path | None = None, line: str = LINE) -> float:
    """Six-thread job-hours of the line: Σ (user + sys CPU seconds) / 6 / 3,600, plus the opening balance."""
    tot = 0.0
    for r in rows(path):
        if r.get("line") != line:
            continue
        if r.get("kind") in ("entry", "close"):
            tot += float(r["cpu_seconds"]) / 6.0 / 3600.0
        elif r.get("kind") == "opening_balance":
            tot += float(r["job_hours"])
    return tot


def check(path: Path | None = None, line: str = LINE) -> float:
    """Raise `LedgerStop` (and write the STOP flag) once the line has reached its limit. Returns the total."""
    tot, lim = total_job_hours(path, line), limit(path)
    if tot >= lim:
        flag = (Path(path).parent if path is not None else LEDGER_DIR) / "STOP"
        flag.write_text(f"{time.strftime('%Y-%m-%d %H:%M:%S %Z')}: the {line} line reached {tot:.1f} of {lim:.0f} "
                        "six-thread job-hours (G10). STOP and report to the lead.\n")
        print(f"LEDGER STOP: {line} at {tot:.1f} of {lim:.0f} six-thread job-hours; report to the lead",
              file=sys.stderr, flush=True)
        raise LedgerStop(f"{line}: {tot:.1f} >= {lim:.0f} six-thread job-hours (G10)")
    return tot


class Process:
    """The ledger of one process. Open it first thing in ``main``: its first entry covers the start-up time.

        led = Process("bioassess_f_ukdev refs w1", threads=4)      # checks the limit
        ... led.entry("lgbm_full_tuned__nocoords / AREA")           # after each unit; checks the limit
        (closed automatically at exit or on SIGTERM)
    """

    def __init__(self, job: str, *, threads: int, codepin_sha256: str = "", path: Path | None = None,
                 line: str = LINE, extra: dict | None = None):
        self.job, self.threads, self.sha, self.line = job, int(threads), codepin_sha256, line
        self.path = Path(path) if path is not None else LEDGER
        self.extra = dict(extra or {})
        self.t0, self.last_cpu, self.last_wall = time.time(), 0.0, time.time()
        self.closed = False
        check(self.path, line)
        atexit.register(self.close)
        try:
            prev = signal.getsignal(signal.SIGTERM)

            def _term(signum, frame):
                self.close(note="SIGTERM", blocking=False)
                if callable(prev) and prev not in (signal.SIG_DFL, signal.SIG_IGN):
                    prev(signum, frame)
                raise SystemExit(143)

            signal.signal(signal.SIGTERM, _term)
        except ValueError:                                  # not the main thread: atexit only
            pass

    def _row(self, kind: str, label: str) -> dict:
        now_cpu, now_wall = _cpu_now(), time.time()
        row = {"kind": kind, "line": self.line, "job": self.job, "label": label,
               "cpu_seconds": round(now_cpu - self.last_cpu, 3), "wall_seconds": round(now_wall - self.last_wall, 3),
               "threads": self.threads, "pid": os.getpid(), "host": socket.gethostname(),
               "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "codepin_sha256": self.sha,
               "includes_startup": self.last_cpu == 0.0, **self.extra}
        self.last_cpu, self.last_wall = now_cpu, now_wall
        return row

    def entry(self, label: str) -> float:
        _append(self._row("entry", label), self.path)
        return check(self.path, self.line)

    def close(self, note: str = "exit", blocking: bool = True) -> None:
        if self.closed:
            return
        self.closed = True
        _append(self._row("close", note), self.path, blocking=blocking)


__all__ = ["LEDGER", "LIMIT_JOB_HOURS", "LINE", "LedgerStop", "Process", "check", "limit", "rows", "total_job_hours"]
