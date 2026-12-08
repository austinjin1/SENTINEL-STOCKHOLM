# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""The comparator-development CPU ledger (`fledger`; amendment §7 G10; the lead's unit ruling of 2026-12-08)."""
from __future__ import annotations

import json
import time

import pytest

from sentinel.models.bioassess import fledger as LG


def _burn(seconds: float) -> None:
    t = time.process_time()
    x = 0
    while time.process_time() - t < seconds:
        x += 1


def test_entries_count_user_plus_sys_over_six_including_startup(tmp_path):
    path = tmp_path / "ledger.jsonl"
    _burn(0.3)                                                           # "start-up" before the ledger opens
    led = LG.Process("job A", threads=4, path=path)
    _burn(0.2)
    led.entry("unit 1")
    _burn(0.2)
    led.entry("unit 2")
    led.close()
    led.close()                                                          # idempotent
    R = LG.rows(path)
    assert [r["kind"] for r in R] == ["entry", "entry", "close"]
    assert R[0]["includes_startup"] and R[0]["cpu_seconds"] >= 0.45    # process CPU since start, not since open
    assert not R[1]["includes_startup"] and 0.15 <= R[1]["cpu_seconds"] < 1.0
    want = sum(r["cpu_seconds"] for r in R) / 6.0 / 3600.0
    assert LG.total_job_hours(path) == pytest.approx(want)
    assert all(r["threads"] == 4 and r["line"] == LG.LINE for r in R)


def test_stop_at_the_limit_with_flag_and_lead_limit_rows(tmp_path):
    path = tmp_path / "ledger.jsonl"
    path.write_text(json.dumps({"kind": "opening_balance", "line": LG.LINE, "job_hours": LG.LIMIT_JOB_HOURS}) + "\n")
    with pytest.raises(LG.LedgerStop):
        LG.Process("job B", threads=4, path=path)                       # refuses to start at the limit
    assert "STOP and report to the lead" in (tmp_path / "STOP").read_text()
    with open(path, "a") as fh:
        fh.write(json.dumps({"kind": "limit", "line": LG.LINE, "job_hours": 5000, "written_by": "engineer"}) + "\n")
    with pytest.raises(LG.LedgerStop):                                   # only the lead may raise the limit
        LG.check(path)
    with open(path, "a") as fh:
        fh.write(json.dumps({"kind": "limit", "line": LG.LINE, "job_hours": 5000, "written_by": "lead"}) + "\n")
    assert LG.check(path) == pytest.approx(LG.LIMIT_JOB_HOURS)


def test_an_entry_that_crosses_the_limit_stops_the_job(tmp_path):
    path = tmp_path / "ledger.jsonl"
    near = LG.LIMIT_JOB_HOURS - 1e-6
    path.write_text(json.dumps({"kind": "opening_balance", "line": LG.LINE, "job_hours": near}) + "\n")
    led = LG.Process("job C", threads=4, path=path)
    _burn(0.05)
    with pytest.raises(LG.LedgerStop):
        led.entry("unit that crosses")
    other = tmp_path / "other.jsonl"                                       # other lines are not counted
    other.write_text(json.dumps({"kind": "entry", "line": "bioset_ma_gpu", "cpu_seconds": 1e12}) + "\n")
    assert LG.total_job_hours(other) == 0.0


# ------------------------------------------------------------------------------------------------ addendum_09
# Tests that fail if child-process counting, the SIGTERM handler or the exit close is removed.
import os
import signal
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_PRE = ("import sys, time\nsys.path.insert(0, {root!r})\nfrom sentinel.models.bioassess import fledger as LG\n"
        "led = LG.Process('child-test', threads=1, path={path!r})\n")


def _child(code: str, path: Path) -> subprocess.Popen:
    env = {**os.environ, "OMP_NUM_THREADS": "1"}
    return subprocess.Popen([sys.executable, "-B", "-c", _PRE.format(root=str(ROOT), path=str(path)) + code],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)


def test_child_process_cpu_is_counted(tmp_path):
    path = tmp_path / "ledger.jsonl"
    led = LG.Process("parent", threads=1, path=path)
    led.entry("before")
    busy = "import time\nt = time.process_time()\nwhile time.process_time() - t < 0.6: pass\n"
    subprocess.run([sys.executable, "-c", busy], check=True)            # a waited child, like the authors' runner
    led.entry("after the child")
    led.close()
    row = [r for r in LG.rows(path) if r["label"] == "after the child"][0]
    assert row["cpu_seconds"] >= 0.5                                       # RUSAGE_CHILDREN counted


def test_normal_exit_writes_the_closing_entry(tmp_path):
    path = tmp_path / "ledger.jsonl"
    p = _child("t = time.process_time()\nwhile time.process_time() - t < 0.3: pass\n", path)
    assert p.wait(timeout=60) == 0, p.stderr.read()
    close = [r for r in LG.rows(path) if r["kind"] == "close"]
    assert len(close) == 1 and close[0]["label"] == "exit" and close[0]["cpu_seconds"] >= 0.25


def test_sigterm_writes_the_closing_entry(tmp_path):
    path = tmp_path / "ledger.jsonl"
    p = _child("print('ready', flush=True)\nwhile True: time.sleep(0.05)\n", path)
    assert p.stdout.readline().strip() == "ready"
    p.send_signal(signal.SIGTERM)
    rc = p.wait(timeout=60)
    assert rc == 143, (rc, p.stderr.read())                               # the handler's own exit code
    close = [r for r in LG.rows(path) if r["kind"] == "close"]
    assert len(close) == 1 and close[0]["label"] == "SIGTERM"
