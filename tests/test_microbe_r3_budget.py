# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""R3-A budget in six-thread job-hours, two lines (sentinel/models/microbe_r3/budget.py; deviations 03 ruling DG-2;
lead budget ruling MB-1 to MB-3; R3-A review F4 and F14). Every ledger here lives in tmp_path."""

import json
import time

import pytest

from sentinel.models.microbe_r3 import budget as BU


class _Run:
    def __init__(self):
        self.metrics, self.notes = {}, []

    def metric(self, k, v):
        self.metrics[k] = v

    def note(self, t):
        self.notes.append(t)


def _log(f, rows):
    with f.open("a") as fh:
        fh.write("".join(json.dumps(r) + "\n" for r in rows))


def _row(exp, h, ws="M3-microbe", gpu=0.0):
    return {"workstream": ws, "experiment": exp, "metrics": {"job_hours_dg2": h, "gpu_hold_h": gpu}}


def test_job_hours_are_cpu_time_over_six():
    assert BU.job_hours(6 * 3600) == 1.0
    r = _Run()
    out = BU.record(r, {"cpu_s": BU.snapshot()["cpu_s"] - 36.0, "wall_s": BU.snapshot()["wall_s"] - 10.0}, threads=4)
    assert out["job_hours_dg2"] == pytest.approx(36.0 / 3600 / 6, rel=0.2) and r.metrics["threads"] == 4.0


def test_the_r3a_line_alone_carries_the_kill(tmp_path):
    f, lf = tmp_path / "runs.jsonl", tmp_path / "ledger.jsonl"
    _log(f, [_row("microbe_round3:r3a_dga", 20.0), _row("microbe_round3:ea_prefit:search:P", 100.0),
             _row("microbe_round3:prefit:P:timeout", 99.0), _row("microbe_round3:r3a_x", 99.0, ws="M4-other")])
    led = BU.ledger(f, "r3a", ledger_file=lf)
    assert led["job_hours_dg2"] == 20.0 and led["line"] == "r3a"          # F14: the field names the line
    BU.require_headroom(f, ledger_file=lf)                # 100 comparator job-hours never stop R3-A
    _log(f, [_row("microbe_round3:r3a_dga", 15.0)])
    with pytest.raises(SystemExit):
        BU.require_headroom(f, ledger_file=lf)
    g = tmp_path / "gpu.jsonl"
    _log(g, [_row("microbe_round3:r3a_fit", 0.1, gpu=2.0)])
    with pytest.raises(SystemExit):
        BU.require_headroom(g, ledger_file=lf)


def test_the_comparator_line_is_counted_apart_and_flags_twice_its_projection(tmp_path):
    f, lf = tmp_path / "runs.jsonl", tmp_path / "ledger.jsonl"
    _log(f, [_row("microbe_round3:ea_rdp:neon", 0.1), _row("microbe_round3:ea_prefit:warren:P", 0.2),
             _row("microbe_round3:ea_prefit:search:G", 30.0), _row("microbe_round3:r3a_dga", 5.0)])
    led = BU.ledger(f, "comparators", ledger_file=lf)
    assert led["job_hours_dg2"] == pytest.approx(30.3) and led["jobs"] == 3
    assert BU.comparator_projection(1) == pytest.approx(21.1)
    assert BU.comparator_check(1, f, ledger_file=lf)["report"] is False
    assert BU.comparator_check(0, f, ledger_file=lf)["report"] is True


def test_f4_a_failing_job_is_still_charged(tmp_path):
    """R3-A review F4 (failing before the fix): only successful jobs were charged."""
    lf = tmp_path / "ledger.jsonl"
    r = _Run()
    with pytest.raises(RuntimeError):
        with BU.Charge("microbe_round3:r3a_dga:a", threads=4, timeout_s=6900, run=r, path=lf):
            t0 = time.process_time()
            while time.process_time() - t0 < 0.2:          # burn a little CPU
                pass
            raise RuntimeError("synthetic failure")
    rows = [json.loads(x) for x in lf.read_text().splitlines()]
    assert [x["kind"] for x in rows] == ["start", "end"] and rows[1]["status"].startswith("failed")
    led = BU.ledger(tmp_path / "none.jsonl", "r3a", ledger_file=lf)
    assert led["jobs"] == 1 and led["job_hours_dg2"] > 0 and led["open_jobs"] == 0
    assert "cpu_user_sys_s" in r.metrics and r.metrics["ledger_job"] == 1.0


def test_f4_a_job_killed_outright_is_charged_conservatively(tmp_path):
    lf = tmp_path / "ledger.jsonl"
    _log(lf, [{"job": "j1", "kind": "start", "experiment": "microbe_round3:r3a_dga:a", "threads": 4,
               "timeout_s": 6900, "wall0": 1000.0}])
    led = BU.ledger(tmp_path / "none.jsonl", "r3a", ledger_file=lf, now=1000.0 + 3600)
    assert led["open_jobs"] == 1 and led["job_hours_dg2"] == pytest.approx(3600 * 4 / 6 / 3600)
    led2 = BU.ledger(tmp_path / "none.jsonl", "r3a", ledger_file=lf, now=1000.0 + 10 ** 6)
    assert led2["job_hours_dg2"] == pytest.approx(6900 * 4 / 6 / 3600)     # capped at the timeout
