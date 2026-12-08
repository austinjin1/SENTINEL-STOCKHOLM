# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""R3-A budget in six-thread job-hours, two lines (sentinel/models/microbe_r3/budget.py; deviations 03 ruling DG-2;
lead budget ruling MB-1 to MB-3)."""

import json

import pytest

from sentinel.models.microbe_r3 import budget as BU


class _Run:
    def __init__(self):
        self.metrics = {}

    def metric(self, k, v):
        self.metrics[k] = v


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
    f = tmp_path / "runs.jsonl"
    _log(f, [_row("microbe_round3:r3a_dga", 20.0), _row("microbe_round3:ea_prefit:search:P", 100.0),
             _row("microbe_round3:prefit:P:timeout", 99.0), _row("microbe_round3:r3a_x", 99.0, ws="M4-other")])
    assert BU.ledger(f, "r3a")["job_hours_dg2"] == 20.0
    BU.require_headroom(f)                                 # 100 comparator job-hours never stop R3-A
    _log(f, [_row("microbe_round3:r3a_dga", 15.0)])
    with pytest.raises(SystemExit):
        BU.require_headroom(f)
    g = tmp_path / "gpu.jsonl"
    _log(g, [_row("microbe_round3:r3a_fit", 0.1, gpu=2.0)])
    with pytest.raises(SystemExit):
        BU.require_headroom(g)


def test_the_comparator_line_is_counted_apart_and_flags_twice_its_projection(tmp_path):
    f = tmp_path / "runs.jsonl"
    _log(f, [_row("microbe_round3:ea_rdp:neon", 0.1), _row("microbe_round3:ea_prefit:warren:P", 0.2),
             _row("microbe_round3:ea_prefit:search:G", 30.0), _row("microbe_round3:r3a_dga", 5.0)])
    led = BU.ledger(f, "comparators")
    assert led["job_hours_dg2"] == pytest.approx(30.3) and led["jobs"] == 3
    assert BU.comparator_projection(1) == pytest.approx(21.1)
    assert BU.comparator_check(1, f)["report"] is False      # 30.3 <= 2 x 21.1
    assert BU.comparator_check(0, f)["report"] is True       # 30.3 > 2 x 0.3
