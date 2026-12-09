# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""K2's input manifest (``sentinel.hydromet_sota.r3.k2_manifest``; lead ruling M3, 2026-12-08). Synthetic files and
registry rows only. On code-pin v10 these tests fail: neither the manifest nor its gate exists there, and v10's K2
path reads any inputs."""

import datetime as dt
import json
import os
from pathlib import Path

import numpy as np
import pytest

from sentinel.hydromet_sota.r3 import k2_manifest as KM

MODELS, FOLDS = ["c1_B", "g1c"], ["R1_northeast", "R2_southeast"]
T0 = dt.datetime(2026, 12, 8, 12, 0, tzinfo=dt.timezone.utc)


def _tree(tmp_path):
    rows = []
    for m in MODELS:
        for k, f in enumerate(FOLDS):
            d = tmp_path / m / f / "s0"
            d.mkdir(parents=True)
            p = d / "pred_scored.npz"
            np.savez_compressed(p, tw=np.full((2, 3), 10.0 + k), d7=np.full((2, 3), 11.0))
            os.utime(p, (T0.timestamp(), T0.timestamp()))
            if m != "g1c":
                rows.append({"id": f"r_{m}_{f}", "experiment": KM.EXPERIMENT, "model": f"{m}.{f}_s0", "metric": "es_J_T",
                             "timestamp": (T0 + dt.timedelta(seconds=30)).isoformat(),
                             "extra": {"code_pin_entry_row": "entryA"}})
    for t in ("temp_c_mean", "temp_c_7dadm"):
        rows.append({"id": f"r_sel_{t}", "experiment": KM.EXPERIMENT, "model": f"g1c.select.{t}",
                     "metric": "pooled_mse_over_var_selected", "timestamp": (T0 + dt.timedelta(seconds=90)).isoformat(),
                     "extra": {"code_pin_entry_row": "entryB"}})
    return rows


def test_a_clean_tree_builds_an_all_ok_manifest_and_verifies(tmp_path):
    rows = _tree(tmp_path)
    m = KM.build(tmp_path, rows, MODELS, FOLDS, recorded={}, recorded_models=())
    assert m["all_ok"] and m["n_files"] == 4 and not (m["late"] or m["untraced"] or m["missing"])
    g = [r for r in m["files"] if r["model"] == "g1c"][0]
    assert sorted(g["trace_rows"]) == ["r_sel_temp_c_7dadm", "r_sel_temp_c_mean"] and g["trace_code_pin_entry_rows"] == ["entryB"]
    assert KM.verify(m, tmp_path, MODELS, FOLDS) == []


def test_a_changed_or_missing_input_fails_verification(tmp_path):
    rows = _tree(tmp_path)
    m = KM.build(tmp_path, rows, MODELS, FOLDS, recorded={}, recorded_models=())
    p = tmp_path / "c1_B" / "R2_southeast" / "s0" / "pred_scored.npz"
    np.savez_compressed(p, tw=np.full((2, 3), 99.0), d7=np.full((2, 3), 11.0))
    assert KM.verify(m, tmp_path, MODELS, FOLDS) == ["c1_B/R2_southeast: differs from the manifest"]
    p.unlink()
    assert KM.verify(m, tmp_path, MODELS, FOLDS) == ["c1_B/R2_southeast: missing"]
    assert "g1c/R1_northeast: not in the manifest" in KM.verify({"files": []}, tmp_path, MODELS, FOLDS)


def test_late_writes_recorded_mismatches_and_untraced_files_are_flagged(tmp_path):
    rows = _tree(tmp_path)
    late = tmp_path / "c1_B" / "R1_northeast" / "s0" / "pred_scored.npz"
    t = (T0 + dt.timedelta(minutes=10)).timestamp()                       # 9.5 min after its row: beyond the window
    os.utime(late, (t, t))
    rows = [r for r in rows if r["id"] != "r_c1_B_R2_southeast"]          # one input without a row
    m = KM.build(tmp_path, rows, MODELS, FOLDS, recorded={("g1c", "R1_northeast"): "0" * 64}, recorded_models=())
    assert m["late"] == ["c1_B/R1_northeast"] and m["untraced"] == ["c1_B/R2_southeast"]
    assert m["recorded_mismatch"] == ["g1c/R1_northeast"] and not m["all_ok"]
    fresh = tmp_path / "x"
    rows2 = _tree(fresh)
    t2 = (T0 + dt.timedelta(seconds=30 + 50)).timestamp()                # 50 s after its row: inside the 60 s window
    os.utime(fresh / "c1_B" / "R1_northeast" / "s0" / "pred_scored.npz", (t2, t2))
    ok = KM.build(fresh, rows2, MODELS, FOLDS, recorded={}, recorded_models=())
    assert ok["all_ok"] and [r for r in ok["files"] if r["fold"] == "R1_northeast" and r["model"] == "c1_B"][0][
        "mtime_minus_row_s"] == 50.0


def test_the_gate_requires_one_clean_manifest_row_under_k2s_entry_and_equal_inputs(tmp_path):
    rows = _tree(tmp_path / "loro")
    loro = tmp_path / "loro"
    m = KM.build(loro, rows, MODELS, FOLDS, recorded={}, recorded_models=())
    rec = tmp_path / "manifest.json"
    rec.write_text(json.dumps(m))
    row = {"id": "man1", "experiment": "hydromet_round3/k2_input_manifest", "value": 0.0, "artifacts": [str(rec)],
           "extra": {"all_ok": True, "code_pin_entry_sha256": "E11", "record_sha256": KM.sha256(rec)}}
    gate = lambda rs, sha="E11": KM.gate_problems(rs, loro, sha, MODELS, FOLDS)  # noqa: E731
    assert gate(rows + [row]) == []
    assert gate(rows) == ["0 current manifest rows (exactly 1 required)"]
    assert gate(rows + [row, {**row, "id": "man2"}])[0].startswith("2 current manifest rows")
    assert any("another entry" in p for p in gate(rows + [row], sha="E12"))
    assert any("value 1.0" in p for p in gate(rows + [{**row, "value": 1.0}]))
    np.savez_compressed(loro / "g1c" / "R2_southeast" / "s0" / "pred_scored.npz", tw=np.zeros((2, 3)), d7=np.zeros((2, 3)))
    assert gate(rows + [row]) == ["g1c/R2_southeast: differs from the manifest"]
    rec.write_text(rec.read_text() + " ")
    assert any("differs from its recorded sha256" in p for p in gate(rows + [row]))


def test_recorded_hashes_read_both_counted_rows_layouts(tmp_path):
    r1 = tmp_path / "v1.json"
    r1.write_text(json.dumps({"counted": {"c1_B": {"R1_northeast": {"row": "a", "pred_scored_sha256": "h1"}},
                                          "free_head_B": {"R1_northeast": {"row": "b", "pred_scored_sha256": "h2"}}}}))
    r3 = tmp_path / "v3.json"
    r3.write_text(json.dumps({"arm": "pcq", "counted": {"R1_northeast": {"row": "c", "pred_scored_sha256": "h3"}}}))
    rows = [{"id": "b6b9332f5209", "artifacts": [str(r1)], "extra": {"record_sha256": KM.sha256(r1)}},
            {"id": "7f93856f7d8e", "artifacts": [str(r3)], "extra": {"record_sha256": KM.sha256(r3)}}]
    got, probs = KM.recorded_hashes(rows, set())
    assert probs == [] and got == {("c1_B", "R1_northeast"): "h1", ("free_head_B", "R1_northeast"): "h2",
                                   ("pcq", "R1_northeast"): "h3"}
    _, probs = KM.recorded_hashes(rows, {"7f93856f7d8e"})
    assert probs == ["counted-rows status row 7f93856f7d8e missing or superseded"]


@pytest.mark.parametrize("bad", ["", "x"])
def test_untraced_when_a_trace_row_has_no_entry(tmp_path, bad):
    rows = _tree(tmp_path)
    for r in rows:
        if r["id"] == "r_c1_B_R1_northeast":
            r["extra"] = {} if bad == "" else {"code_pin_entry_row": ""}
    m = KM.build(tmp_path, rows, MODELS, FOLDS, recorded={}, recorded_models=())
    assert "c1_B/R1_northeast" in m["untraced"] and not m["all_ok"]


def test_fail_closed_when_a_recorded_hash_is_absent(tmp_path):
    """Reviewer's note 1: a file of an arm whose counted-rows record must hold its hash is flagged when it does not."""
    rows = _tree(tmp_path)
    good = {("c1_B", f): KM.sha256(tmp_path / "c1_B" / f / "s0" / "pred_scored.npz") for f in FOLDS}
    m = KM.build(tmp_path, rows, MODELS, FOLDS, recorded=good)                 # default: c1_B must be recorded
    assert m["all_ok"] and m["recorded_absent"] == []
    m = KM.build(tmp_path, rows, MODELS, FOLDS, recorded={("c1_B", "R1_northeast"): good[("c1_B", "R1_northeast")]})
    assert m["recorded_absent"] == ["c1_B/R2_southeast"] and not m["all_ok"]
    assert "pcq" in KM.RECORDED_MODELS and "free_head_B" in KM.RECORDED_MODELS


def test_the_gate_refuses_a_superseded_manifest_row(tmp_path):
    """Reviewer's note 2: the manifest's own row must be current, and its record intact."""
    loro = tmp_path / "loro"
    rows = _tree(loro)
    m = KM.build(loro, rows, MODELS, FOLDS, recorded={}, recorded_models=())
    rec = tmp_path / "manifest.json"
    rec.write_text(json.dumps(m))
    row = {"id": "man1", "experiment": "hydromet_round3/k2_input_manifest", "value": 0.0, "artifacts": [str(rec)],
           "extra": {"all_ok": True, "code_pin_entry_sha256": "E11", "record_sha256": KM.sha256(rec)}}
    tomb = {"id": "t1", "experiment": "hydromet_round3/k2_input_manifest", "metric": "superseded_x", "value": 0.0,
            "supersedes": "man1", "artifacts": [str(rec)], "extra": {}}
    probs = KM.gate_problems(rows + [row, tomb], loro, "E11", MODELS, FOLDS)
    assert probs and "manifest" in probs[0]


def test_gbm_select_v2_writes_k2_inputs_only_with_register_and_never_overwrites():
    """Reviewer's note 3, checked on the source: in version 2 the dry run returns before any write, and the
    overwrite refusal comes before the data load. Version 1 (pinned) writes pred_scored.npz outside --register."""
    root = Path(__file__).resolve().parents[1] / "scripts" / "eval"
    v2 = (root / "hydromet_r3_gbm_select_v2.py").read_text()
    dry, sav, js = v2.index('print("dry run: nothing written")'), v2.index("np.savez_compressed("), \
        v2.index('(vroot / "selection.json").write_text(')
    refuse, load = v2.index("refusing to overwrite K2 inputs"), v2.index("RT.load_r3_v2()")
    assert dry < sav and dry < js and refuse < load
    assert v2.count("np.savez_compressed(") == 1 and v2.count('"selection.json").write_text(') == 1
    v1 = (root / "hydromet_r3_gbm_select.py").read_text()
    assert v1.index("np.savez_compressed(") < v1.index("    if a.register:")          # the defect version 2 removes
