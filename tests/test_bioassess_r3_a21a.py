# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Addendum_21a (M5-F round 3): the `look-comparators` stage runs END TO END. Addendum_21 loaded
`bioassess_f_final.py` without registering it in `sys.modules`, so its dataclass `Cell` failed to define
(AttributeError) and the stage exited 1 on every track. Addendum_21's own test only exercised the refusal path, which
returns before that import, so the working path was never run. Every test here fails on addendum_21. Synthetic
tables only; the runner fixture sandboxes the registry."""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

from test_bioassess_f_fdev_runner import R  # noqa: E402,F401  (the runner fixture: sandboxed registry)

SHA = "f" * 64
T1, T2 = "ph__pm30d", "log10_cond25_us_cm__pm30d"


def _refs_table(rows):
    return pd.DataFrame([{"model": m, "target": t, "r2": r2, "r2_anomaly": an,
                          "selection_component": (r2 + an) / 2} for m, t, r2, an in rows])


def _run(R, monkeypatch, rows, targets=(T1, T2), track="F-A"):
    from sentinel.models.bioassess import ftrack as F

    monkeypatch.setattr(F, "assert_g4", lambda *a, **k: {"ok": True})
    monkeypatch.setattr(R, "load_design", lambda k: (None, "labelled"))      # the design is not what this tests
    monkeypatch.setattr(R, "track_targets", lambda k, form: list(targets))
    monkeypatch.setattr(R, "confirmatory_targets", lambda k: [targets[0]])
    R.OUT.mkdir(parents=True, exist_ok=True)
    _refs_table(rows).to_csv(R.OUT / f"fdev_table_{track}.csv", index=False)
    rc = R.stage_look_comparators(types.SimpleNamespace(track=track, codepin_sha=SHA))
    f = R.OUT / f"look_comparators_{track}.json"
    return rc, (json.loads(f.read_text()) if f.exists() else None)


def test_a21a_the_look_comparator_stage_runs_end_to_end_and_writes_its_json(R, monkeypatch):
    """The defect: the stage exited 1 before writing anything. It must reach exit 0 and write the file."""
    rc, out = _run(R, monkeypatch, [
        ("wapls2", T1, 0.20, 0.20), ("wapls2_dia", T1, 0.30, 0.10), ("knn_mat", T1, 0.25, 0.05),
        ("knn_mat_2a", T1, 0.10, 0.30), ("memlm_authors", T1, 0.22, 0.22), ("bioinfer", T1, 0.05, 0.05),
        ("rf__cctx", T1, 0.90, 0.90),                                        # descriptive: never a comparator
        ("wapls2", T2, 0.10, 0.10), ("knn_mat", T2, 0.12, 0.12),             # T2: no MEMLM (not compared, cost)
    ])
    assert rc == 0 and out is not None
    assert out["track"] == "F-A" and out["confirmatory_targets"] == [T1]
    assert out["pre_review"] is True and out["codepin_sha256"] == SHA
    assert out["d4_disclosure"] == R.D4_DISCLOSURE                           # C7 rides with the look comparators
    assert out["variant"][T1] == {"wapls2": "wapls2", "knn_mat": "knn_mat_2a", "memlm": "memlm_authors",
                                  "bioinfer": "bioinfer"}
    assert out["listed"][T1] == ["bioinfer", "knn_mat", "memlm", "wapls2"]
    assert out["listed"][T2] == ["knn_mat", "wapls2"]
    assert out["per_target"][T1]["pooled_r2"]["comparator"] == "memlm"
    assert out["per_target"][T1]["r2_anomaly"]["comparator"] == "knn_mat"
    for t in (T1, T2):                                   # the reviewer's condition: the tied set is reported
        for metric in ("pooled_r2", "r2_anomaly"):
            assert "tied_within_0.002" in out["per_target"][t][metric]
    assert out["families"]["wapls2"] == ["wapls2", "wapls2_dia", "wapls2_2a"]


def test_a21a_the_stage_still_refuses_a_candidate_row_and_a_missing_table(R, monkeypatch):
    from sentinel.models.bioassess import ftrack as F

    monkeypatch.setattr(F, "assert_g4", lambda *a, **k: {"ok": True})
    monkeypatch.setattr(R, "load_design", lambda k: (None, "labelled"))
    with pytest.raises(SystemExit, match="table --track"):                   # no references table yet
        R.stage_look_comparators(types.SimpleNamespace(track="F-T", codepin_sha=SHA))
    with pytest.raises(SystemExit, match="candidate row"):
        _run(R, monkeypatch, [("wapls2", T1, 0.2, 0.2), ("ma_full", T1, 0.5, 0.5)], targets=(T1,))
