# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""R1 of the focused re-review (orbit_v1_focused_rereview_20261208.md §2.1): F-4's three pre-claim checks each refuse
before any claim. These tests fail on the pre-fix copy of scripts/eval/orbit_test.py (the checks did not exist).
Nothing on disk is changed: the side table and the lake cache are read only, and the bad artefact is a temp file."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]


def _ot():
    spec = importlib.util.spec_from_file_location("orbit_test_preclaim", REPO / "scripts" / "eval" / "orbit_test.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_side_table_precheck_refuses_a_moved_mtime(monkeypatch):
    mod = _ot()
    from sentinel.models.orbit import wqp_surface as WS

    real = WS.input_fingerprint

    def moved(files):
        fp = real(files)
        k = sorted(fp)[0]
        fp[k] = [fp[k][0], fp[k][1] + 1]                 # same bytes, mtime moved by 1 ns (a touch / cp without -p)
        return fp
    monkeypatch.setattr(WS, "input_fingerprint", moved)
    with pytest.raises(mod.guard.ProtectedDataError, match="fingerprint"):
        mod.side_table_precheck()


def test_lake_cache_precheck_refuses_a_point_missing_from_the_cache(monkeypatch):
    mod = _ot()
    from sentinel.models.orbit import split as SP

    cached = pd.read_parquet(SP._lake_cache_path(), columns=["point_key"]).point_key.astype(str).to_numpy()
    monkeypatch.setattr(mod, "look_point_keys", lambda: np.array(list(cached[:5]) + ["0.00001_0.00001"]))
    with pytest.raises(mod.guard.ProtectedDataError, match="not in the lake-assignment cache"):
        mod.lake_cache_precheck()
    monkeypatch.setattr(mod, "look_point_keys", lambda: cached[:5])
    assert mod.lake_cache_precheck()["n_points_needed"] == 5          # a covered set passes


LOAD_ERRORS = (__import__("pickle").UnpicklingError, RuntimeError, EOFError, ValueError)   # never AttributeError


def test_functional_precheck_refuses_an_unloadable_artefact(tmp_path):
    mod = _ot()
    assert callable(getattr(mod, "functional_precheck", None))     # the check exists (absent before the fix)
    bad = tmp_path / "fitted_baselines.pkl"
    bad.write_bytes(b"not a pickle")
    with pytest.raises(LOAD_ERRORS):
        mod.functional_precheck(version="dev_v5", ckpts=[], fitted_paths=[bad], events_art=None, comparators={},
                                blend_with=None)
    badck = tmp_path / "model.pt"
    badck.write_bytes(b"not a checkpoint")
    import cloudpickle

    good = tmp_path / "ok.pkl"
    good.write_bytes(cloudpickle.dumps({"fitted": {}}))
    with pytest.raises(LOAD_ERRORS):
        mod.functional_precheck(version="dev_v5", ckpts=[badck], fitted_paths=[good], events_art=None,
                                comparators={}, blend_with=None)


def test_the_three_checks_run_before_the_claim():
    src = (REPO / "scripts" / "eval" / "orbit_test.py").read_text()
    main = src[src.index("def main() -> int:"):]
    claim = main.index("TL.claim(")
    for name in ("side_table_precheck()", "lake_cache_precheck()", "functional_precheck("):
        assert main.index(name) < claim, name
