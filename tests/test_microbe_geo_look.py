# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""H-GEO extension of the NEON look (sentinel/models/microbe/geo_look.py). Every case uses a sandbox in tmp_path:
the real registry, runs folder, freeze directory and GEO tables are never touched."""

import json

import numpy as np
import pandas as pd
import pytest

from sentinel.core import paths
from sentinel.data import microbe_geo as G
from sentinel.models.microbe import geo_look as GEO
from sentinel.models.microbe import testlook as TL

LOOK = "M3/test"


@pytest.fixture()
def sandbox(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "RUNS_ROOT", tmp_path / "runs")
    monkeypatch.setattr(paths, "REGISTRY_PATH", tmp_path / "registry.jsonl")
    fdir = tmp_path / "prereg"
    fdir.mkdir()
    (fdir / "microbe_split.json").write_text("{}")
    monkeypatch.setattr(TL, "FREEZE_DIR", fdir)
    gdir = tmp_path / "geo"
    gdir.mkdir()
    lab = pd.DataFrame({"sample_id": ["A", "B", "C"], **{t: [0.1, 0.2, 0.3] for t in G.GEO_TARGETS}})
    lab.to_parquet(gdir / "protected_labels.parquet")
    monkeypatch.setattr(G, "dataset_dir", lambda root=None: gdir)
    return tmp_path, fdir


def _freeze(fdir):
    rec = {"created": "2026-12-07", "status": "FROZEN", "authorised_by": "lead", "model": {"name": "x"},
           "split_sha256": TL.sha_file(fdir / "microbe_split.json"), "scoring_code_sha256": "abc",
           "looks": {LOOK: {}}, "data_snapshots": {"d": {}}, "artifacts": {"a": "b"},
           "model_geo": {"name": "xgb_v4mr", "track": "lodo",
                         "pass_refs": {t: ["tier0_best", "xgb_clr_tuned"] for t in G.GEO_TARGETS}}}
    (fdir / TL.FREEZE_NAME).write_text(json.dumps(rec))
    return TL.load_freeze(fdir / TL.FREEZE_NAME, check_code=False)


def _claim_and_seal(fr, ids=("A", "B"), not_run=False):
    TL.claim(LOOK, fr)
    out = TL.pred_dir(LOOK)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({t: [0.0] * len(ids) for t in G.GEO_TARGETS}, index=list(ids)).to_parquet(out / "timeout__geo__x.parquet")
    (out / GEO.IDS).write_text(json.dumps({"timeout": list(ids), "models": ["x"], "track": "lodo"}))
    if not_run:
        (out / GEO.NOT_RUN).write_text("{}")
    TL.seal_predictions(LOOK)


def test_refs_resolve_the_tier0_member_and_need_both_roles():
    choice = {t: {"model": "global_mean"} for t in G.GEO_TARGETS}
    mg = {"name": "xgb_v4mr", "pass_refs": {t: ["tier0_best", "rf_clr_tuned"] for t in G.GEO_TARGETS}}
    r = GEO.refs_by_target(mg, choice)
    assert all(v == {GEO.ROLE_TIER0: "global_mean", GEO.ROLE_GENUS: "rf_clr_tuned"} for v in r.values())
    assert GEO.model_names(mg, choice) == ["xgb_v4mr", "global_mean", "rf_clr_tuned"]
    mg["pass_refs"]["ph"] = ["tier0_best"]                          # the genus reference is missing
    with pytest.raises(ValueError):
        GEO.refs_by_target(mg, choice)


def test_scoring_labels_refused_before_sealing(sandbox):
    _, fdir = sandbox
    fr = _freeze(fdir)
    TL.claim(LOOK, fr)
    with pytest.raises(TL.ProtectedDataError):
        GEO.scoring_labels(LOOK, fr)


def test_scoring_labels_read_only_the_sealed_ids_inside_the_window(sandbox):
    _, fdir = sandbox
    fr = _freeze(fdir)
    _claim_and_seal(fr, ids=("A", "B"))
    lab = GEO.scoring_labels(LOOK, fr)
    assert sorted(lab.index) == ["A", "B"] and list(lab.columns) == list(G.GEO_TARGETS)


def test_scoring_labels_refused_under_another_freeze(sandbox):
    _, fdir = sandbox
    fr = _freeze(fdir)
    _claim_and_seal(fr)
    with pytest.raises(TL.ProtectedDataError):
        GEO.scoring_labels(LOOK, {**fr, "_sha256": "0" * 64})
    with pytest.raises(TL.ProtectedDataError):
        GEO.scoring_labels(LOOK, {**fr, "_sha256": None})


def test_scoring_labels_refused_once_a_scoring_row_exists(sandbox):
    _, fdir = sandbox
    fr = _freeze(fdir)
    _claim_and_seal(fr)
    with open(paths.REGISTRY_PATH, "a") as fh:
        fh.write(json.dumps({"workstream": TL.WORKSTREAM, "experiment": LOOK, "metric": "r2", "split": "M3/test/timeout"})
                 + "\n")
    with pytest.raises(TL.ProtectedDataError):
        GEO.scoring_labels(LOOK, fr)


def test_scoring_labels_refused_after_scoring(sandbox):
    _, fdir = sandbox
    fr = _freeze(fdir)
    _claim_and_seal(fr)
    TL.mark_scored(LOOK, {"ok": True})
    with pytest.raises(TL.ProtectedDataError):
        GEO.scoring_labels(LOOK, fr)


def test_scoring_labels_refused_when_the_geo_family_was_not_run(sandbox):
    _, fdir = sandbox
    fr = _freeze(fdir)
    _claim_and_seal(fr, not_run=True)
    with pytest.raises(TL.ProtectedDataError, match="not run"):
        GEO.scoring_labels(LOOK, fr)
