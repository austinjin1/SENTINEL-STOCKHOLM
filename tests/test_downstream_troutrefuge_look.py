# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""D7 hardened single look: every refusal of protocol §6, on synthetic fixtures with a temp registry.

The order under test is the one the lead fixed on 2026-11-12: for a **test** look the marker and the claim row are
written first, so an interrupted look is spent; only a validation event may be retried.
"""
import json
import os

import numpy as np
import pandas as pd
import pytest

import sentinel.core.registry as R
from sentinel.models.downstream import common as C
from sentinel.models.downstream import testlook as TL
from sentinel.models.downstream import troutrefuge_guard as G

SPLIT = "587caeca6c634e944d8268b001becbcca8ba650d3244f68f4c2bdad3e6f84a3c"


@pytest.fixture
def env(tmp_path, monkeypatch):
    rows = []

    def log_result(**kw):
        rows.append({**kw, "id": f"r{len(rows)}"})
        return rows[-1]

    monkeypatch.setattr(R, "log_result", log_result)
    monkeypatch.setattr(C, "freeze_file", lambda app: tmp_path / f"FREEZE_downstream_{app}.json")
    monkeypatch.setattr(G, "candidate_path", lambda: tmp_path / "FREEZE_CANDIDATE_downstream_troutrefuge.json")
    monkeypatch.setattr(TL, "look_dir", lambda app: tmp_path / app / "test_look")
    monkeypatch.setattr(G, "_rows", lambda: [r for r in rows if str(r["experiment"]).startswith("troutrefuge/")])
    monkeypatch.setattr(TL, "registry_test_rows", lambda app: sum(1 for r in rows if str(r["experiment"]).startswith(app)
                                                                  and str(r["split"]).startswith("test")))
    monkeypatch.setattr(TL, "verify_data", lambda app: {})          # the real pins have their own test
    monkeypatch.setattr(G, "verify_pinned_folders", lambda app="troutrefuge": None)
    monkeypatch.setattr(G, "env_pin", lambda: "envpin")
    monkeypatch.setattr(C, "check_roles", lambda *a, **k: None)
    cand = {"status": "CANDIDATE — not frozen", "split_sha256": SPLIT,
            "registry_scoring_code_sha256": G.scoring_code_sha256(),
            "paths": {"runs_root": str(G.paths.RUNS_ROOT.resolve()), "data_root": str(G.paths.DATA_ROOT.resolve())},
            "environment": {"pip_freeze_noeditable_sha256": "envpin"}}
    (tmp_path / "FREEZE_CANDIDATE_downstream_troutrefuge.json").write_text(json.dumps(cand))
    return tmp_path, rows, cand


def _good_freeze(tmp, cand):
    fr = {**cand, "status": "FROZEN — lead", "authorised_by": "lead", "authorised_at": "2026-11-12",
          "frozen": "2026-11-12",
          "candidate_record_sha256": TL.file_sha(tmp / "FREEZE_CANDIDATE_downstream_troutrefuge.json")}
    C.freeze_file("troutrefuge").write_text(json.dumps(fr))
    return fr


def _pred(n=6):
    return pd.DataFrame({"track": ["main"] * n, "visit_id": [f"v{i}" for i in range(n)],
                         "y_cold": np.r_[np.ones(n // 2), np.zeros(n - n // 2)], "s_gbm_challenger": np.linspace(0, 1, n)})


# --------------------------------------------------------------------------- pre-claim
def test_no_freeze_file_refused(env):
    with pytest.raises(C.ProtectedDataError, match="no FREEZE"):
        G.pre_claim(SPLIT)


def test_candidate_copied_as_freeze_refused(env):
    tmp, _, cand = env
    C.freeze_file("troutrefuge").write_text(json.dumps(cand))      # verbatim candidate, status CANDIDATE
    with pytest.raises(C.ProtectedDataError, match="not a lead freeze"):
        G.pre_claim(SPLIT)


def test_freeze_without_authorisation_fields_refused(env):
    tmp, _, cand = env
    C.freeze_file("troutrefuge").write_text(json.dumps({**cand, "status": "FROZEN — lead"}))
    with pytest.raises(C.ProtectedDataError, match="lacks authorised_by"):
        G.pre_claim(SPLIT)


def test_freeze_pointing_at_another_candidate_refused(env):
    tmp, _, cand = env
    fr = _good_freeze(tmp, cand)
    C.freeze_file("troutrefuge").write_text(json.dumps({**fr, "candidate_record_sha256": "0" * 64}))
    with pytest.raises(C.ProtectedDataError, match="current candidate record"):
        G.pre_claim(SPLIT)


def test_wrong_split_refused(env):
    tmp, _, cand = env
    _good_freeze(tmp, cand)
    with pytest.raises(C.ProtectedDataError, match="split sha mismatch"):
        G.pre_claim("f" * 64)


def test_closure_hash_change_refused(env, monkeypatch):
    tmp, _, cand = env
    _good_freeze(tmp, cand)
    monkeypatch.setattr(G, "scoring_code_sha256", lambda: "beef" * 16)
    with pytest.raises(C.ProtectedDataError, match="import-closure hash changed"):
        G.pre_claim(SPLIT)


def test_moved_runs_or_data_root_refused(env):
    tmp, _, cand = env
    fr = _good_freeze(tmp, cand)
    C.freeze_file("troutrefuge").write_text(json.dumps({**fr, "paths": {"runs_root": "/elsewhere", "data_root": "/x"}}))
    with pytest.raises(C.ProtectedDataError, match="differ from the pinned paths"):
        G.pre_claim(SPLIT)


def test_environment_drift_refused(env, monkeypatch):
    tmp, _, cand = env
    _good_freeze(tmp, cand)
    monkeypatch.setattr(G, "env_pin", lambda: "a different environment")
    with pytest.raises(C.ProtectedDataError, match="pip freeze"):
        G.pre_claim(SPLIT)


def test_missing_environment_pin_in_freeze_refused(env):
    tmp, _, cand = env
    fr = _good_freeze(tmp, cand)
    fr.pop("environment")
    C.freeze_file("troutrefuge").write_text(json.dumps(fr))
    with pytest.raises(C.ProtectedDataError, match="lacks environment"):
        G.pre_claim(SPLIT)


# --------------------------------------------------------------------------- claim / access / seal
def test_claim_writes_marker_then_row_and_opens_access(env):
    tmp, rows, cand = env
    _good_freeze(tmp, cand)
    G.pre_claim(SPLIT)
    rec = G.claim(SPLIT)
    assert TL.marker_path("troutrefuge").exists()
    st = G.registry_state()
    assert len(st["claim"]) == 1 and st["claim"][0]["model"] == "look_claimed"
    assert st["claim"][0]["extra"]["pid"] == os.getpid() == rec["pid"]
    G.require_open(SPLIT)                      # inside the claiming process: allowed


def test_second_claim_refused_once_a_row_exists(env):
    tmp, rows, cand = env
    _good_freeze(tmp, cand)
    G.pre_claim(SPLIT)
    G.claim(SPLIT)
    with pytest.raises(C.ProtectedDataError, match="look is spent"):
        G.pre_claim(SPLIT)


def test_interrupt_while_writing_the_claim_row_spends_the_look(env, monkeypatch):
    """Marker first, row second: if the row fails the look is aborted and closed, never marker-only."""
    tmp, rows, cand = env
    _good_freeze(tmp, cand)
    G.pre_claim(SPLIT)

    def boom(**kw):
        raise KeyboardInterrupt("interrupted")

    monkeypatch.setattr(TL, "log_test_metric", boom)
    with pytest.raises(KeyboardInterrupt):
        G.claim(SPLIT)
    assert (TL.look_dir("troutrefuge") / "ABORTED.json").exists()
    assert len(G.registry_state()["aborted"]) == 1
    with pytest.raises(C.ProtectedDataError):
        G.require_open(SPLIT)
    with pytest.raises(C.ProtectedDataError, match="look is spent"):
        G.pre_claim(SPLIT)


def test_abort_is_idempotent_and_writes_one_row(env):
    """The D4 wart is fixed here: a second abort neither raises nor adds a second row."""
    tmp, rows, cand = env
    _good_freeze(tmp, cand)
    G.pre_claim(SPLIT)
    G.claim(SPLIT)
    G.abort(SPLIT, "first")
    G.abort(SPLIT, "second")
    assert len(G.registry_state()["aborted"]) == 1


def test_access_closed_at_sealing_and_rows_sealed_before_scoring(env):
    tmp, rows, cand = env
    _good_freeze(tmp, cand)
    G.pre_claim(SPLIT)
    G.claim(SPLIT)
    rec = G.seal(SPLIT, _pred())
    p = TL.look_dir("troutrefuge") / "predictions.parquet"
    assert oct(os.stat(p).st_mode)[-3:] == "444"
    assert json.loads((TL.look_dir("troutrefuge") / "SHA256SUMS").read_text())["predictions.parquet"] == rec["sha256"]
    assert len(G.registry_state()["sealed"]) == 1
    assert not G.registry_state()["scoring"]            # nothing scored yet
    with pytest.raises(C.ProtectedDataError, match="closed"):
        G.require_open(SPLIT)


def test_no_second_seal(env):
    tmp, rows, cand = env
    _good_freeze(tmp, cand)
    G.pre_claim(SPLIT)
    G.claim(SPLIT)
    G.seal(SPLIT, _pred())
    with pytest.raises(C.ProtectedDataError, match="already saved"):
        G.seal(SPLIT, _pred())


def test_access_refused_from_another_process(env, monkeypatch):
    tmp, rows, cand = env
    _good_freeze(tmp, cand)
    G.pre_claim(SPLIT)
    G.claim(SPLIT)
    monkeypatch.setattr(os, "getpid", lambda: 999999)
    with pytest.raises(C.ProtectedDataError, match="claiming process"):
        G.require_open(SPLIT)


def test_access_refused_when_the_closure_hash_moves(env, monkeypatch):
    tmp, rows, cand = env
    _good_freeze(tmp, cand)
    G.pre_claim(SPLIT)
    G.claim(SPLIT)
    monkeypatch.setattr(G, "scoring_code_sha256", lambda: "dead" * 16)
    with pytest.raises(C.ProtectedDataError, match="closure hash changed"):
        G.require_open(SPLIT)


# --------------------------------------------------------------------------- rescore
def test_rescore_needs_claim_and_seal(env):
    tmp, rows, cand = env
    _good_freeze(tmp, cand)
    G.pre_claim(SPLIT)
    G.claim(SPLIT)
    with pytest.raises(C.ProtectedDataError, match="claim and seal"):
        G.rescore_load(SPLIT)


def test_rescore_refuses_tampered_predictions(env):
    tmp, rows, cand = env
    _good_freeze(tmp, cand)
    G.pre_claim(SPLIT)
    G.claim(SPLIT)
    G.seal(SPLIT, _pred())
    p = TL.look_dir("troutrefuge") / "predictions.parquet"
    os.chmod(p, 0o644)
    _pred(8).to_parquet(p, index=False)
    with pytest.raises(C.ProtectedDataError, match="differ from the registry seal"):
        G.rescore_load(SPLIT)


def test_rescore_refuses_an_unlisted_file_in_the_look_folder(env):
    tmp, rows, cand = env
    _good_freeze(tmp, cand)
    G.pre_claim(SPLIT)
    G.claim(SPLIT)
    G.seal(SPLIT, _pred())
    (TL.look_dir("troutrefuge") / "notes.txt").write_text("x")
    with pytest.raises(C.ProtectedDataError, match="unlisted files"):
        G.rescore_load(SPLIT)


def test_rescore_refused_after_scoring(env):
    tmp, rows, cand = env
    _good_freeze(tmp, cand)
    G.pre_claim(SPLIT)
    G.claim(SPLIT)
    G.seal(SPLIT, _pred())
    G.mark_scored({"claim_met": {"main_newloc": False}})
    with pytest.raises(C.ProtectedDataError, match="already scored"):
        G.rescore_load(SPLIT)


def test_rescore_returns_the_sealed_frame(env):
    tmp, rows, cand = env
    _good_freeze(tmp, cand)
    G.pre_claim(SPLIT)
    G.claim(SPLIT)
    G.seal(SPLIT, _pred())
    back = G.rescore_load(SPLIT)
    assert list(back["visit_id"]) == [f"v{i}" for i in range(6)]


# --------------------------------------------------------------------------- closure and pins (real files)
def test_closure_covers_every_d7_module_and_document():
    files = G.scoring_files()
    for must in ("sentinel/models/downstream/troutrefuge.py", "sentinel/models/downstream/troutrefuge_models.py",
                 "sentinel/models/downstream/troutrefuge_transfer.py", "sentinel/models/downstream/troutrefuge_test.py",
                 "sentinel/models/downstream/troutrefuge_guard.py", "sentinel/models/downstream/biointegrity.py",
                 "docs/preregistration/downstream_troutrefuge.md",
                 "docs/preregistration/downstream_troutrefuge_split.json",
                 "docs/preregistration/downstream_biointegrity_split.json",
                 "docs/preregistration/downstream_troutrefuge_ecoregion_transfer_design.md",
                 "docs/preregistration/downstream_troutrefuge_transfer_lead_rulings_20261112.md",
                 "scripts/train/downstream_troutrefuge_test.py"):
        assert must in files, must
    assert len(G.scoring_code_sha256()) == 64


def test_closure_hash_moves_when_a_covered_file_moves(tmp_path, monkeypatch):
    before = G.scoring_code_sha256()
    monkeypatch.setattr(G, "SCORING_FILES", tuple(list(G.SCORING_FILES) + ["RESULTS.md"]))
    assert G.scoring_code_sha256() != before


def test_every_pin_is_inside_a_declared_dataset_folder_or_a_declared_file():
    pins = json.loads(TL.pins_path("troutrefuge").read_text())
    assert pins["expected"] == {}                      # the environment pin lives in the candidate, not here (D4 E2)
    for rel in pins["files"]:
        assert rel in G.PINNED_SINGLE_FILES or any(rel.startswith(d + "/") for d in G.PINNED_DATASET_DIRS), rel
    G.verify_pinned_folders()                          # the real data folders must be clean


def test_a_pin_outside_the_declared_folders_is_refused(monkeypatch, tmp_path):
    pins = json.loads(TL.pins_path("troutrefuge").read_text())
    bad = {**pins, "files": {**pins["files"], "processed/somewhere_else/x.parquet": "0" * 64}}
    p = tmp_path / "pins.json"
    p.write_text(json.dumps(bad))
    monkeypatch.setattr(TL, "pins_path", lambda app: p)
    with pytest.raises(C.ProtectedDataError, match="outside the declared dataset folders"):
        G.verify_pinned_folders()
