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


# --------------------------------------------------------------------------- no rescore path (D7-1)
def test_there_is_no_rescore_entry_point():
    """Lead ruling D7-1: scoring again from saved predictions is the capability a single look exists to prevent."""
    for name in ("rescore_load", "authorise_rescore", "rescore"):
        assert not hasattr(G, name), name
    assert "rescore" not in [m for m in dir(G) if not m.startswith("_")]
    from sentinel.models.downstream import troutrefuge_test as TE
    with pytest.raises(ValueError, match="no rescore path"):
        TE.run("rescore", {}, SPLIT)


def test_the_runner_rejects_a_rescore_flag():
    import subprocess
    import sys
    r = subprocess.run([sys.executable, "-B", "scripts/train/downstream_troutrefuge_test.py", "--rescore-from-saved"],
                       capture_output=True, text=True)
    assert r.returncode != 0 and "no rescore path" in (r.stdout + r.stderr)


def test_nothing_is_written_to_the_look_folder_after_the_seal(env):
    tmp, rows, cand = env
    _good_freeze(tmp, cand)
    G.pre_claim(SPLIT)
    G.claim(SPLIT)
    G.seal(SPLIT, _pred())
    assert set(os.listdir(TL.look_dir("troutrefuge"))) == G.SEALED_FOLDER_CONTENTS


# --------------------------------------------------------------------------- frozen phase-1 artifact (D7-2)
def test_frozen_phase1_record_is_pinned_read_only_and_verified():
    rec = G.verify_frozen_artifacts()
    assert rec["mode"] == "444"
    pins = json.loads(TL.pins_path("troutrefuge").read_text())
    assert pins["expected"]["phase1_results_sha256"] == rec["sha256"] == G.phase1_results_sha256()


def test_a_changed_phase1_record_is_refused(env, monkeypatch, tmp_path):
    tmp, rows, cand = env
    _good_freeze(tmp, cand)
    monkeypatch.setattr(G, "verify_pinned_folders", lambda app="troutrefuge": None)
    monkeypatch.setattr(G, "phase1_results_sha256", lambda: "c0ffee" * 10 + "abcd")
    with pytest.raises(C.ProtectedDataError, match="phase-1 record changed"):
        G.pre_claim(SPLIT)


def test_a_writable_phase1_record_is_refused(monkeypatch, tmp_path):
    fake = tmp_path / "phase1_results.json"
    fake.write_text("{}")
    fake.chmod(0o664)
    monkeypatch.setattr(G, "phase1_results_path", lambda: fake)
    with pytest.raises(C.ProtectedDataError, match="writable"):
        G.verify_frozen_artifacts()


def test_pins_without_the_phase1_sha_are_refused(monkeypatch, tmp_path):
    pins = json.loads(TL.pins_path("troutrefuge").read_text())
    p = tmp_path / "pins.json"
    p.write_text(json.dumps({**pins, "expected": {}}))
    monkeypatch.setattr(TL, "pins_path", lambda app: p)
    with pytest.raises(C.ProtectedDataError, match="do not pin phase1_results_sha256"):
        G.verify_frozen_artifacts()


def test_freeze_recording_another_phase1_sha_is_refused(env, monkeypatch):
    tmp, rows, cand = env
    fr = _good_freeze(tmp, cand)
    C.freeze_file("troutrefuge").write_text(json.dumps({**fr, "frozen_artifacts": {"phase1_results_sha256": "0" * 64}}))
    with pytest.raises(C.ProtectedDataError, match="differs from the sha recorded in the FREEZE"):
        G.pre_claim(SPLIT)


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
    # the environment pin is NOT here (D4 E2: it moves with the editable install); the only expected value is the
    # frozen phase-1 record's sha256 (D7-2)
    assert set(pins["expected"]) == {"phase1_results_sha256"}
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
