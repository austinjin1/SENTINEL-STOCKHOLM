# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""M5-F single-look guards (``ftestlook.py``; protocol §12 with the M5-X v11 structure, lead ruling of
2026-11-12 point 2).

Every test runs on toy files in ``tmp_path``: no French file, no locked value, no real registry and no real look
directory are touched. The module must refuse before it does anything, so the tests check the refusals as much as
the happy paths.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import pytest

from sentinel.models.bioassess import ftestlook as FL
from sentinel.models.bioassess import ftrack as F

ROOT = Path(__file__).resolve().parents[1]


def test_module_follows_v11_and_names_the_deviations_file():
    """The module is the v11 structure (four commands, write-once units, snapshot, single-shot scoring) and says
    so, and it names the deviations file that must be stamped before any look runs."""
    s = (ROOT / "sentinel/models/bioassess/ftestlook.py").read_text()
    for token in ("v11", "write-once", "code snapshot", "single-shot", "bioassess_f_deviations.md"):
        assert token in s, token
    assert FL.EXPERIMENT == "bioassess_f_test"
    assert FL.HOLM_FAMILY == F.HOLM_FAMILY == 72                       # round-3 amendment §1.2
    assert FL.FREEZE_FILE.name == "bioassess_f_freeze.json"
    assert FL.CANDIDATE_FILE.name == "bioassess_f_freeze_candidate.json"
    # the four one-time markers and the write-once unit API exist
    for fn in ("claim", "mark_inputs", "unit_write", "seal_predictions", "begin_scoring", "require_scoring",
               "flush_rows", "mark_scored", "record_abort", "verify_snapshot", "verify_data_pins"):
        assert callable(getattr(FL, fn)), fn
    # no label path that skips the scoring gate
    assert "def require_scoring" in s and "assert_g4" in s


def _stamp_rows(tmp_path, files: dict, experiment: str, writer=F.GATE_WRITER) -> list[dict]:
    return [{"workstream": "bioassess", "experiment": experiment, "metric": "stamped", "value": 1.0,
             "extra": {"written_by": writer, "sha256": files}}]


def _write_ro(p: Path, text: str) -> str:
    from sentinel.core.registry import file_sha256

    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    os.chmod(p, 0o444)
    return file_sha256(p)


def _registry(tmp_path, rows) -> Path:
    f = tmp_path / "registry.jsonl"
    f.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return f


def test_deviations_gate_refuses_until_the_lead_stamps_the_file(tmp_path, monkeypatch):
    """Lead ruling point 2: the module may be imported and tested now, but no look runs before
    ``bioassess_f_deviations.md`` exists, is read-only and is stamped by the lead."""
    monkeypatch.setattr(FL, "LIVE_ROOT", tmp_path)
    reg = _registry(tmp_path, [])
    with pytest.raises(FL.SingleLookError, match="does not exist"):
        FL.assert_deviations_stamped(reg, tmp_path)
    sha = _write_ro(tmp_path / FL.DEVIATIONS_FILE, "# M5-F deviations\n\n2026-11-12: v11 replaces v7-v7b.\n")
    with pytest.raises(FL.SingleLookError, match="not stamped"):
        FL.assert_deviations_stamped(reg, tmp_path)
    # a row by someone other than the lead does not stamp it
    bad = _registry(tmp_path, _stamp_rows(tmp_path, {FL.DEVIATIONS_FILE: sha}, FL.DEVIATIONS_EXPERIMENT,
                                          writer="engineer"))
    with pytest.raises(FL.SingleLookError, match="not its current one"):
        FL.assert_deviations_stamped(bad, tmp_path)
    good = _registry(tmp_path, _stamp_rows(tmp_path, {FL.DEVIATIONS_FILE: sha}, FL.DEVIATIONS_EXPERIMENT))
    assert FL.assert_deviations_stamped(good, tmp_path)["experiment"] == FL.DEVIATIONS_EXPERIMENT
    # the stamped sha must be the file's current one, and the file must stay read-only
    os.chmod(tmp_path / FL.DEVIATIONS_FILE, 0o644)
    with pytest.raises(FL.SingleLookError, match="writable"):
        FL.assert_deviations_stamped(good, tmp_path)
    os.chmod(tmp_path / FL.DEVIATIONS_FILE, 0o444)
    (tmp_path / FL.DEVIATIONS_FILE).chmod(0o644)
    (tmp_path / FL.DEVIATIONS_FILE).write_text("# changed after the stamp\n")
    os.chmod(tmp_path / FL.DEVIATIONS_FILE, 0o444)
    with pytest.raises(FL.SingleLookError, match="not its current one"):
        FL.assert_deviations_stamped(good, tmp_path)


def test_scoring_code_closure_covers_fevents_and_refuses_a_missing_entry(monkeypatch):
    """The scoring-code hash is the whole import closure, ``fevents.py`` and the shared event module included; a
    missing entry point is refused rather than silently dropped from the hash (§12)."""
    files = FL.scoring_code_files(strict=False)
    assert "sentinel/models/bioassess/fevents.py" in files
    assert "sentinel/models/bioassess/ftestlook.py" in files
    assert "sentinel/models/bioassess/ftrack.py" in files       # reached through fevents / ftestlook
    assert any(f.endswith("sentinel/eval/events.py") or f == "sentinel/eval/events.py" for f in files)
    assert all(not f.startswith("scripts/") or (ROOT / f).is_file() for f in files)
    assert "scripts/eval/bioassess_f_final.py" in FL.scoring_code_files()     # written in round 3 (amendment §8)
    scoring = set(FL.scoring_code_files())                                       # re-check R4: events.py's own
    assert {"sentinel/eval/ew_scoring.py", "sentinel/eval/hazards.py",              # relative imports are followed
            "sentinel/eval/early_warning.py"} <= scoring
    full = set(FL.code_closure(("sentinel/models/bioassess/fdev.py",)))          # relative imports resolved (F3)
    assert "sentinel/models/chemtox/tabpfn_model.py" in full
    assert {"sentinel/models/chemtox/features.py", "sentinel/models/chemtox/evaluate.py"} & full
    monkeypatch.setattr(FL, "SCORING_ENTRY", FL.SCORING_ENTRY + ("scripts/eval/bioassess_f_missing.py",))
    with pytest.raises(FL.SingleLookError, match="entry points do not exist"):
        FL.scoring_code_files()
    assert len(files) == len(set(files))


def test_snapshot_is_read_only_content_addressed_and_verified(tmp_path):
    """v11 item 3 carried over: the look runs from a read-only copy of the pinned files; the directory name is the
    hash of the contents; a snapshot edit is detected and an unlisted file is detected."""
    src = tmp_path / "live"
    (src / "sentinel").mkdir(parents=True)
    (src / "sentinel/a.py").write_text("A = 1\n")
    (src / "cfg.yaml").write_text("k: v\n")
    dest = tmp_path / "runs"
    dest.mkdir()
    blk = FL.make_snapshot(["sentinel/a.py", "cfg.yaml"], dest_root=dest, src_root=src)
    d = Path(blk["dir"])
    assert d.name == f"code_{blk['tree_sha256'][:16]}" and d.is_dir()
    assert not (d.stat().st_mode & 0o222) and not ((d / "cfg.yaml").stat().st_mode & 0o222)
    assert json.loads((d / FL.SNAPSHOT_MARKER).read_text())["live_root"] == str(src)
    assert FL.verify_snapshot({"code_snapshot": blk}, require_running=False) == d
    again = FL.make_snapshot(["sentinel/a.py", "cfg.yaml"], dest_root=dest, src_root=src)
    assert again["dir"] == blk["dir"]                            # identical contents are reused
    (src / "sentinel/a.py").write_text("A = 2\n")                # the live tree may change
    assert FL.verify_snapshot({"code_snapshot": blk}, require_running=False) == d
    other = FL.make_snapshot(["sentinel/a.py", "cfg.yaml"], dest_root=dest, src_root=src)
    assert other["dir"] != blk["dir"]                            # and never overwrites the pinned one
    os.chmod(d, 0o755)
    os.chmod(d / "cfg.yaml", 0o644)
    (d / "cfg.yaml").write_text("k: tampered\n")
    with pytest.raises(FL.SingleLookError, match="code snapshot files changed"):
        FL.verify_snapshot({"code_snapshot": blk}, require_running=False)
    (d / "cfg.yaml").write_text("k: v\n")
    (d / "unlisted.py").write_text("x = 1\n")
    with pytest.raises(FL.SingleLookError, match="file set changed"):
        FL.verify_snapshot({"code_snapshot": blk}, require_running=False)
    (d / "unlisted.py").unlink()
    with pytest.raises(FL.SingleLookError, match="not running from the pinned code snapshot"):
        FL.verify_snapshot({"code_snapshot": blk})               # real mode: the running tree must BE the snapshot


def test_locked_store_pin_reads_no_locked_value(tmp_path, monkeypatch):
    """The locked store is pinned by its manifest, the lock / codes / split files and the extractor's markers, and
    by the number of stored responses — never by opening a stored response."""
    monkeypatch.setattr(FL, "LIVE_ROOT", tmp_path)
    store, unlocked, manifests = tmp_path / "locked", tmp_path / "naiades_f", tmp_path / "manifests"
    for d in (store / "indices", unlocked, manifests):
        d.mkdir(parents=True)
    (store / "indices" / "page_a.csv.gz").write_bytes(b"\x1f\x8b never read by the pin")
    (manifests / "naiades_f_fetch.jsonl").write_text('{"endpoint": "indices"}\n')
    (unlocked / "EXTRACT_none.json").write_text('{"tables": {"indices_unlocked": 3}}')
    opened = []
    real_open = open

    def watched(p, *a, **k):
        opened.append(str(p))
        return real_open(p, *a, **k)

    monkeypatch.setattr(F, "locked_dir", lambda: store)
    monkeypatch.setattr(F, "unlocked_dir", lambda: unlocked)
    monkeypatch.setattr(FL.paths, "MANIFESTS", manifests)
    monkeypatch.setattr("builtins.open", watched)
    pin = FL.locked_store_pin()
    monkeypatch.setattr("builtins.open", real_open)
    assert pin["stored_response_files"] == 1 and pin["fetch_manifest_sha256"]
    assert list(pin["extract_markers"]) == ["EXTRACT_none.json"]
    assert not any(p.endswith(".csv.gz") for p in opened), [p for p in opened if p.endswith(".csv.gz")]


def _rec(tmp_path, snap, *, extra=None) -> dict:
    art = tmp_path / "art.json"
    art.write_text('{"a": 1}')
    from sentinel.core.registry import file_sha256

    rec = {"status": "frozen", "candidate_sha256": "x", "scoring_code_sha256": "c0de",
           "data_snapshots": {"locked_store": {}}, "candidates": {"F-A": {}}, "comparators": {"F-A": {}},
           "seeds": [0, 1, 2], "n_boot": 2000, "n_boot_confirmatory": 10000, "alpha": 0.05,
           "code_snapshot": snap, "holm_family": FL.HOLM_FAMILY,
           "artifacts": {str(art): file_sha256(art)}}
    rec.update(extra or {})
    return rec


def test_freeze_is_the_only_accepted_record_and_gates_come_first(tmp_path, monkeypatch):
    """Only the lead-written FREEZE is accepted, it must equal the candidate outside the freeze keys, its Holm
    family must be the protocol's, and the gates are checked BEFORE the record."""
    monkeypatch.setattr(FL, "LIVE_ROOT", tmp_path)
    monkeypatch.setattr(FL, "FREEZE_FILE", tmp_path / "freeze.json")
    monkeypatch.setattr(FL, "CANDIDATE_FILE", tmp_path / "candidate.json")
    calls = []
    monkeypatch.setattr(FL, "assert_gates", lambda *a, **k: calls.append("gates") or {})
    monkeypatch.setattr(FL, "verify_snapshot", lambda rec, require_running=True: Path(tmp_path))
    monkeypatch.setattr(FL, "scoring_code_sha256", lambda: "c0de")
    with pytest.raises(FL.SingleLookError, match="never accepted"):
        FL.load_freeze(tmp_path / "candidate.json")
    with pytest.raises(FL.SingleLookError, match="does not exist"):
        FL.load_freeze()
    assert calls == ["gates", "gates"]                           # the gates ran before anything was read
    rec = _rec(tmp_path, {"dir": str(tmp_path)})
    (tmp_path / "candidate.json").write_text(json.dumps({k: v for k, v in rec.items()
                                                         if k not in FL.FREEZE_ONLY_KEYS}))
    from sentinel.core.registry import file_sha256

    rec["candidate_sha256"] = file_sha256(tmp_path / "candidate.json")
    (tmp_path / "freeze.json").write_text(json.dumps(rec))
    got = FL.load_freeze()
    assert got["_sha256"] and got["status"] == "frozen"
    # a candidate record pretending to be a freeze
    (tmp_path / "freeze.json").write_text(json.dumps({**rec, "status": "candidate"}))
    with pytest.raises(FL.SingleLookError, match="not 'frozen'"):
        FL.load_freeze()
    # the wrong Holm family
    (tmp_path / "freeze.json").write_text(json.dumps({**rec, "holm_family": 12}))
    with pytest.raises(FL.SingleLookError, match="Holm family"):
        FL.load_freeze()
    # the candidate changed after the freeze
    (tmp_path / "freeze.json").write_text(json.dumps(rec))
    (tmp_path / "candidate.json").write_text(json.dumps({"status": "candidate"}))
    with pytest.raises(FL.SingleLookError, match="does not match the candidate"):
        FL.load_freeze()
    # the scoring code changed after the freeze
    (tmp_path / "candidate.json").write_text(json.dumps({k: v for k, v in rec.items()
                                                         if k not in FL.FREEZE_ONLY_KEYS}))
    monkeypatch.setattr(FL, "scoring_code_sha256", lambda: "other")
    with pytest.raises(FL.SingleLookError, match="scoring code changed"):
        FL.load_freeze()


def _look(tmp_path, monkeypatch):
    run = tmp_path / "run"
    run.mkdir()
    root, reg = run / "look", run / "registry.jsonl"
    monkeypatch.setattr(FL, "REGISTRY", reg)
    from sentinel.core import registry

    monkeypatch.setattr(registry, "code_state", lambda: {"toy": True})
    return run, root, reg


def test_claim_units_seal_and_single_shot_scoring(tmp_path, monkeypatch):
    """The whole sequence on toy files: one claim; write-once units that a second chunk never replaces; one seal;
    labels only after it; one locked registry append; no second scoring run."""
    run, root, reg = _look(tmp_path, monkeypatch)
    rec = {"_path": "toy", "_sha256": "f00d", "code_snapshot": {"dir": str(tmp_path)}}
    me = FL.claim(rec, "lead", run, root=root, registry_path=reg)
    assert me["holm_family"] == F.HOLM_FAMILY == 72 and not ((root / "F_TEST_LOOK.json").stat().st_mode & 0o222)
    with pytest.raises(FL.SingleLookError, match="already claimed"):
        FL.claim(rec, "lead", run, root=root, registry_path=reg)
    assert FL.require_open_claim(root, reg, run_dir=run, freeze_sha256="f00d")
    with pytest.raises(FL.SingleLookError, match="different freeze record"):
        FL.require_open_claim(root, reg, run_dir=run, freeze_sha256="other")
    with pytest.raises(FL.SingleLookError, match="belongs to"):
        FL.require_open_claim(root, reg, run_dir=tmp_path / "elsewhere")
    FL.mark_inputs({"run_dir": str(run), "tracks": list(F.TRACKS)}, root=root)
    with pytest.raises(FL.SingleLookError, match="already written"):
        FL.mark_inputs({}, root=root)
    assert FL.inputs_info(root)["tracks"] == list(F.TRACKS)
    # labels refuse before the seal and before the scoring phase
    with pytest.raises(FL.SingleLookError):
        FL.require_scoring(root, reg, tmp_path)
    # write-once units
    df = pd.DataFrame({"y": [1.0, 2.0]}, index=["fr:1", "fr:2"])
    key = "leaf_F-A_rf_g01_s0"
    assert FL.unit_lock(run, key)
    assert FL.unit_write(run, key, df, {"unit": {"track": "F-A"}, "rows": 2}) is True
    FL.unit_unlock(run, key)
    first = (FL.unit_dir(run, key) / "pred.parquet").stat().st_mtime_ns
    assert FL.unit_write(run, key, df, {"unit": {"track": "F-A"}, "rows": 2}) is False   # never replaced
    assert (FL.unit_dir(run, key) / "pred.parquet").stat().st_mtime_ns == first
    back, meta = FL.unit_read(run, key)
    assert list(back["y"]) == [1.0, 2.0] and meta["key"] == key
    os.chmod(FL.unit_dir(run, key) / "pred.parquet", 0o644)
    pd.DataFrame({"y": [9.0, 9.0]}, index=["fr:1", "fr:2"]).to_parquet(FL.unit_dir(run, key) / "pred.parquet")
    with pytest.raises(FL.SingleLookError, match="changed on disk"):
        FL.unit_read(run, key)
    # seal
    pred = run / "predictions"
    (pred / "F-A").mkdir(parents=True)
    df.to_parquet(pred / "F-A" / "rf__s0.parquet")
    ref = FL.seal_predictions(pred, root=root, registry_path=reg)
    assert ref["n_files"] == 1 and (root / "PREDICTIONS_SAVED.json").is_file()
    assert [r["metric"] for r in FL.registry_rows(registry_path=reg)] == ["look_claimed", "predictions_sealed"]
    with pytest.raises(FL.SingleLookError, match="already sealed"):
        FL.seal_predictions(pred, root=root, registry_path=reg)
    with pytest.raises(FL.SingleLookError, match="sealed"):
        FL.require_open_claim(root, reg, run_dir=run)            # no unit may be written after the seal
    assert FL.check_sealed(root=root, registry_path=reg) == pred
    os.chmod(pred / "F-A" / "rf__s0.parquet", 0o644)
    pd.DataFrame({"y": [3.0, 4.0]}, index=["fr:1", "fr:2"]).to_parquet(pred / "F-A" / "rf__s0.parquet")
    with pytest.raises(FL.SingleLookError, match="sealed prediction files changed"):
        FL.check_sealed(root=root, registry_path=reg)
    df.to_parquet(pred / "F-A" / "rf__s0.parquet")
    assert FL.check_sealed(root=root, registry_path=reg) == pred
    # single-shot scoring
    assert FL.begin_scoring("lead", run, root=root, registry_path=reg) == pred
    with pytest.raises(FL.SingleLookError, match="never resumed"):
        FL.begin_scoring("lead", run, root=root, registry_path=reg)
    assert FL.begin_scoring("lead", run, rescore=True, root=root, registry_path=reg) == pred
    assert (root / "RESCORE_1.json").is_file()
    pending = run / "rows.jsonl"
    pending.write_text("".join(json.dumps({"workstream": "bioassess", "experiment": FL.EXPERIMENT,
                                           "metric": "r2_anomaly", "value": 0.1, "split": f"F-A_test_{i}"}) + "\n"
                               for i in range(3)))
    assert FL.flush_rows(pending, registry_path=reg) == 3
    assert len(FL.scoring_rows(reg)) == 3
    with pytest.raises(FL.SingleLookError, match="no second append"):
        FL.flush_rows(pending, registry_path=reg)
    with pytest.raises(FL.SingleLookError, match="already exist"):
        FL.begin_scoring("lead", run, root=root, registry_path=reg)
    FL.mark_scored({"n_rows": 3}, root=root)
    assert json.loads((root / "SCORED.json").read_text())["n_rows"] == 3
    assert FL.open_claim(root) is None                           # the look is spent
    with pytest.raises(FL.SingleLookError, match="spent"):
        FL.claim(rec, "lead", run, root=root, registry_path=reg)


def test_a_stopped_scoring_run_is_recorded(tmp_path, monkeypatch):
    """Any stop of a scoring process is recorded as an abort, with a marker and a non-scoring registry row."""
    run, root, reg = _look(tmp_path, monkeypatch)
    FL.claim({"_sha256": "f00d"}, "lead", run, root=root, registry_path=reg)
    FL.record_abort(KeyboardInterrupt("stopped by hand"), root=root, registry_path=reg)
    FL.record_abort(SystemExit("SIGTERM"), root=root, registry_path=reg)
    marks = sorted(p.name for p in root.glob("ABORTED_*.json"))
    assert len(marks) == 2
    rows = [r for r in FL.registry_rows(registry_path=reg) if r["metric"] == "look_aborted"]
    assert len(rows) == 2 and "KeyboardInterrupt" in rows[0]["notes"]
    assert FL.scoring_rows(reg) == []                            # an abort is not a scoring row
