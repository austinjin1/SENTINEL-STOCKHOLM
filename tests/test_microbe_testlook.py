# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Single-look guard of the M3 test scorer (sentinel/models/microbe/testlook.py). All files live in tmp_path;
the real registry, runs folder and freeze directory are never touched."""

import datetime as dt
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from sentinel.core import paths
from sentinel.models.microbe import testlook as TL

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture()
def sandbox(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "RUNS_ROOT", tmp_path / "runs")
    monkeypatch.setattr(paths, "REGISTRY_PATH", tmp_path / "registry.jsonl")
    fdir = tmp_path / "prereg"
    fdir.mkdir()
    (fdir / "microbe_split.json").write_text("{}")
    monkeypatch.setattr(TL, "FREEZE_DIR", fdir)
    return tmp_path, fdir


def _freeze(fdir, name=TL.FREEZE_NAME, **over):
    rec = {"created": "2026-11-10", "status": "FROZEN", "authorised_by": "lead", "model": {"name": "x"},
           "split_sha256": TL.sha_file(fdir / "microbe_split.json"), "scoring_code_sha256": "abc",
           "looks": {"M3/test": {}}, "data_snapshots": {"d": {}}, "artifacts": {"a": "b"}}
    rec.update(over)
    (fdir / name).write_text(json.dumps(rec))
    return fdir / name


def test_candidate_and_unauthorised_freezes_are_refused(sandbox):
    _, fdir = sandbox
    with pytest.raises(TL.ProtectedDataError):
        TL.load_freeze(_freeze(fdir, TL.CANDIDATE_NAME), check_code=False)            # candidate file name
    for over in ({"status": "CANDIDATE"}, {"authorised_by": ""}, {"NOT_A_FREEZE": True}, {"candidate": True}):
        with pytest.raises(TL.ProtectedDataError):
            TL.load_freeze(_freeze(fdir, **over), check_code=False)
    fr = TL.load_freeze(_freeze(fdir), check_code=False)
    assert fr["_sha256"]
    with pytest.raises(TL.ProtectedDataError):                                         # code hash checked
        TL.load_freeze(_freeze(fdir))


def test_claim_is_exclusive_and_refuses_existing_test_rows(sandbox):
    tmp, fdir = sandbox
    fr = TL.load_freeze(_freeze(fdir), check_code=False)
    paths.REGISTRY_PATH.write_text(json.dumps({"workstream": TL.WORKSTREAM, "experiment": "microbe_test",
                                               "metric": "r2"}) + "\n")
    with pytest.raises(TL.ProtectedDataError):
        TL.claim("M3/test", fr)
    paths.REGISTRY_PATH.write_text("")
    TL.claim("M3/test", fr)
    assert TL.look_dir("M3/test").joinpath("TEST_LOOK.json").exists()
    with pytest.raises(TL.ProtectedDataError):                                         # claim row now exists
        TL.claim("M3/test", fr)


def test_access_closes_at_sealing_and_sealed_folder_is_verified(sandbox):
    tmp, fdir = sandbox
    fr = TL.load_freeze(_freeze(fdir), check_code=False)
    with pytest.raises(TL.ProtectedDataError):
        TL.require_open_claim()
    TL.claim("M3/test", fr)
    assert TL.require_open_claim(fr["_sha256"]) == "M3/test"
    d = TL.pred_dir("M3/test")
    d.mkdir(parents=True)
    (d / "timeout__x.parquet").write_bytes(b"pred")
    TL.seal_predictions("M3/test")
    with pytest.raises(TL.ProtectedDataError):                                         # access closed
        TL.require_open_claim()
    assert TL.check_sealed("M3/test") == d
    (d / "extra.parquet").write_bytes(b"x")                                            # unlisted file
    with pytest.raises(TL.ProtectedDataError):
        TL.check_sealed("M3/test")
    (d / "extra.parquet").unlink()
    TL.assert_no_scoring_rows("M3/test")
    with open(paths.REGISTRY_PATH, "a") as fh:                                         # a scoring row exists
        fh.write(json.dumps({"workstream": TL.WORKSTREAM, "experiment": "M3/test", "metric": "r2"}) + "\n")
    with pytest.raises(TL.ProtectedDataError):
        TL.assert_no_scoring_rows("M3/test")                                           # --rescore-from-saved refused
    TL.mark_scored("M3/test", {})
    with pytest.raises(TL.ProtectedDataError):
        TL.check_sealed("M3/test")


def test_sealed_files_must_match_registry_sealed_row(sandbox):
    tmp, fdir = sandbox
    fr = TL.load_freeze(_freeze(fdir), check_code=False)
    TL.claim("M3/test", fr)
    d = TL.pred_dir("M3/test")
    d.mkdir(parents=True)
    (d / "p.parquet").write_bytes(b"pred")
    TL.seal_predictions("M3/test")
    rows = [json.loads(x) for x in paths.REGISTRY_PATH.read_text().splitlines()]
    for r in rows:
        if r.get("metric") == "predictions_sealed":
            r["extra"]["sha256sums"] = "0" * 64
    paths.REGISTRY_PATH.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(TL.ProtectedDataError):
        TL.check_sealed("M3/test")


def test_holdout_loader_needs_open_claim(sandbox):
    from sentinel.models.microbe.design import load_design

    with pytest.raises(TL.ProtectedDataError):
        load_design(allow_holdout=True)


def test_code_hash_covers_events_import_closure():
    files = set(TL.frozen_files())
    for f in ("sentinel/eval/events.py", "sentinel/eval/ew_scoring.py", "sentinel/eval/hazards.py",
              "sentinel/eval/early_warning.py", "sentinel/eval/metrics.py", "sentinel/eval/bootstrap.py",
              "sentinel/eval/__init__.py", "sentinel/events/microbe.py", "scripts/eval/microbe_final.py",
              "sentinel/models/microbe/testlook.py", "sentinel/models/microbe/baselines.py",
              "configs/events/microbe.yaml"):
        assert f in files, f


def test_claim_is_tied_to_pid_and_host(sandbox, monkeypatch):
    import os

    tmp, fdir = sandbox
    fr = TL.load_freeze(_freeze(fdir), check_code=False)
    TL.claim("M3/test", fr)
    assert TL.require_open_claim() == "M3/test"
    monkeypatch.setattr(os, "getpid", lambda: -1)            # another process
    with pytest.raises(TL.ProtectedDataError):
        TL.require_open_claim()


# ------------------------------------------------------------------------------------------------ lead N-4, N-6
def _final():
    spec = importlib.util.spec_from_file_location("microbe_final_n4", REPO / "scripts/eval/microbe_final.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_n4_the_preload_imports_every_scoring_module_and_never_tabpfn(tmp_path):
    """Lead N-4 (fails on 2c07deed365e: no preload). In a clean interpreter, ``preload_scoring_modules`` imports
    every ``sentinel`` module of the scoring code's import closure. It never imports the TabPFN library (no-TabPFN
    ruling) or torch."""
    probe = tmp_path / "preload_probe.py"
    probe.write_text(
        "import json, sys\n"
        "from sentinel.models.microbe import testlook as TL\n"
        "names = TL.preload_scoring_modules()\n"
        "want = sorted({r[:-3].replace('/', '.').removesuffix('.__init__') for r in TL.import_closure()\n"
        "               if r.startswith('sentinel/') and r.endswith('.py')})\n"
        "print(json.dumps({'names': names, 'want': want, 'missing': [n for n in want if n not in sys.modules],\n"
        "                  'heavy': [m for m in sys.modules if m.split('.')[0] in ('tabpfn', 'torch')]}))\n")
    out = subprocess.run([sys.executable, "-B", str(probe)], capture_output=True, text=True, cwd=str(REPO),
                         env={**os.environ, "PYTHONPATH": str(REPO)}, timeout=900)
    assert out.returncode == 0, out.stderr[-2000:]
    rec = json.loads(out.stdout.strip().splitlines()[-1])
    assert rec["names"] == rec["want"] and len(rec["want"]) > 10
    assert rec["missing"] == [] and rec["heavy"] == []


def test_n4_the_recheck_refuses_a_changed_scoring_code():
    """Lead N-4 (fails on 2c07deed365e)."""
    now = TL.scoring_code_sha256()
    assert TL.recheck_scoring_code({"scoring_code_sha256": now}) == now
    with pytest.raises(TL.ProtectedDataError, match="scoring refused"):
        TL.recheck_scoring_code({"scoring_code_sha256": "0" * 64})


@pytest.mark.parametrize("rescore", [False, True], ids=["claim", "rescore_from_saved"])
def test_n4_main_preloads_before_the_claim_and_rechecks_the_hash_immediately_before_scoring(monkeypatch, rescore):
    """Lead N-4 (fails on 2c07deed365e). The driver's order is: preload every scoring module, then the freeze (with
    its hash check) and the pre-claim checks, then the claim (or the rescore guard), then the hash re-check, then
    ``score``. A hash that changed after the claim refuses before ``score``."""
    from sentinel.models.microbe import prefit_look as PLK

    FIN = _final()
    calls, code = [], {"now": "0" * 64}
    fr = {"looks": {"M3/test": {}}, "scoring_code_sha256": "f" * 64}

    def rec(name, value=None):
        def f(*a, **k):
            calls.append(name)
            return value
        return f

    monkeypatch.setattr(TL, "preload_scoring_modules", rec("preload", []))
    monkeypatch.setattr(TL, "load_freeze", rec("load_freeze", fr))
    for name in ("verify_data_pins", "verify_artifacts", "verify_governing", "assert_no_scoring_rows", "claim",
                 "mark_scored"):
        monkeypatch.setattr(TL, name, rec(name, {}))
    for name in ("check_event_maps", "install_signal_abort", "predict_and_seal"):
        monkeypatch.setattr(FIN, name, rec(name, {}))
    monkeypatch.setattr(FIN, "score", rec("score", {}))
    monkeypatch.setattr(PLK, "check_before_claim", rec("check_before_claim", {}))
    monkeypatch.setattr(TL, "scoring_code_sha256", lambda root=None: calls.append("code_hash") or code["now"])
    monkeypatch.setattr(TL, "_log", rec("audit_row"))                     # the refusal's audit row (never the real registry)
    argv = ["--look", "M3/test"] + (["--rescore-from-saved"] if rescore else [])
    with pytest.raises(TL.ProtectedDataError, match="scoring refused"):
        FIN.main(argv)                                                  # the code changed: nothing is scored
    assert calls[0] == "preload" and calls[1] == "load_freeze" and calls[-2:] == ["code_hash", "audit_row"]
    assert "score" not in calls and "mark_scored" not in calls
    gate = "assert_no_scoring_rows" if rescore else "claim"
    assert calls.index(gate) < calls.index("code_hash")
    calls.clear()
    code["now"] = "f" * 64                                              # the code unchanged: it scores
    FIN.main(argv)
    assert calls[0] == "preload" and calls[-3:] == ["code_hash", "score", "mark_scored"]


def test_n6_state_files_record_utc_with_an_offset(sandbox):
    """Lead N-6 (fails on 2c07deed365e: naive local time). Every state file of a look records UTC with its offset."""
    _, fdir = sandbox
    fr = TL.load_freeze(_freeze(fdir), check_code=False)
    TL.claim("M3/test", fr)
    d = TL.pred_dir("M3/test")
    d.mkdir(parents=True, exist_ok=True)
    (d / "x.parquet").write_text("x")
    TL.seal_predictions("M3/test")
    TL.mark_scored("M3/test", {"status": "scored"})
    TL.claim("M3/test_b", fr)
    TL.abort("M3/test_b", "test")
    got = {}
    for look, f, key in (("M3/test", "TEST_LOOK.json", "claimed"), ("M3/test", "PREDICTIONS_SAVED.json", "saved"),
                         ("M3/test", "SCORED.json", "scored"), ("M3/test_b", "ABORTED.json", "aborted")):
        got[key] = dt.datetime.fromisoformat(json.loads((TL.look_dir(look) / f).read_text())[key])
    assert all(v.utcoffset() == dt.timedelta(0) for v in got.values()), got


# ------------------------------------------------------------------------------------------------ the refusal audit row
def _sealed_look(sandbox):
    _, fdir = sandbox
    fr = TL.load_freeze(_freeze(fdir), check_code=False)
    TL.claim("M3/test", fr)
    d = TL.pred_dir("M3/test")
    d.mkdir(parents=True, exist_ok=True)
    (d / "x.parquet").write_text("x")
    TL.seal_predictions("M3/test")
    return fr


def _refusal_kept_the_rescore_open(expected_reason):
    rows = [json.loads(x) for x in paths.REGISTRY_PATH.read_text().splitlines() if x.strip()]
    audit = [r for r in rows if r["metric"] == "scoring_refused"]
    assert len(audit) == 1 and audit[0]["extra"]["reason"] == expected_reason
    TL.assert_no_scoring_rows("M3/test")                             # --rescore-from-saved stays possible
    TL.check_sealed("M3/test")                                       # sealed, not scored
    assert not (TL.look_dir("M3/test") / "SCORED.json").exists()
    return audit[0]["extra"]


def test_audit_a_mismatch_refusal_writes_a_setup_row_and_keeps_the_rescore(sandbox):
    """Lead 2026-12-09 (fails on 0d9282d717af: no audit row). A changed scoring code refuses, with one
    ``scoring_refused`` setup row (reason, expected and actual hashes), and the rescore path stays open."""
    fr = _sealed_look(sandbox)
    with pytest.raises(TL.ProtectedDataError, match="scoring refused"):
        TL.recheck_scoring_code({**fr, "scoring_code_sha256": "0" * 64}, look="M3/test")
    ex = _refusal_kept_the_rescore_open("mismatch")
    assert ex["expected"] == "0" * 64 and ex["actual"] == TL.scoring_code_sha256() and ex["error"] is None


def test_audit_an_unparseable_file_refuses_with_its_error_and_keeps_the_rescore(sandbox, tmp_path):
    """Lead 2026-12-09 (fails on 0d9282d717af: the SyntaxError escaped unaudited). A closure file left unparseable
    (here the driver entry point of a scratch root) refuses, with the error on the audit row; the rescore stays open."""
    fr = _sealed_look(sandbox)
    root = tmp_path / "code"
    (root / "scripts" / "eval").mkdir(parents=True)
    (root / "scripts" / "eval" / "microbe_final.py").write_text("import (\n")      # caught mid-edit
    with pytest.raises(TL.ProtectedDataError, match="hash error"):
        TL.recheck_scoring_code(fr, root=root, look="M3/test")
    ex = _refusal_kept_the_rescore_open("hash error")
    assert ex["actual"] is None and ex["error"].startswith("SyntaxError")


def test_audit_a_failed_audit_write_never_stops_the_refusal(sandbox, monkeypatch):
    """Lead 2026-12-09: if the audit row cannot be written, the refusal still propagates."""
    fr = _sealed_look(sandbox)

    def broken(*a, **k):
        raise OSError("registry not writable")

    monkeypatch.setattr(TL, "_log", broken)
    with pytest.raises(TL.ProtectedDataError, match="scoring refused"):
        TL.recheck_scoring_code({**fr, "scoring_code_sha256": "0" * 64}, look="M3/test")
