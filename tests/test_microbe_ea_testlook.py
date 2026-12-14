# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Single-look guard of the EA transfer look (sentinel/models/microbe/testlook_ea.py). Everything lives in
tmp_path: the real registry, runs folder, freeze directory, code root and data root are never touched. One test
reads the real repository, read-only (the code-hash closure).

Sandbox sentinel (re-review finding B4, 2026-11-14: an earlier revision of this file wrote a 4-byte stub into the
real runs root when ``monkeypatch.undo()`` reverted the fixture's roots mid-test): the real runs root is captured at
import, before any fixture runs, and every test asserts before AND after that ``<real runs root>/microbe/test_looks``
does not exist. ``monkeypatch.undo()`` is not used anywhere in this file; nested overrides use
``pytest.MonkeyPatch.context()``."""

import hashlib
import json
import os
import socket

import pytest

from sentinel.core import paths
from sentinel.models.microbe import testlook_ea as TE

REAL_RUNS_ROOT = paths.RUNS_ROOT                 # captured at import: the fixture has not patched anything yet
REAL_LOOKS_DIR = REAL_RUNS_ROOT / "microbe" / "test_looks"

CONF = ["log_sc", "log_cl", "ph"]
LOOK = "M3E/test"
IDS_REC = {"design": "A", "h4": "not_run", "groups_scored": 22, "confirmatory_determinands": CONF}


@pytest.fixture(autouse=True)
def no_escape_from_the_sandbox():
    assert not REAL_LOOKS_DIR.exists(), f"{REAL_LOOKS_DIR} exists before the test: real state, not a sandbox"
    yield
    assert not REAL_LOOKS_DIR.exists(), f"a test wrote into the real runs root: {REAL_LOOKS_DIR}"


@pytest.fixture()
def sandbox(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "RUNS_ROOT", tmp_path / "runs")
    monkeypatch.setattr(paths, "REGISTRY_PATH", tmp_path / "registry.jsonl")
    monkeypatch.setattr(paths, "DATA_ROOT", tmp_path / "data")
    monkeypatch.setattr(paths, "REPO_ROOT", tmp_path / "repo")
    code = tmp_path / "repo"
    (code / "scripts" / "eval").mkdir(parents=True)
    (code / "scripts" / "eval" / "microbe_ea_final.py").write_text("# driver stub for the guard tests\n")
    monkeypatch.setattr(TE, "CODE_ROOT", code)
    fdir = tmp_path / "prereg"
    fdir.mkdir()
    monkeypatch.setattr(TE, "FREEZE_DIR", fdir)
    _write_ids(fdir, IDS_REC)
    labels = tmp_path / "labels"
    labels.mkdir()
    lf = labels / TE.LABEL_NAME
    lf.write_bytes(b"x" * TE.LABEL_SIZE)
    monkeypatch.setattr(TE, "LABEL_MD5", hashlib.md5(lf.read_bytes()).hexdigest())   # the test bytes, not the real file
    return tmp_path, fdir, lf


def _write_ids(fdir, rec):
    ids = fdir / TE.IDS_NAME
    if ids.exists():
        os.chmod(ids, 0o644)
        ids.unlink()
    ids.write_text(json.dumps(rec))
    os.chmod(ids, 0o444)
    return ids


def _freeze(fdir, lf, name=TE.FREEZE_NAME, **over):
    ids = fdir / TE.IDS_NAME
    rec = {"created": "2026-11-20", "status": "FROZEN", "authorised_by": "lead", "models": {"primary": "x"},
           "comparators": ["warren_rf"], "ids_sha256": TE.sha_file(ids) if ids.is_file() else "0" * 64,
           "scoring_code_sha256": "abc", "looks": {LOOK: {}}, "data_snapshots": {"d": {}}, "artifacts": {"a": "b"},
           "label_file": {"path": str(lf), "size": TE.LABEL_SIZE, "md5": TE.LABEL_MD5,
                          "sha256": TE.sha_file(lf) if lf.is_file() else "0" * 64},
           "design": {"design": "A", "h4": "not_run", "groups_scored": 22, "confirmatory_determinands": CONF}}
    rec.update(over)
    (fdir / name).write_text(json.dumps(rec))
    return fdir / name


def _load(fdir, lf, **over):
    return TE.load_freeze(_freeze(fdir, lf, **over), check_code=False)


def _row(**kw):
    rec = {"workstream": TE.WORKSTREAM}
    rec.update(kw)
    return json.dumps(rec) + "\n"


def _append(*rows):
    with open(paths.REGISTRY_PATH, "a") as fh:
        fh.write("".join(rows))


def _rows():
    if not paths.REGISTRY_PATH.is_file():
        return []
    return [json.loads(line) for line in paths.REGISTRY_PATH.read_text().splitlines() if line.strip()]


def _stage(look, content=b"pred"):
    """Write a prediction stub under the (patched) runs root. Only ever called after the sandbox fixture."""
    assert paths.RUNS_ROOT != REAL_RUNS_ROOT, "refusing to stage a file under the real runs root"
    d = TE.pred_dir(look)
    d.mkdir(parents=True, exist_ok=True)
    (d / "preds.parquet").write_bytes(content)
    return d


def _seal(look, fr, content=b"pred"):
    _stage(look, content)
    return TE.seal_predictions(look, fr)


# --------------------------------------------------------------------------- freeze
def test_candidate_and_unauthorised_freezes_are_refused(sandbox):
    _, fdir, lf = sandbox
    with pytest.raises(TE.ProtectedDataError):
        TE.load_freeze(_freeze(fdir, lf, TE.CANDIDATE_NAME), check_code=False)        # candidate file name
    for over in ({"status": "CANDIDATE"}, {"authorised_by": ""}, {"NOT_A_FREEZE": True}, {"candidate": True},
                 {"looks": {"M3/test": {}}}, {"looks": ["M3E/test"]}):
        with pytest.raises(TE.ProtectedDataError):
            _load(fdir, lf, **over)
    fr = _load(fdir, lf)
    assert fr["_sha256"] == TE.sha_file(fdir / TE.FREEZE_NAME)
    with pytest.raises(TE.ProtectedDataError):                                         # code hash checked
        TE.load_freeze(_freeze(fdir, lf))


def test_freeze_must_be_the_named_file_in_the_freeze_directory(sandbox, tmp_path):
    tmp, fdir, lf = sandbox
    other = tmp / "elsewhere"
    other.mkdir()
    good = _freeze(fdir, lf)
    (other / TE.FREEZE_NAME).write_bytes(good.read_bytes())                            # right name, wrong directory
    with pytest.raises(TE.ProtectedDataError):
        TE.load_freeze(other / TE.FREEZE_NAME, check_code=False)
    (fdir / "FREEZE_microbe.json").write_bytes(good.read_bytes())                      # right directory, wrong name
    with pytest.raises(TE.ProtectedDataError):
        TE.load_freeze(fdir / "FREEZE_microbe.json", check_code=False)
    with pytest.raises(TE.ProtectedDataError):                                         # missing file
        TE.load_freeze(fdir / "missing" / TE.FREEZE_NAME, check_code=False)
    assert TE.load_freeze(good, check_code=False)["_path"] == str(good)
    assert TE.load_freeze(check_code=False)["_path"] == str(good)                      # the default path is that file


def test_every_freeze_key_is_required(sandbox):
    tmp, fdir, lf = sandbox
    for key in TE.FREEZE_KEYS:
        rec = json.loads(_freeze(fdir, lf).read_text())
        del rec[key]
        (fdir / TE.FREEZE_NAME).write_text(json.dumps(rec))
        with pytest.raises(TE.ProtectedDataError):
            TE.load_freeze(check_code=False)
        rec[key] = "" if key not in ("looks", "design", "label_file", "data_snapshots", "artifacts") else {}
        (fdir / TE.FREEZE_NAME).write_text(json.dumps(rec))
        with pytest.raises(TE.ProtectedDataError):                                     # empty counts as missing
            TE.load_freeze(check_code=False)
    assert _load(fdir, lf)


def test_freeze_needs_the_driver_and_a_frozen_ids_file(sandbox):
    tmp, fdir, lf = sandbox
    _load(fdir, lf)
    drv = TE.CODE_ROOT / "scripts" / "eval" / "microbe_ea_final.py"
    drv.unlink()
    with pytest.raises(TE.ProtectedDataError):                 # no scorer on disk -> no freeze
        _load(fdir, lf)
    drv.write_text("#\n")
    for bad in ("0" * 64, "ABC", TE.sha_file(fdir / TE.IDS_NAME).upper()[:63]):
        with pytest.raises(TE.ProtectedDataError):
            _load(fdir, lf, ids_sha256=bad)
    assert _load(fdir, lf, ids_sha256=TE.sha_file(fdir / TE.IDS_NAME).upper())      # case-insensitive digest
    ids = fdir / TE.IDS_NAME
    os.chmod(ids, 0o644)
    with pytest.raises(TE.ProtectedDataError):                 # not 0444
        _load(fdir, lf)
    os.chmod(ids, 0o444)
    _write_ids(fdir, [1, 2])
    with pytest.raises(TE.ProtectedDataError):                 # not an object
        _load(fdir, lf)
    os.chmod(ids, 0o644)
    ids.unlink()
    with pytest.raises(TE.ProtectedDataError):                 # no ids file at all
        _load(fdir, lf, ids_sha256="0" * 64)


def test_design_a_facts_are_checked_in_freeze_and_ids_file(sandbox):
    tmp, fdir, lf = sandbox
    base = {"design": "A", "h4": "not_run", "groups_scored": 22, "confirmatory_determinands": CONF}
    for bad in ({"design": "B"}, {"h4": "run"}, {"groups_scored": 7}, {"confirmatory_determinands": ["log_sc"]},
                {"confirmatory_determinands": CONF + ["log_no3"]}, {"confirmatory_determinands": []},
                {"confirmatory_determinands": "log_sc"}):
        with pytest.raises(TE.ProtectedDataError):             # freeze side
            _load(fdir, lf, design={**base, **bad})
    with pytest.raises(TE.ProtectedDataError):
        _load(fdir, lf, design="A")
    for bad in ({"design": "B"}, {"h4": "run"}, {"groups_scored": 7}, {"confirmatory_determinands": ["log_sc"]},
                {"confirmatory_determinands": None}):
        _write_ids(fdir, {**IDS_REC, **bad})                   # ids-file side, freeze correct
        with pytest.raises(TE.ProtectedDataError):
            _load(fdir, lf)
    for missing in ("design", "h4", "groups_scored"):
        rec = {k: v for k, v in IDS_REC.items() if k != missing}
        _write_ids(fdir, rec)
        with pytest.raises(TE.ProtectedDataError):
            _load(fdir, lf)
    _write_ids(fdir, IDS_REC)
    assert _load(fdir, lf)


def test_label_block_pins_and_firewall(sandbox):
    tmp, fdir, lf = sandbox
    lb = {"path": str(lf), "size": TE.LABEL_SIZE, "md5": TE.LABEL_MD5, "sha256": TE.sha_file(lf)}
    for bad in ({"size": 1}, {"md5": "f" * 32}, {"md5": TE.LABEL_MD5[:31]}, {"sha256": "nothex"},
                {"sha256": "0" * 63}, {"path": "relative/water_chem.csv"},
                {"path": str(tmp / "repo" / "water_chem.csv")}, {"path": str(tmp / "data" / "water_chem.csv")},
                {"path": str(tmp / "runs" / "water_chem.csv")}, {"path": str(tmp / "labels" / "other.csv")}):
        with pytest.raises(TE.ProtectedDataError):
            _load(fdir, lf, label_file={**lb, **bad})
    with pytest.raises(TE.ProtectedDataError):
        _load(fdir, lf, label_file="x")
    fr = _load(fdir, lf, label_file={**lb, "sha256": lb["sha256"].upper(), "md5": TE.LABEL_MD5.upper()})
    assert fr["label_file"]["sha256"] == lb["sha256"]          # normalised to lower case at load (B3)
    assert fr["label_file"]["md5"] == TE.LABEL_MD5


def test_no_public_function_returns_the_label_path_outside_the_window():
    """Ruling: the pin verifier is private; `label_file` is the only public way to the label path."""
    assert not hasattr(TE, "verify_label_pin")
    public = [n for n in dir(TE) if not n.startswith("_") and callable(getattr(TE, n))]
    returns_label = [n for n in public if n in ("label_file",)]
    assert returns_label == ["label_file"]
    assert "_verify_label_pin" in dir(TE)


# --------------------------------------------------------------------------- claim
def test_claim_is_exclusive_and_refuses_used_rows_but_not_setup_rows(sandbox):
    tmp, fdir, lf = sandbox
    fr = _load(fdir, lf)
    for row in (_row(experiment="microbe_ea_test", metric="rho"),
                _row(experiment="x", split="M3E/test single pass", metric="look_claimed"),
                _row(experiment="x", split="ea_england/m3e_test", metric="rho"),
                _row(experiment=LOOK, metric="look_aborted"),
                _row(experiment="other", split="M3E/test/geo", metric="predictions_sealed")):
        paths.REGISTRY_PATH.write_text(row)
        with pytest.raises(TE.ProtectedDataError):
            TE.claim(LOOK, fr)
    # label-free pre-look rows of dev02 §5.3 do not block the only look (lead ruling 4)
    paths.REGISTRY_PATH.write_text("".join(_row(experiment="microbe_ea_test", split="ea_england/ids", metric=m)
                                           for m in TE.PRE_LOOK_METRICS))
    TE.claim(LOOK, fr)
    assert TE.look_dir(LOOK).joinpath("TEST_LOOK.json").exists()
    assert TE.require_open_claim() == LOOK
    with pytest.raises(TE.ProtectedDataError):                 # claim row now exists
        TE.claim(LOOK, fr)
    with pytest.raises(TE.ProtectedDataError):
        TE.look_dir("M3/test")
    with pytest.raises(TE.ProtectedDataError):                 # freeze without a block for the look
        TE.claim(LOOK, {**fr, "looks": {}})


def test_a_stray_pre_look_row_is_recoverable_by_a_superseding_retraction(sandbox):
    """Ruling: a wrongly named §5.3 row must not kill the only look permanently. A lead row with metric
    'retracted' that supersedes it removes it from the guard's view; the retraction itself does not block."""
    tmp, fdir, lf = sandbox
    fr = _load(fdir, lf)
    stray = _row(id="stray1", experiment="microbe_ea_test", split="ea_england/ids", metric="n_ids", value=1620)
    paths.REGISTRY_PATH.write_text(stray)
    with pytest.raises(TE.ProtectedDataError):                 # a scoring-shaped row blocks
        TE.claim(LOOK, fr)
    _append(_row(id="fix1", experiment="microbe_ea_test", split="ea_england/ids", metric="retracted",
                 supersedes="stray1", value=1))
    assert TE.scoring_rows() == []
    TE.claim(LOOK, fr)                                         # unblocked
    # a retraction that supersedes a SCORING row of the look does not reopen scoring
    _seal(LOOK, fr)
    _append(_row(id="s1", experiment=LOOK, metric="rho", value=0.1))
    with pytest.raises(TE.ProtectedDataError):
        TE.label_file(LOOK, fr)
    _append(_row(id="s2", experiment=LOOK, metric="rho", value=0.2, supersedes="s1"))   # a replacement score
    with pytest.raises(TE.ProtectedDataError):                 # still a scoring row -> still closed
        TE.label_file(LOOK, fr)


def test_claim_refuses_a_non_empty_look_directory(sandbox):
    """Re-review B4: a stray file at the predictions path must refuse the claim, not get sealed later."""
    tmp, fdir, lf = sandbox
    fr = _load(fdir, lf)
    d = TE.look_dir(LOOK)
    for rel in ("predictions/preds.parquet", "TEST_LOOK.json", "ABORTED.json", "notes.txt", "predictions/sub/x"):
        p = d / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"pred")
        with pytest.raises(TE.ProtectedDataError):
            TE.claim(LOOK, fr)
        assert not (d / "TEST_LOOK.json").exists() or rel == "TEST_LOOK.json"
        assert _rows() == []
        p.unlink()
        while p.parent != d and not any(p.parent.iterdir()):
            p.parent.rmdir()
            p = p.parent
    (d / "predictions").mkdir(exist_ok=True)                   # an empty predictions folder: still a non-empty dir
    with pytest.raises(TE.ProtectedDataError):
        TE.claim(LOOK, fr)
    (d / "predictions").rmdir()
    TE.claim(LOOK, fr)                                         # empty directory (or none): accepted


def test_claim_file_write_is_exclusive_independently_of_the_state_check(sandbox, monkeypatch):
    """Isolates O_EXCL: with the state and directory checks bypassed, a pre-existing TEST_LOOK.json is refused and
    its content is not overwritten (mutant N21)."""
    tmp, fdir, lf = sandbox
    fr = _load(fdir, lf)
    d = TE.look_dir(LOOK)
    d.mkdir(parents=True)
    (d / "TEST_LOOK.json").write_text('{"pid": 12345, "host": "other-claimant"}')
    monkeypatch.setattr(TE, "_entries", lambda look: [])      # bypass the empty-directory check
    monkeypatch.setattr(TE, "_state", lambda look: {"claimed": False, "sealed": False, "scored": False, "aborted": False})
    with pytest.raises(TE.ProtectedDataError):
        TE.claim(LOOK, fr)
    assert json.loads((d / "TEST_LOOK.json").read_text()) == {"pid": 12345, "host": "other-claimant"}
    assert _rows() == []                                       # no look_claimed row either


def test_label_pin_is_verified_before_the_claim(sandbox):
    tmp, fdir, lf = sandbox
    fr = _load(fdir, lf, label_file={"path": str(lf), "size": TE.LABEL_SIZE, "md5": TE.LABEL_MD5, "sha256": "0" * 64})
    with pytest.raises(TE.ProtectedDataError):                 # wrong sha pin: refused before anything is burned
        TE.claim(LOOK, fr)
    assert not TE.look_dir(LOOK).exists()
    assert _rows() == []
    fr = _load(fdir, lf)
    lf.write_bytes(b"y" * TE.LABEL_SIZE)                       # file changed after the freeze
    with pytest.raises(TE.ProtectedDataError):
        TE.claim(LOOK, fr)
    lf.write_bytes(b"x" * (TE.LABEL_SIZE - 1))                 # wrong size
    with pytest.raises(TE.ProtectedDataError):
        TE.claim(LOOK, fr)
    lf.unlink()                                                # missing
    with pytest.raises(TE.ProtectedDataError):
        TE.claim(LOOK, fr)
    lf.write_bytes(b"x" * TE.LABEL_SIZE)
    TE.claim(LOOK, fr)
    assert TE._claim_record(LOOK)["label_sha256"] == TE.sha_file(lf)


def test_upper_case_pins_survive_to_the_scoring_window(sandbox):
    """B3: a mis-cased digest must not kill the look after sealing."""
    tmp, fdir, lf = sandbox
    lb = {"path": str(lf), "size": TE.LABEL_SIZE, "md5": TE.LABEL_MD5.upper(), "sha256": TE.sha_file(lf).upper()}
    fr = _load(fdir, lf, label_file=lb, ids_sha256=TE.sha_file(fdir / TE.IDS_NAME).upper())
    TE.claim(LOOK, fr)
    _seal(LOOK, fr)
    assert TE.label_file(LOOK, fr) == lf


def test_freeze_dict_without_its_digest_is_refused_everywhere(sandbox):
    """Ruling: `_sha256: None` must not silently disable the freeze tie."""
    tmp, fdir, lf = sandbox
    fr = _load(fdir, lf)
    for bad in ({**fr, "_sha256": None}, {k: v for k, v in fr.items() if k != "_sha256"}, {**fr, "_sha256": "xyz"}):
        with pytest.raises(TE.ProtectedDataError):
            TE.claim(LOOK, bad)
    assert not TE.look_dir(LOOK).exists()
    TE.claim(LOOK, fr)
    _stage(LOOK)
    for bad in ({**fr, "_sha256": None}, {k: v for k, v in fr.items() if k != "_sha256"}):
        with pytest.raises(TE.ProtectedDataError):
            TE.seal_predictions(LOOK, bad)
    assert not (TE.pred_dir(LOOK) / "SHA256SUMS").exists()
    TE.seal_predictions(LOOK, fr)
    for bad in ({**fr, "_sha256": None}, {k: v for k, v in fr.items() if k != "_sha256"}):
        with pytest.raises(TE.ProtectedDataError):
            TE.label_file(LOOK, bad)
    assert TE.label_file(LOOK, fr) == lf


def test_claim_is_tied_to_pid_host_and_freeze(sandbox):
    tmp, fdir, lf = sandbox
    fr = _load(fdir, lf)
    TE.claim(LOOK, fr)
    assert TE.require_open_claim() == LOOK
    assert TE.require_open_claim(fr["_sha256"]) == LOOK
    with pytest.raises(TE.ProtectedDataError):                 # another freeze
        TE.require_open_claim("f" * 64)
    with pytest.MonkeyPatch.context() as mp:                   # same pid, other host
        mp.setattr(socket, "gethostname", lambda: "another-host")
        with pytest.raises(TE.ProtectedDataError):
            TE.require_open_claim()
        with pytest.raises(TE.ProtectedDataError):
            _seal(LOOK, fr)
    with pytest.MonkeyPatch.context() as mp:                   # other pid, same host
        mp.setattr(os, "getpid", lambda: -1)
        with pytest.raises(TE.ProtectedDataError):
            TE.require_open_claim()
        with pytest.raises(TE.ProtectedDataError):
            _seal(LOOK, fr)
    assert TE.require_open_claim() == LOOK                     # the driver's own claim is intact throughout


# --------------------------------------------------------------------------- sealing
def test_sealing_requires_the_open_claim_of_this_process(sandbox):
    """B2: no sealing without a claim, after an abort, under another freeze, or by another process."""
    tmp, fdir, lf = sandbox
    fr = _load(fdir, lf)
    _stage(LOOK)
    with pytest.raises(TE.ProtectedDataError):                 # no claim (and the directory is non-empty anyway)
        TE.seal_predictions(LOOK, fr)
    assert not (TE.pred_dir(LOOK) / "SHA256SUMS").exists()
    import shutil
    shutil.rmtree(TE.look_dir(LOOK))
    TE.claim(LOOK, fr)
    _stage(LOOK)
    with pytest.raises(TE.ProtectedDataError):                 # another freeze
        TE.seal_predictions(LOOK, {**fr, "_sha256": "f" * 64})
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(os, "getpid", lambda: -1)
        with pytest.raises(TE.ProtectedDataError):             # another process while the claim is open
            TE.seal_predictions(LOOK, fr)
    assert TE.require_open_claim() == LOOK                     # the driver's claim is intact
    TE.abort(LOOK, "driver raised")
    with pytest.raises(TE.ProtectedDataError):                 # after abort
        TE.seal_predictions(LOOK, fr)
    assert not (TE.pred_dir(LOOK) / "SHA256SUMS").exists()


def test_access_closes_at_sealing_and_sealed_folder_is_verified(sandbox):
    tmp, fdir, lf = sandbox
    fr = _load(fdir, lf)
    TE.claim(LOOK, fr)
    with pytest.raises(TE.ProtectedDataError):                 # nothing to seal
        TE.seal_predictions(LOOK, fr)
    d = TE.pred_dir(LOOK)
    d.mkdir(parents=True)
    (d / TE.LABEL_NAME).write_bytes(b"leak")
    with pytest.raises(TE.ProtectedDataError):                 # a label file inside the predictions: firewall
        TE.seal_predictions(LOOK, fr)
    (d / TE.LABEL_NAME).unlink()
    rec = _seal(LOOK, fr)
    assert rec["n_files"] == 1
    with pytest.raises(TE.ProtectedDataError):                 # sealed once (marker exists -> claim closed)
        TE.seal_predictions(LOOK, fr)
    with pytest.raises(TE.ProtectedDataError):                 # prediction access closed
        TE.require_open_claim()
    with pytest.raises(TE.ProtectedDataError):                 # abort refused after sealing
        TE.abort(LOOK, "x")
    assert TE.check_sealed(LOOK) == d
    (d / "extra.parquet").write_bytes(b"new")                  # unlisted file
    with pytest.raises(TE.ProtectedDataError):
        TE.check_sealed(LOOK)
    with pytest.raises(TE.ProtectedDataError):                 # and the label stays closed while it is there
        TE.label_file(LOOK, fr)
    (d / "extra.parquet").unlink()
    assert TE.check_sealed(LOOK) == d
    os.chmod(d / "preds.parquet", 0o644)
    (d / "preds.parquet").write_bytes(b"tampered")
    with pytest.raises(TE.ProtectedDataError):
        TE.check_sealed(LOOK)
    with pytest.raises(TE.ProtectedDataError):
        TE.label_file(LOOK, fr)


def test_marker_digest_must_match_the_sums_file(sandbox):
    tmp, fdir, lf = sandbox
    fr = _load(fdir, lf)
    TE.claim(LOOK, fr)
    _seal(LOOK, fr)
    assert TE.check_sealed(LOOK)
    m = TE.look_dir(LOOK) / "PREDICTIONS_SAVED.json"
    rec = json.loads(m.read_text())
    os.chmod(m, 0o644)
    m.write_text(json.dumps({**rec, "sha256sums": "0" * 64}))  # marker disagrees with SHA256SUMS
    with pytest.raises(TE.ProtectedDataError):
        TE.check_sealed(LOOK)
    m.write_text(json.dumps(rec))
    assert TE.check_sealed(LOOK)
    sp = TE.pred_dir(LOOK) / "SHA256SUMS"
    os.chmod(sp, 0o644)
    sp.write_text(sp.read_text() + "\n")                        # SHA256SUMS edited after sealing
    with pytest.raises(TE.ProtectedDataError):
        TE.check_sealed(LOOK)


def test_sealed_files_must_match_exactly_one_registry_sealed_row(sandbox):
    tmp, fdir, lf = sandbox
    fr = _load(fdir, lf)
    TE.claim(LOOK, fr)
    _seal(LOOK, fr)
    assert TE.check_sealed(LOOK)
    rows = _rows()
    sealed = [r for r in rows if r.get("metric") == "predictions_sealed"]
    assert len(sealed) == 1
    _append(json.dumps({**sealed[0], "id": "dup"}) + "\n")      # two sealed rows
    with pytest.raises(TE.ProtectedDataError):
        TE.check_sealed(LOOK)
    paths.REGISTRY_PATH.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert TE.check_sealed(LOOK)
    for r in rows:
        if r.get("metric") == "predictions_sealed":
            r["extra"]["sha256sums"] = "0" * 64                # digest mismatch
    paths.REGISTRY_PATH.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(TE.ProtectedDataError):
        TE.check_sealed(LOOK)
    paths.REGISTRY_PATH.write_text("".join(json.dumps(r) + "\n" for r in rows if r.get("metric") != "predictions_sealed"))
    with pytest.raises(TE.ProtectedDataError):                 # no sealed row
        TE.check_sealed(LOOK)


def test_sealing_is_recoverable_after_a_registry_write_failure(sandbox, monkeypatch):
    """Ruling (B-02 shape): a failure between SHA256SUMS and the sealed row must not leave a dead look."""
    tmp, fdir, lf = sandbox
    fr = _load(fdir, lf)
    TE.claim(LOOK, fr)
    _stage(LOOK)
    real_log = TE._log

    def failing_log(look, metric, value, **extra):
        if metric == "predictions_sealed":
            raise OSError("registry unavailable")
        return real_log(look, metric, value, **extra)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(TE, "_log", failing_log)
        with pytest.raises(OSError):
            TE.seal_predictions(LOOK, fr)
    d = TE.pred_dir(LOOK)
    assert (d / "SHA256SUMS").exists() and not (TE.look_dir(LOOK) / "PREDICTIONS_SAVED.json").exists()
    assert TE.require_open_claim() == LOOK                     # the claim is still open: the look is not dead
    with pytest.raises(TE.ProtectedDataError):
        TE.check_sealed(LOOK)
    (d / "late.parquet").write_bytes(b"x")                     # the folder changed since SHA256SUMS: not resumed
    with pytest.raises(TE.ProtectedDataError):
        TE.seal_predictions(LOOK, fr)
    (d / "late.parquet").unlink()
    rec = TE.seal_predictions(LOOK, fr)                        # resume: verifies SHA256SUMS, writes row + marker
    sealed = [r for r in _rows() if r.get("metric") == "predictions_sealed"]
    assert len(sealed) == 1 and sealed[0]["extra"]["sha256sums"] == rec["sha256sums"]
    assert TE.check_sealed(LOOK) == d
    assert TE.label_file(LOOK, fr) == lf
    # the other failure point: row written, marker not. A resume writes no second row.
    fr2 = fr
    import shutil
    shutil.rmtree(TE.look_dir(LOOK))
    paths.REGISTRY_PATH.write_text("")
    TE.claim(LOOK, fr2)
    _stage(LOOK)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(TL_excl := TE.TL, "_excl_write", _raise_once_for("PREDICTIONS_SAVED.json", TE.TL._excl_write))
        with pytest.raises(OSError):
            TE.seal_predictions(LOOK, fr2)
    assert len([r for r in _rows() if r.get("metric") == "predictions_sealed"]) == 1
    TE.seal_predictions(LOOK, fr2)                             # completes the marker only
    assert len([r for r in _rows() if r.get("metric") == "predictions_sealed"]) == 1
    assert TE.check_sealed(LOOK)


def _raise_once_for(name, real):
    def f(p, rec):
        if p.name == name:
            raise OSError("disk full")
        return real(p, rec)
    return f


# --------------------------------------------------------------------------- the scoring window
def test_label_file_opens_only_in_the_scoring_window(sandbox):
    tmp, fdir, lf = sandbox
    fr = _load(fdir, lf)
    with pytest.raises(TE.ProtectedDataError):                 # no claim
        TE.label_file(LOOK, fr)
    TE.claim(LOOK, fr)
    with pytest.raises(TE.ProtectedDataError):                 # claimed, not sealed: never while predicting
        TE.label_file(LOOK, fr)
    look_dir = TE.look_dir(LOOK)
    (look_dir / "PREDICTIONS_SAVED.json").write_text(json.dumps({"dir": str(TE.pred_dir(LOOK)), "sha256sums": "0" * 64}))
    with pytest.raises(TE.ProtectedDataError):                 # a bare marker file is not a verified seal
        TE.label_file(LOOK, fr)
    (look_dir / "PREDICTIONS_SAVED.json").unlink()
    _seal(LOOK, fr)
    assert TE.label_file(LOOK, fr) == lf                       # the window
    with pytest.raises(TE.ProtectedDataError):                 # another freeze
        TE.label_file(LOOK, {**fr, "_sha256": "f" * 64})
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(socket, "gethostname", lambda: "another-host")
        with pytest.raises(TE.ProtectedDataError):             # another host
            TE.label_file(LOOK, fr)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(os, "getpid", lambda: -1)
        with pytest.raises(TE.ProtectedDataError):             # another process
            TE.label_file(LOOK, fr)
    assert TE.label_file(LOOK, fr) == lf
    lf.write_bytes(b"y" * TE.LABEL_SIZE)                       # the file changed after the freeze
    with pytest.raises(TE.ProtectedDataError):
        TE.label_file(LOOK, fr)
    lf.write_bytes(b"x" * TE.LABEL_SIZE)
    assert TE.label_file(LOOK, fr) == lf


def test_any_scoring_row_under_any_recognised_name_closes_the_window(sandbox):
    """B1: the no-rescore check covers every experiment name and split prefix the guard recognises."""
    tmp, fdir, lf = sandbox
    fr = _load(fdir, lf)
    TE.claim(LOOK, fr)
    _seal(LOOK, fr)
    base = paths.REGISTRY_PATH.read_text()
    for row in (_row(experiment=LOOK, metric="rho", value=0.1),
                _row(experiment="microbe_ea_test", metric="rho", value=0.1),
                _row(experiment="microbe_ea_events_test", split="M3E/test/geo", metric="delta_rho", value=0.0),
                _row(experiment="anything", split="ea_england/m3e_test", metric="r2", value=0.0)):
        paths.REGISTRY_PATH.write_text(base + row)
        with pytest.raises(TE.ProtectedDataError):
            TE.assert_no_scoring_rows(LOOK)
        with pytest.raises(TE.ProtectedDataError):
            TE.label_file(LOOK, fr)
    paths.REGISTRY_PATH.write_text(base + _row(experiment="M3-other", split="neon_dev/lodo_cv", metric="r2", value=0.3))
    assert TE.label_file(LOOK, fr) == lf                       # an unrelated M3 row is not a scoring row
    paths.REGISTRY_PATH.write_text(base + _row(experiment=LOOK, split="ea_england/power", metric="power_bounded", value=1))
    assert TE.label_file(LOOK, fr) == lf                       # a label-free setup row is not a scoring row


def test_scored_marker_alone_closes_the_window_and_is_exclusive(sandbox):
    tmp, fdir, lf = sandbox
    fr = _load(fdir, lf)
    TE.claim(LOOK, fr)
    _seal(LOOK, fr)
    assert TE.label_file(LOOK, fr) == lf
    TE.mark_scored(LOOK, {"n": 1})                             # SCORED.json without any scoring row
    with pytest.raises(TE.ProtectedDataError):
        TE.label_file(LOOK, fr)
    with pytest.raises(TE.ProtectedDataError):                 # rescore refused after scoring
        TE.check_sealed(LOOK)
    with pytest.raises(TE.ProtectedDataError):                 # SCORED.json is written once
        TE.mark_scored(LOOK, {"n": 2})
    assert json.loads((TE.look_dir(LOOK) / "SCORED.json").read_text())["n"] == 1


def test_abort_closes_the_claim_and_is_exclusive(sandbox):
    tmp, fdir, lf = sandbox
    fr = _load(fdir, lf)
    TE.claim(LOOK, fr)
    TE.abort(LOOK, "BaseException in the driver")
    with pytest.raises(TE.ProtectedDataError):
        TE.require_open_claim()
    with pytest.raises(TE.ProtectedDataError):
        TE.label_file(LOOK, fr)
    with pytest.raises(TE.ProtectedDataError):
        TE.abort(LOOK, "again")
    assert [r["metric"] for r in _rows()] == ["look_claimed", "look_aborted"]
    with pytest.raises(TE.ProtectedDataError):                 # the look was used: no second claim
        TE.claim(LOOK, fr)


# --------------------------------------------------------------------------- code hash (real repo, read-only)
def test_code_hash_covers_the_ea_import_closure_and_governing_texts():
    files = set(TE.frozen_files())
    for f in ("sentinel/models/microbe/testlook_ea.py", "sentinel/models/microbe/testlook.py",
              "sentinel/core/paths.py", "scripts/data/download_ea_biofilm.py", "scripts/data/microbe_ea_partition.py",
              "docs/preregistration/microbe_ea_protocol.md", "docs/preregistration/microbe_arch_v2_amendment.md",
              "docs/preregistration/microbe_arch_v2_deviations_02.md"):
        assert f in files, f
    assert TE.scoring_code_sha256() == TE.scoring_code_sha256()


def test_code_hash_changes_when_a_frozen_file_changes(tmp_path):
    root = tmp_path / "repo"
    (root / "scripts" / "eval").mkdir(parents=True)
    (root / "sentinel" / "models" / "microbe").mkdir(parents=True)
    (root / "sentinel" / "__init__.py").write_text("")
    (root / "sentinel" / "models" / "__init__.py").write_text("")
    (root / "sentinel" / "models" / "microbe" / "__init__.py").write_text("")
    (root / "sentinel" / "models" / "microbe" / "ea_scorer.py").write_text("X = 1\n")
    (root / "scripts" / "eval" / "microbe_ea_final.py").write_text("from sentinel.models.microbe import ea_scorer\n")
    files = TE.frozen_files(root)
    assert "sentinel/models/microbe/ea_scorer.py" in files and "sentinel/models/__init__.py" in files
    h0 = TE.scoring_code_sha256(root)
    (root / "sentinel" / "models" / "microbe" / "ea_scorer.py").write_text("X = 2\n")
    assert TE.scoring_code_sha256(root) != h0


# --------------------------------------------------------------------------- lead N-6
def test_n6_state_files_record_utc_with_an_offset(sandbox):
    """Lead N-6 (fails on 889ac6dba6e1: naive local time). The England look's claim, seal and scored records hold UTC
    with its offset."""
    import datetime as dt

    _, fdir, lf = sandbox
    fr = _load(fdir, lf)
    TE.claim(LOOK, fr)
    _seal(LOOK, fr)
    TE.mark_scored(LOOK, {"status": "scored"})
    d = TE.look_dir(LOOK)
    got = {k: dt.datetime.fromisoformat(json.loads((d / f).read_text())[k])
           for f, k in (("TEST_LOOK.json", "claimed"), ("PREDICTIONS_SAVED.json", "saved"), ("SCORED.json", "scored"))}
    assert all(v.utcoffset() == dt.timedelta(0) for v in got.values()), got


def test_n6_an_abort_records_utc_with_an_offset(sandbox):
    """Lead N-6 (fails on 889ac6dba6e1)."""
    import datetime as dt

    _, fdir, lf = sandbox
    TE.claim(LOOK, _load(fdir, lf))
    TE.abort(LOOK, "test")
    v = dt.datetime.fromisoformat(json.loads((TE.look_dir(LOOK) / "ABORTED.json").read_text())["aborted"])
    assert v.utcoffset() == dt.timedelta(0)
