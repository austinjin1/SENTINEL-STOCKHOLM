# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""M2 Orbit single-look enforcement (orbit_protocol.md §9b). No real data, no real registry writes, and no write
under the real runs root: every test runs on a temporary ``paths.RUNS_ROOT`` and the real
``sentinel_runs/orbit/test_looks`` must be exactly as it was before (fixtures below)."""

import hashlib
import json
import os
import stat
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sentinel.core import paths
from sentinel.models.orbit import guard as G
from sentinel.models.orbit import testlook as TL
from sentinel.models.sonde.guard import ProtectedDataError


REAL_RUNS_ROOT = Path(paths.RUNS_ROOT).resolve()        # captured at import, before any fixture changes it
REAL_LOOKS = REAL_RUNS_ROOT / "orbit" / TL.ROOT
_REAL = {"write": TL._excl_write}                       # the unguarded marker writer


def _under_real_runs_root(p) -> bool:
    try:
        Path(p).resolve().relative_to(REAL_RUNS_ROOT)
        return True
    except ValueError:
        return False


def _tree(root: Path) -> dict:
    """``root`` and everything under it: type, size, mtime, mode. Names and metadata only; no file is opened."""
    if not root.exists():
        return {}
    out = {}
    for q in [root, *sorted(root.rglob("*"))]:
        st = q.lstat()
        out[q.relative_to(root).as_posix()] = (stat.S_IFMT(st.st_mode), st.st_size if stat.S_ISREG(st.st_mode) else None,
                                               st.st_mtime_ns, stat.S_IMODE(st.st_mode))
    return out


def _guarded_write(p, rec):
    assert not _under_real_runs_root(p), f"a test tried to write {p} under the real runs root"
    return _REAL["write"](p, rec)


def _no_registry(**k):
    raise AssertionError("a test tried to write a real registry row")


@pytest.fixture(scope="module", autouse=True)
def _base_layer(tmp_path_factory):
    """Base layer for the whole module, installed with its own MonkeyPatch (not the per-test one): the runs root is
    a temporary directory, the marker writer refuses any path under the real runs root, and registry writes are
    refused. A test-level ``monkeypatch.undo()`` therefore falls back to this layer and never to the real root.
    (That is how ``test_claim_bound_to_process_and_abort_closes`` wrote ``ABORTED.json`` into the real
    ``orbit/test_looks/M2_test`` on 2026-11-09.) On teardown the real ``test_looks`` tree must be unchanged."""
    import sentinel.core.registry as R

    before = _tree(REAL_LOOKS)
    mp = pytest.MonkeyPatch()
    mp.setattr(paths, "RUNS_ROOT", tmp_path_factory.mktemp("orbit_runs_base"))
    mp.setattr(TL, "_excl_write", _guarded_write)
    mp.setattr(R, "log_result", _no_registry)
    yield
    mp.undo()
    assert _tree(REAL_LOOKS) == before, f"the real {REAL_LOOKS} changed while this test module ran"


@pytest.fixture(autouse=True)
def _real_test_looks_untouched(tmp_path, monkeypatch):
    """Every test: its own temporary runs root; afterwards the runs root must still be temporary and the real
    ``sentinel_runs/orbit/test_looks`` tree must be exactly as before the test."""
    before = _tree(REAL_LOOKS)
    monkeypatch.setattr(paths, "RUNS_ROOT", tmp_path / "runs")
    yield
    assert not _under_real_runs_root(paths.RUNS_ROOT), "paths.RUNS_ROOT points at the real runs root inside a test"
    assert TL._excl_write is _guarded_write, "the marker-writer guard was removed inside a test"
    assert _tree(REAL_LOOKS) == before, f"the real {REAL_LOOKS} changed during this test"


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "RUNS_ROOT", tmp_path / "runs")
    rows = {"n": 0}
    monkeypatch.setattr(TL, "registry_rows", lambda exp: rows["n"])
    import sentinel.core.registry as R

    monkeypatch.setattr(R, "log_result", lambda **k: None)
    return rows


def _freeze(sha="a" * 64):
    return {"_path": "/x/FREEZE_orbit.json", "_sha256": sha, "scoring_code_sha256": "c" * 64, "data_version": "dev_vX"}


def test_second_claim_refused_marker_readonly(sandbox):
    TL.claim("M2/test", _freeze())
    assert TL.require_open_claim(_freeze()) == "M2/test"
    with pytest.raises(ProtectedDataError, match="already claimed"):
        TL.claim("M2/test", _freeze())
    assert oct(os.stat(TL.marker("M2/test")).st_mode & 0o777) == "0o444"


def test_registry_rows_refuse_claim(sandbox):
    sandbox["n"] = 2
    with pytest.raises(ProtectedDataError, match="registry already holds"):
        TL.claim("M2U/test", _freeze())
    assert not TL.marker("M2U/test").exists()


def test_rewritten_freeze_has_no_open_claim(sandbox):
    TL.claim("M2/test", _freeze("a" * 64))
    with pytest.raises(ProtectedDataError, match="open test-look claim"):
        TL.require_open_claim(_freeze("b" * 64))


def test_sealed_predictions_scored_marker(sandbox):
    TL.claim("M2/test", _freeze())
    d = TL.look_dir("M2/test") / "predictions"
    d.mkdir(parents=True)
    (d / "cell_headline.parquet").write_bytes(b"one")
    (d / "cells.json").write_text("{}")
    TL.seal_predictions("M2/test", d, freeze=_freeze())
    assert oct(os.stat(d / "cell_headline.parquet").st_mode & 0o777) == "0o444"
    with pytest.raises(ProtectedDataError, match="already sealed"):
        TL.seal_predictions("M2/test", d, freeze=_freeze())
    assert TL.check_sealed("M2/test") == d
    os.chmod(d / "cell_headline.parquet", 0o644)
    (d / "cell_headline.parquet").write_bytes(b"tampered")
    with pytest.raises(ProtectedDataError, match="modified"):
        TL.check_sealed("M2/test")
    (d / "cell_headline.parquet").write_bytes(b"one")
    (d / "cell_extra.parquet").write_bytes(b"x")
    with pytest.raises(ProtectedDataError, match="unsealed files"):
        TL.check_sealed("M2/test")
    (d / "cell_extra.parquet").unlink()
    TL.mark_scored("M2/test", {"n": 1})
    with pytest.raises(ProtectedDataError, match="already scored"):
        TL.check_sealed("M2/test")
    assert TL.open_claims(_freeze()["_sha256"]) == []
    with pytest.raises(ProtectedDataError, match="open test-look claim"):
        TL.require_open_claim(_freeze())


def test_data_pins_detect_change(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "PROCESSED", tmp_path)
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "x.parquet").write_bytes(b"1")
    monkeypatch.setattr(TL, "DATA_PIN_SPECS", {"a": ("a", ["*.parquet"])})
    freeze = {"data_pins": TL.make_data_pins()}
    TL.verify_data_pins(freeze)
    (tmp_path / "a" / "y.parquet").write_bytes(b"2")          # an added file changes the pin
    with pytest.raises(ProtectedDataError, match="content changed"):
        TL.verify_data_pins(freeze)
    with pytest.raises(ProtectedDataError, match="no pin"):
        TL.verify_data_pins({"data_pins": {}})


def test_candidate_never_unlocks(tmp_path, monkeypatch):
    """Only FREEZE_orbit.json unlocks; a candidate path or a non-FROZEN status is refused before anything else."""
    cand = tmp_path / "orbit_freeze_candidate.json"
    frz = tmp_path / "FREEZE_orbit.json"
    monkeypatch.setattr(G, "FREEZE_FILE", frz)
    monkeypatch.setattr(G, "CANDIDATE_FILE", cand)
    body = {k: "x" for k in G.FREEZE_KEYS}
    body.update(weights_sha256={"m": "s"}, data_pins={"a": {"x": 1}}, status="CANDIDATE")
    cand.write_text(json.dumps(body))
    with pytest.raises(ProtectedDataError, match="only .* unlocks"):
        G.load_freeze(cand)
    frz.write_text(json.dumps(body))                         # candidate copied without the lead's authorisation
    with pytest.raises(ProtectedDataError, match="status"):
        G.load_freeze()
    body2 = dict(body, status="FROZEN", authorised_by="lead", authorised="2026-11-10",
                 candidate_sha256=hashlib.sha256(cand.read_bytes()).hexdigest(), weights_sha256={"m": "t"})
    frz.write_text(json.dumps(body2))                        # a key differs from the reviewed candidate
    with pytest.raises(ProtectedDataError, match="differs from the reviewed candidate"):
        G.load_freeze()
    frz.write_text(json.dumps(dict(body2, candidate_sha256="0" * 64)))
    with pytest.raises(ProtectedDataError, match="candidate_sha256"):
        G.load_freeze()
    with pytest.raises(ProtectedDataError):                  # check_rows with allow_test also goes through it
        G.check_rows(np.array([True]), allow_test=True)


def test_event_code_in_scoring_hash():
    files = G.frozen_files()
    for f in G.EVENT_CODE:
        assert f in files
    assert "sentinel/models/orbit/testlook.py" in files
    assert "scripts/eval/orbit_test.py" in files


def test_access_closed_at_sealing_and_seal_row(sandbox, monkeypatch):
    rows = []
    import sentinel.core.registry as R

    monkeypatch.setattr(R, "log_result", lambda **k: rows.append(k))
    TL.claim("M2/test", _freeze())
    d = TL.look_dir("M2/test") / "predictions"
    d.mkdir(parents=True)
    (d / "cell_headline.parquet").write_bytes(b"one")
    TL.seal_predictions("M2/test", d, freeze=_freeze())
    assert [r["metric"] for r in rows] == ["look_claimed", "predictions_sealed"]
    assert TL.open_claims(_freeze()["_sha256"]) == []           # protected rows can no longer be loaded
    with pytest.raises(ProtectedDataError, match="already sealed"):
        TL.require_open_claim(_freeze())          # message: "...or its predictions are already sealed"


def test_rescore_refused_once_scores_exist(sandbox, monkeypatch):
    seen = {"n": 0}
    monkeypatch.setattr(TL, "scoring_rows", lambda exp: seen["n"])
    TL.require_no_scores("M2/test", _freeze())                  # crash between seal and scores: allowed
    seen["n"] = 5
    with pytest.raises(ProtectedDataError, match="scoring rows"):
        TL.require_no_scores("M2/test", _freeze())


def test_event_import_closure_hashed():
    """Run the event path in a fresh interpreter, then require every loaded sentinel module to be in the orbit
    scoring-code hash (hazards.py sets the event thresholds; M7 review 2026-11-09)."""
    import subprocess
    import sys

    code = r'''
import json, sys
import numpy as np
from sentinel.events import orbit as EO
EV = EO.EV()
rng = np.random.default_rng(0)
y_lin = 10 ** rng.normal(1.1, 0.5, 400)
for code in EO.E4A_CODES:
    y = EO.labels(y_lin, code)
    w = np.full((400, 2), 0.5); mu = np.log10(y_lin)[:, None] + rng.normal(0, 0.2, (400, 2)); sg = np.full((400, 2), 0.2)
    p = EO.mixture_p(w, mu, sg, code); q = EO.gaussian_p(mu[:, 0], 0.3, code)
    cal = EV.recalibrate(p, y); pc = cal(p)
    g = np.arange(400) % 40
    EV.state_metrics(y, pc, groups=g, p_ref=np.full(400, y.mean()), n_boot=20)
    EV.compare_routes(y, pc, q, groups=g, n_boot=20)
for code, t in EO.E3_DEFS:
    EO.labels(y_lin * 5, code)
EO.spectral_indices.__call__
print(json.dumps(sorted(m.__file__ for n, m in sys.modules.items()
                        if n.startswith("sentinel") and getattr(m, "__file__", None))))
'''
    root = paths.REPO_ROOT
    env = {**os.environ, "SENTINEL_RUNS": str(paths.RUNS_ROOT)}      # the fresh interpreter gets the temporary root too
    assert not _under_real_runs_root(env["SENTINEL_RUNS"])
    out = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True, check=True, env=env)
    loaded = {str(__import__("pathlib").Path(f).resolve().relative_to(root.resolve())) for f in json.loads(out.stdout)}
    missing = sorted(loaded - set(G.frozen_files()))
    assert not missing, f"event-path modules outside the orbit scoring-code hash: {missing}"
    assert "sentinel/eval/hazards.py" in loaded


def test_claim_bound_to_process_and_abort_closes(sandbox, monkeypatch):
    TL.claim("M2/test", _freeze())
    rec = json.loads(TL.marker("M2/test").read_text())
    assert rec["pid"] == os.getpid()
    with monkeypatch.context() as other:                               # another process: no access
        other.setattr(TL.os, "getpid", lambda: rec["pid"] + 1)
        assert TL.open_claims(_freeze()["_sha256"]) == []
    # only the pid patch is undone here; the temporary runs root and the registry stub stay in place
    assert TL.open_claims(_freeze()["_sha256"]) == ["M2/test"]         # the claiming process: access open
    TL.mark_aborted("M2/test", _freeze(), "KeyboardInterrupt()")
    aborted = TL.look_dir("M2/test") / "ABORTED.json"
    assert aborted.exists() and not _under_real_runs_root(aborted)
    assert TL.open_claims(_freeze()["_sha256"]) == []


def test_no_write_under_real_runs_root_even_after_undo(monkeypatch):
    """Regression (2026-11-09): a test-level ``monkeypatch.undo()`` restored the real runs root and ``mark_aborted``
    wrote ``ABORTED.json`` there. Now the undo falls back to the module's temporary root, and the marker writer
    refuses a real path before anything is created. The unguarded writer is replaced by a recorder here, so this
    test cannot write to the real root even if the guard failed."""
    written = []
    monkeypatch.setitem(_REAL, "write", lambda p, rec: written.append(str(p)))
    monkeypatch.undo()                                   # the old failure mode (also restores _REAL["write"])
    assert not _under_real_runs_root(paths.RUNS_ROOT)
    assert not _under_real_runs_root(TL.look_dir("M2/test"))
    assert TL._excl_write is _guarded_write
    monkeypatch.setitem(_REAL, "write", lambda p, rec: written.append(str(p)))
    probe = REAL_LOOKS / "M2_test" / "PROBE_never_written.json"
    with pytest.raises(AssertionError, match="under the real runs root"):
        TL._excl_write(probe, {})
    with pytest.raises(AssertionError, match="real registry row"):
        TL.mark_aborted("M2/test", _freeze(), "probe")   # temporary root: marker goes to the recorder; registry refused
    assert written and not any(_under_real_runs_root(w) for w in written)
    assert not probe.exists()


def test_real_test_looks_tree_is_snapshotted():
    """The untouched-check compares names, sizes, mtimes and modes of the real ``orbit/test_looks`` (no file is
    opened). It must see a change: the same function on a temporary tree detects an added and a rewritten file."""
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        root = Path(d) / "test_looks"
        (root / "M2_test").mkdir(parents=True)
        a = _tree(root)
        (root / "M2_test" / "ABORTED.json").write_text("{}")
        b = _tree(root)
        assert a != b and "M2_test/ABORTED.json" in b
        os.utime(root / "M2_test" / "ABORTED.json", ns=(1, 1))
        assert _tree(root) != b
    assert _tree(Path(d) / "missing") == {}


def test_conformal_cqr_waterbody_weighted():
    """§5b: offsets widen overconfident intervals to nominal coverage; water bodies, not rows, are weighted."""
    from sentinel.models.orbit import conformal as CF

    rng = np.random.default_rng(0)
    n = 4000
    g = rng.integers(0, 400, n)
    y = rng.normal(0, 1, n)
    Q = {0.025: np.full(n, -1.0), 0.16: np.full(n, -0.5), 0.5: np.zeros(n), 0.84: np.full(n, 0.5),
         0.975: np.full(n, 1.0)}                                    # too narrow for N(0, 1)
    off = CF.fit(y, Q, g)
    assert off["68"] > 0 and off["95"] > 0
    iv = CF.crossfit_intervals(y, Q, g)
    assert abs(CF.coverage(y, *iv["95"]) - 0.95) < 0.02
    assert abs(CF.coverage(y, *iv["68"]) - 0.68) < 0.03
    # one huge water body with many rows does not dominate the weighted quantile
    s = np.r_[np.zeros(1000), np.ones(10)]
    gg = np.r_[np.zeros(1000, int), np.arange(1, 11)]
    assert CF.wb_quantile(s, gg, 0.05) == 1.0


# ------------------------------------------------- R-05: the freeze's own later checks, which no test reached

def _valid_freeze(tmp_path, monkeypatch, *, track_sha=None):
    """A FREEZE that passes every earlier check, so a test can break exactly one later one. Surviving mutants
    showed these checks were reached by no test: every existing test failed before them."""
    cand = tmp_path / "orbit_freeze_candidate.json"
    frz = tmp_path / "FREEZE_orbit.json"
    man_dir = tmp_path / "manifests"
    man_dir.mkdir(exist_ok=True)
    man = man_dir / "orbit_dev_v5.json"
    man.write_text(json.dumps({"files": []}))
    track = tmp_path / "orbit_track_u.json"
    track.write_text(json.dumps({"track_E": {"thresholds_ugL_fixed": [20]}}))
    monkeypatch.setattr(G, "FREEZE_FILE", frz)
    monkeypatch.setattr(G, "CANDIDATE_FILE", cand)
    monkeypatch.setattr(G.paths, "MANIFESTS", man_dir)
    monkeypatch.setattr(G.paths, "REPO_ROOT", tmp_path)
    (tmp_path / "docs" / "preregistration").mkdir(parents=True, exist_ok=True)
    (tmp_path / "docs" / "preregistration" / "orbit_track_u.json").write_text(track.read_text())
    monkeypatch.setattr(G.SP, "split_sha256", lambda: "5" * 64)
    monkeypatch.setattr(G, "scoring_code_sha256", lambda: "c" * 64)
    import sentinel.core.manifest as MAN
    monkeypatch.setattr(MAN, "verify_manifest", lambda name: [])
    body = {k: "x" for k in G.FREEZE_KEYS}
    body.update(weights_sha256={"m": "s"}, data_pins={"a": {"x": 1}}, status="CANDIDATE", data_version="dev_v5",
                split_sha256="5" * 64, scoring_code_sha256="c" * 64,
                data_manifest_sha256=hashlib.sha256(man.read_bytes()).hexdigest(), comparators={"chla": {}})
    if track_sha is not None:
        body["track_u"] = {"track_file_sha256": track_sha}
    cand.write_text(json.dumps(body))
    frozen = dict(body, status="FROZEN", authorised_by="lead", authorised="2026-11-14",
                  candidate_sha256=hashlib.sha256(cand.read_bytes()).hexdigest())
    frz.write_text(json.dumps(frozen))
    return cand, frz, frozen, man, tmp_path / "docs" / "preregistration" / "orbit_track_u.json"


def test_load_freeze_later_checks_are_reached_and_bite(tmp_path, monkeypatch):
    cand, frz, frozen, man, _ = _valid_freeze(tmp_path, monkeypatch)
    got = G.load_freeze()                                            # the happy path reaches the end
    assert got["_sha256"] == hashlib.sha256(frz.read_bytes()).hexdigest() and got["status"] == "FROZEN"
    frz.write_text(json.dumps(dict(frozen, split_sha256="9" * 64)))   # a candidate copy with a changed split hash
    cand.write_text(json.dumps(dict(json.loads(cand.read_text()), split_sha256="9" * 64)))
    frz.write_text(json.dumps(dict(json.loads(frz.read_text()),
                                   candidate_sha256=hashlib.sha256(cand.read_bytes()).hexdigest())))
    with pytest.raises(ProtectedDataError, match="split_sha256"):
        G.load_freeze()
    cand, frz, frozen, man, _ = _valid_freeze(tmp_path, monkeypatch)
    man.write_text(json.dumps({"files": ["changed"]}))                # manifest file no longer hashes to the pin
    with pytest.raises(ProtectedDataError, match="data_manifest_sha256"):
        G.load_freeze()
    cand, frz, frozen, man, _ = _valid_freeze(tmp_path, monkeypatch)
    import sentinel.core.manifest as MAN
    monkeypatch.setattr(MAN, "verify_manifest", lambda name: ["data/x.parquet changed"])
    with pytest.raises(ProtectedDataError, match="frozen data files changed"):
        G.load_freeze()
    cand, frz, frozen, man, _ = _valid_freeze(tmp_path, monkeypatch)
    monkeypatch.setattr(G, "scoring_code_sha256", lambda: "d" * 64)   # scoring code moved after the freeze
    with pytest.raises(ProtectedDataError, match="scoring code changed"):
        G.load_freeze()
    assert G.load_freeze(check_code=False)["status"] == "FROZEN"      # the documented escape hatch still works
    cand, frz, frozen, man, _ = _valid_freeze(tmp_path, monkeypatch)
    for key in ("split_sha256", "data_pins", "comparators"):
        frz.write_text(json.dumps({k: v for k, v in frozen.items() if k != key}))
        with pytest.raises(ProtectedDataError, match="lacks required keys"):
            G.load_freeze()


def test_load_freeze_verifies_the_track_file(tmp_path, monkeypatch):
    """R-04: `track_u.track_file_sha256` was written into the freeze and read by no code, while the Track-E
    thresholds it names are read at scoring time."""
    cand, frz, frozen, man, track = _valid_freeze(tmp_path, monkeypatch, track_sha="0" * 64)
    with pytest.raises(ProtectedDataError, match="changed since the freeze"):
        G.load_freeze()
    good = hashlib.sha256(track.read_bytes()).hexdigest()
    cand, frz, frozen, man, track = _valid_freeze(tmp_path, monkeypatch, track_sha=good)
    assert G.load_freeze()["track_u"]["track_file_sha256"] == good     # matching hash: the look proceeds
    track.write_text(json.dumps({"track_E": {"thresholds_ugL_fixed": [999]}}))   # a threshold moved afterwards
    with pytest.raises(ProtectedDataError, match="changed since the freeze"):
        G.load_freeze()
    track.unlink()
    with pytest.raises(ProtectedDataError, match="is missing"):
        G.load_freeze()


def test_verify_weights_refuses_a_changed_artifact(tmp_path):
    art = tmp_path / "model.pt"
    art.write_bytes(b"weights")
    sha = G.artifact_sha256(art)
    assert G.verify_weights({"weights_sha256": {"m": sha}}, "m", art) == sha
    with pytest.raises(ProtectedDataError, match="!= frozen weights_sha256"):
        G.verify_weights({"weights_sha256": {"m": "0" * 64}}, "m", art)
    with pytest.raises(ProtectedDataError, match="!= frozen weights_sha256"):
        G.verify_weights({"weights_sha256": {}}, "unknown_model", art)
    art.write_bytes(b"weights tampered")
    with pytest.raises(ProtectedDataError, match="!= frozen weights_sha256"):
        G.verify_weights({"weights_sha256": {"m": sha}}, "m", art)


def test_registry_row_closure_counts_only_the_looks_rows(tmp_path, monkeypatch):
    reg = tmp_path / "results" / "registry.jsonl"
    reg.parent.mkdir(parents=True)
    monkeypatch.setattr(TL.paths, "REPO_ROOT", tmp_path)
    rows = [{"experiment": "orbit_TEST_dev_v5", "metric": "mdsa"},
            {"experiment": "orbit_TEST_dev_v5", "metric": "look_claimed"},
            {"experiment": "orbit_TEST_dev_v5", "metric": "predictions_sealed"},
            {"experiment": "orbit_val_dev_v5", "metric": "mdsa"}]
    reg.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert TL.registry_rows("orbit_TEST_dev_v5") == 3
    assert TL.scoring_rows("orbit_TEST_dev_v5") == 1                  # the control rows do not count as scores
    assert TL.registry_rows("orbit_TEST_dev_v5", exclude_metrics=("mdsa",)) == 2
    assert TL.registry_rows("orbit_TEST_dev_v6") == 0


def test_an_empty_cell_is_a_declared_skip_in_the_record(tmp_path, monkeypatch):
    """R-06: `predict_cells` dropped an empty cell silently — absent from cells.json with nothing recording that it
    was empty. An empty set must produce a declared skip, not silence and not a zero."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "orbit_test_emptycell", Path(__file__).resolve().parents[1] / "scripts" / "eval" / "orbit_test.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    src = (Path(__file__).resolve().parents[1] / "scripts" / "eval" / "orbit_test.py").read_text()
    assert "cells_skipped.json" in src and src.index("skipped[cell_name]") < src.index("continue")
    rows = []
    monkeypatch.setattr("sentinel.core.registry.log_result", lambda **k: rows.append(k) or k)
    empty = pd.DataFrame(columns=["model", "mdsa", "mdsa_ci_low", "mdsa_ci_high", "n", "cell", "stratum", "target"])
    mod.register(empty, pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), experiment="orbit_TEST_dev_v5",
                 label="SENTINEL", note="test", version="dev_v5", extra={},
                 skipped={"testB_2026": {"n_rows": 0, "reason": "the cell selected no row", "scored": False}})
    # E1 (corrected 2026-12-07): the empty cell has no row of its own; the one skip row declares it with its reason
    assert not [r for r in rows if r["metric"] == "cell_empty"]
    skips = [r for r in rows if r["metric"] == mod.SKIP_METRIC]
    assert len(skips) == 1 and skips[0]["value"] == 1.0 and skips[0]["n"] == 1
    listed = skips[0]["extra"]["skipped_cells"]
    assert listed == [{"kind": "cell_empty", "cell": "testB_2026", "n_rows": 0, "reason": "the cell selected no row"}]
    assert "declared skips" in skips[0]["notes"] and skips[0]["model"] == "SENTINEL:skips"
    rows.clear()
    mod.register(empty, pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), experiment="orbit_TEST_dev_v5",
                 label="SENTINEL", note="test", version="dev_v5", extra={}, skipped={})
    skips = [r for r in rows if r["metric"] == mod.SKIP_METRIC]          # still one row per run, nothing invented
    assert len(skips) == 1 and skips[0]["value"] == 0.0 and skips[0]["extra"]["skipped_cells"] == []
    assert len(rows) == 1


# --------------------------------------------------- B-02 / R-07 / R-08: the look's own scorer, with the shapes
# that break it. `score_sealed` had no test at all, which is how two blocking findings reached a candidate.

def _orbit_test_mod():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "orbit_test_scoresealed", Path(__file__).resolve().parents[1] / "scripts" / "eval" / "orbit_test.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sealed_cell(tmp_path, n=80, thin=None, nan_model=None, seed=0):
    """One sealed cell with the columns `score_sealed` reads. ``thin``: {model: k} keeps only k finite rows for
    that model; ``nan_model``: a model with no finite row at all."""
    rs = np.random.default_rng(seed)
    y = rs.normal(1.0, 0.4, n)
    models = {"SENTINEL": 0.18, "SENTINEL_mixture_median": 0.18, "mdn_b[mdn_b12_5k_lin]": 0.3,
              "gbm_imagery_context[gbm_imagery_context#v6]": 0.33, "location_knn[location_knn]": 0.7,
              "mdn_official": 0.5}
    out = {"row_id": [f"r{i}" for i in range(n)], "block": [f"b{i % 20}" for i in range(n)],
           "waterbody": [f"L{i % 10}" for i in range(n)], "dist_train_km": rs.uniform(0, 40, n),
           "turbidity_unit_class": "NTU", "lake_area_km2": np.where(np.arange(n) % 2, 5.0, 0.5),
           "y|chla": y, "y|tss": np.nan, "y|turbidity": np.nan, "y|secchi": np.nan,
           "y|turbidity_fnu": np.nan, "y|turbidity_all_units": np.nan}
    for m, sd in models.items():
        p = y + rs.normal(0, sd, n)
        if nan_model == m:
            p = np.full(n, np.nan)
        elif thin and m in thin:
            p = np.where(np.arange(n) < thin[m], p, np.nan)
        out[f"pred|chla|{m}"] = p
    pred_dir = tmp_path / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(out).to_parquet(pred_dir / "cell_headline.parquet", index=False)
    (pred_dir / "cells.json").write_text(json.dumps({"headline": n}))
    (pred_dir / "events_status.json").write_text(json.dumps({"headline": "not run: test"}))
    return pred_dir


def test_score_sealed_with_a_thin_descriptive_a_thin_claim_and_an_empty_model(tmp_path):
    mod = _orbit_test_mod()
    base = _sealed_cell(tmp_path / "a")
    res, pr, ev, evp, st, skips = mod.score_sealed(base, n_boot=50, events_art=None, label="SENTINEL")
    allrows = res[res.stratum == "all"]
    floor = [s for s in skips if s["kind"] == "stratum_below_floor"]
    assert not floor and len(allrows) == 6 and (allrows["n"] == 80).all()      # one row per model, every row kept
    # re-review F-2: label-floor skips are declared with their counts (unlabelled targets, thin track-E strata)
    lab = {(s["kind"], s["target"], s["stratum"]) for s in skips}
    assert {("target_below_label_floor", t, "all") for t in ("tss", "turbidity", "secchi")} <= lab
    assert all(s["n_labelled"] < 20 and s["reason"] for s in skips if s["kind"].endswith("label_floor"))
    assert set(res.stratum) > {"all"} and set(pr.comparator) >= {"mdn_official", "mdn_b[mdn_b12_5k_lin]"}
    assert pr[pr.stratum == "all"].skipped.isna().all()

    thin = _sealed_cell(tmp_path / "b", thin={"mdn_official": 12})     # a descriptive comparator on 12 rows
    res2, pr2, _, _, _, skips2 = mod.score_sealed(thin, n_boot=50, events_art=None, label="SENTINEL")
    a2 = res2[res2.stratum == "all"]
    assert a2.loc[a2.model == "SENTINEL", "n"].eq(80).all()                   # the claim comparison keeps every row
    assert not [s for s in skips2 if s["kind"] == "stratum_below_floor"]
    sk = pr2[(pr2.comparator == "mdn_official") & (pr2.stratum == "all")]
    assert len(sk) and sk.skipped.notna().all() and (sk["n"] == 12).all()   # and the thin one is a declared skip
    assert a2.loc[a2.model == "mdn_official", "below_floor"].all()          # R-07: counts, not a metric with a CI
    assert a2.loc[a2.model == "mdn_official", "mdsa"].isna().all()

    thin_claim = _sealed_cell(tmp_path / "c", thin={"gbm_imagery_context[gbm_imagery_context#v6]": 10})
    res3, pr3, _, _, _, skips3 = mod.score_sealed(thin_claim, n_boot=50, events_art=None, label="SENTINEL")
    fl3 = [s for s in skips3 if s["kind"] == "stratum_below_floor"]
    assert fl3 and all("refusing to score" in s["reason"] for s in fl3)          # R-08: contained to the stratum
    assert {s["stratum"] for s in fl3} and not len(res3)                          # no stratum survived; none scored

    empty = _sealed_cell(tmp_path / "d", nan_model="mdn_official")
    res4, pr4, _, _, _, skips4 = mod.score_sealed(empty, n_boot=50, events_art=None, label="SENTINEL")
    a4 = res4[res4.stratum == "all"]
    assert a4.loc[a4.model == "SENTINEL", "n"].eq(80).all()
    assert not [s for s in skips4 if s["kind"] == "stratum_below_floor"]
    assert a4.loc[a4.model == "mdn_official", "n"].eq(0).all()
    assert pr4[pr4.comparator == "mdn_official"].skipped.notna().all()


def test_register_refuses_the_whole_set_before_writing_anything(tmp_path):
    """B-02: a NaN reaching `log_result` used to abort the registration at row 665 of an irreversible look."""
    mod = _orbit_test_mod()
    thin = _sealed_cell(tmp_path / "e", thin={"mdn_official": 12})
    res, pr, ev, evp, st, skips = mod.score_sealed(thin, n_boot=50, events_art=None, label="SENTINEL")
    written = []
    n = mod.register(res, pr, ev, evp, experiment="orbit_TEST_dev_v5", label="SENTINEL", note="t",
                     version="dev_v5", extra={}, ev_status=st, log_result=lambda **kw: written.append(kw))
    assert n == len(written) and written
    assert all(np.isfinite(float(w["value"])) for w in written)        # never a NaN into value
    # E1 (corrected 2026-12-07): exactly one skip row; no skipped cell has a metric row, so no 0.0 placeholder exists
    skip_rows = [w for w in written if w["metric"] == mod.SKIP_METRIC]
    assert len(skip_rows) == 1
    assert not [w for w in written if w["metric"] != mod.SKIP_METRIC and "skipped" in w["metric"]]
    listed = skip_rows[0]["extra"]["skipped_cells"]
    assert skip_rows[0]["value"] == float(len(listed)) and listed
    assert all(s["reason"] for s in listed)
    offic = [s for s in listed if s["kind"] == "comparison_below_floor" and s["comparator"] == "mdn_official"]
    assert offic and all(s["n_rows"] <= 12 and s["reason"] for s in offic)
    assert [s["n_rows"] for s in offic if s["cell"] == "headline:all"] == [12]
    assert any(s["kind"] == "model_no_scorable_row" and s["model"] == "mdn_official" for s in listed)
    assert any(s["kind"] == "event_track_not_run" for s in listed)       # "not run: test" is declared, not a 0.0
    assert not [w for w in written if w["metric"] == "event_track_run" and w["value"] != 1.0]
    for w in written:                    # the thin comparator and model leave no number behind on their own
        assert not (w["metric"].endswith("_vs_mdn_official") and w["n"] == 12)
        assert not (w["model"] == "mdn_official" and w["metric"] == "mdsa")
    assert mod._registrable({"value": float("nan"), "model": "m", "metric": "x", "split": "s"})
    assert mod._registrable({"value": None, "model": "m", "metric": "x", "split": "s"})
    assert mod._registrable({"value": float("inf"), "model": "m", "metric": "x", "split": "s"})
    assert mod._registrable({"value": 1.0, "model": "", "metric": "x", "split": "s"})
    assert mod._registrable({"value": 1.0, "model": "m", "metric": "x", "split": ""})
    assert mod._registrable({"value": 1.0, "model": "m", "metric": "x", "split": "s",
                             "ci_low": float("nan"), "ci_high": 1.0})
    assert mod._registrable({"value": 1.0, "model": "m", "metric": "x", "split": "s"}) is None
    written.clear()                      # any future unrepresentable row, wherever it sits in the planned set
    seen = {"n": 0}

    def flag(kw):
        seen["n"] += 1
        return "unrepresentable in a future metric" if seen["n"] == 5 else None
    mod._registrable, keep = flag, mod._registrable
    try:
        with pytest.raises(ValueError, match="nothing was registered"):
            mod.register(res, pr, ev, evp, experiment="orbit_TEST_dev_v5", label="SENTINEL", note="t",
                         version="dev_v5", extra={}, ev_status=st, log_result=lambda **kw: written.append(kw))
    finally:
        mod._registrable = keep
    assert not written                                                  # not one row written before the refusal


def test_control_rows_close_an_open_claim(tmp_path, monkeypatch):
    """R-11 / mutant T2: nothing tested that a `predictions_sealed` or `look_aborted` registry row closes an open
    claim, so a crash between claim and marker would have left the claim open with no test noticing."""
    runs = tmp_path / "runs"
    monkeypatch.setattr(TL.paths, "RUNS_ROOT", runs)
    d = runs / "orbit" / TL.ROOT / "M2_test"
    d.mkdir(parents=True)
    freeze_sha = "f" * 64                       # open_claims takes the sha, not the freeze dict
    exp = TL.experiment("M2/test", "dev_v5")
    (d / "TEST_LOOK.json").write_text(json.dumps({"look": "M2/test", "freeze_sha256": "f" * 64, "pid": os.getpid(),
                                                  "host": __import__("socket").gethostname(), "experiment": exp}))
    seen = {"rows": set()}
    monkeypatch.setattr(TL, "_control_row", lambda e, m: (e, m) in seen["rows"])
    assert TL.open_claims(freeze_sha) == ["M2/test"]                      # no marker, no control row: still open
    seen["rows"].add((exp, "predictions_sealed"))
    assert TL.open_claims(freeze_sha) == []                               # a sealing row closes it
    seen["rows"] = {(exp, "look_aborted")}
    assert TL.open_claims(freeze_sha) == []                               # so does an abort row
    seen["rows"] = set()
    assert TL.open_claims(freeze_sha) == ["M2/test"]
    (d / "ABORTED.json").write_text("{}")
    assert TL.open_claims(freeze_sha) == []                               # and so does the on-disk marker



# --------------------------------------------- re-review 2026-12-07: B-1, F-2, F-7..F-10, F-14, F-18 (synthetic only)

def _event_cell(tmp_path, *, n=22, n_wb=11, n_blocks=8, chl_lo=1.0, chl_hi=30.0, single_wb=False, single_block=False,
                seed=0, e3_labels=True):
    """A sealed testB-like cell whose event track ran (shape of the reviewer's rr/synth_events.py)."""
    from sentinel.events import orbit as EO

    rs = np.random.default_rng(seed)
    chl = np.exp(rs.uniform(np.log(chl_lo), np.log(chl_hi), n))
    y = np.log10(chl)
    sc = ("derived", "direct", "climatology", "mdn_b_P", "gbm_P")
    out = {"row_id": [f"r{i}" for i in range(n)],
           "block": ["b0"] * n if single_block else [f"b{i % n_blocks}" for i in range(n)],
           "waterbody": ["L0"] * n if single_wb else [f"L{i % n_wb}" for i in range(n)],
           "dist_train_km": rs.uniform(0, 40, n), "turbidity_unit_class": "NTU", "lake_area_km2": 5.0,
           "y|chla": y, "ylin|chla": chl, "y|tss": np.nan, "y|turbidity": np.nan, "y|secchi": np.nan,
           "ylin|tss": np.nan if not e3_labels else rs.uniform(1, 100, n),
           "ylin|turbidity": np.nan if not e3_labels else rs.uniform(1, 100, n)}
    for m, sd in (("SENTINEL", .15), ("SENTINEL_mixture_median", .15), ("mdn_b[mdn_b12_5k_lin]", .3),
                  ("gbm_imagery_context[gbm_imagery_context#v6]", .3), ("location_knn[location_knn]", .6)):
        out[f"pred|chla|{m}"] = y + rs.normal(0, sd, n)
    for code in EO.E4A_CODES:
        for k in sc:
            pr_ = np.clip(rs.uniform(0, 1, n), 0.01, 0.99)
            out[f"event|{code}|{k}|raw"] = pr_
            out[f"event|{code}|{k}|cal"] = pr_
    for code, t in EO.E3_DEFS:
        out[f"event|{code}|derived|raw"] = rs.uniform(0, 1, n)
    d = tmp_path / "predictions"
    d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(out).to_parquet(d / "cell_testB_2026.parquet", index=False)
    (d / "cells.json").write_text(json.dumps({"testB_2026": n}))
    (d / "events_status.json").write_text(json.dumps({"testB_2026": "run"}))
    (d / "cells_skipped.json").write_text("{}")
    art = {"by_event": {c: {"prevalence_fit": 0.1, "fpr10_cut": {k: 0.5 for k in sc}} for c in EO.E4A_CODES}}
    return d, art


@pytest.mark.parametrize("case,kw", [("zero_positive_t50", {}),
                                      ("all_positive_t12", {"chl_lo": 60.0, "chl_hi": 400.0}),
                                      ("single_waterbody", {"single_wb": True, "chl_hi": 80.0}),
                                      ("single_block", {"single_block": True, "chl_hi": 80.0})])
def test_b1_an_undefined_event_metric_is_a_declared_skip_never_a_refusal(tmp_path, case, kw):
    """B-1: these cells used to make register() refuse the whole look after its numbers were shown."""
    mod = _orbit_test_mod()
    d, art = _event_cell(tmp_path / case, **kw)
    res, pr, ev, evp, st, sk = mod.score_sealed(d, n_boot=50, events_art=art, label="SENTINEL")
    assert st["testB_2026"] == "run"
    written = []
    n = mod.register(res, pr, ev, evp, experiment="orbit_TEST_dev_v5", label="SENTINEL", note="t", version="dev_v5",
                     extra={}, ev_status=st, stratum_skips=sk, n_boot=50, log_result=lambda **kw: written.append(kw))
    assert n == len(written) > 1
    for w in written:                                           # every written value and CI is finite
        assert np.isfinite(float(w["value"]))
        for k in ("ci_low", "ci_high"):
            assert w.get(k) is None or np.isfinite(float(w[k]))
    head = [w for w in written if w["metric"] == mod.SKIP_METRIC]
    assert len(head) == 1
    listed = head[0]["extra"]["skipped_cells"]
    assert head[0]["value"] == float(len(listed)) and all(s.get("reason") for s in listed)
    kinds = {s["kind"] for s in listed}
    assert kinds & {"event_comparison_undefined", "event_metric_undefined", "ci_undefined"}
    assert head[0]["extra"]["e1_rule_sha256"] == mod.E1_RULE_SHA256 and head[0]["extra"]["n_boot"] == 50
    if case in ("single_waterbody", "single_block"):
        un = [s for s in listed if s["kind"] == "event_comparison_undefined"]
        assert un and any("resampling units" in s["reason"] for s in un)
    if case == "zero_positive_t50":
        assert any(s["kind"] in ("event_comparison_undefined", "event_metric_undefined") and
                   s["reason"] == "no positive in the cell" for s in listed)
    assert all("B=50" in w["ci_method"] for w in written if w.get("ci_method"))       # F-18: the actual B
    ev_rows = [w for w in written if "power_flag" in (w.get("extra") or {})]
    assert ev_rows                                                                    # F-15: flag in extra


def test_f2_e3_without_labels_is_a_declared_skip_not_an_n_pos_zero(tmp_path):
    mod = _orbit_test_mod()
    d, art = _event_cell(tmp_path, chl_hi=80.0, e3_labels=False)
    res, pr, ev, evp, st, sk = mod.score_sealed(d, n_boot=50, events_art=art, label="SENTINEL")
    e3 = [s for s in sk if s["kind"] == "event_below_label_floor" and s["target"].startswith("E3")]
    assert len(e3) == 2 and all(s["n_labelled"] == 0 for s in e3)
    written = []
    mod.register(res, pr, ev, evp, experiment="x", label="SENTINEL", note="t", version="dev_v5", extra={},
                 ev_status=st, stratum_skips=sk, log_result=lambda **kw: written.append(kw))
    assert not [w for w in written if w["metric"].startswith("E3")]                   # no n_pos = 0.0 row


def test_b1_numbers_are_validated_before_anything_is_shown():
    src = (Path(__file__).resolve().parents[1] / "scripts" / "eval" / "orbit_test.py").read_text()
    main = src[src.index("def main() -> int:"):]
    assert main.index("validate_planned(planned)") < main.index(".to_csv(") < main.index("print(res[")
    assert main.index("_install_handlers()") < main.index("TL.claim(") < main.index("try:   # opened immediately")


def test_f8_registration_is_not_cut_by_a_signal(monkeypatch):
    import signal
    import time

    mod = _orbit_test_mod()
    got, fired = [], []

    def handler(signum, frame):
        fired.append(len(got))                                 # rows written when the signal was handled

    old = signal.signal(signal.SIGTERM, handler)
    try:
        planned = [dict(model="m", metric=f"x{i}", value=1.0, split="s") for i in range(6)]

        def lr(**kw):
            got.append(kw)
            if len(got) == 2:
                os.kill(os.getpid(), signal.SIGTERM)          # arrives mid-registration
        mod.write_registration(planned, lr)
        time.sleep(0.05)
        assert len(got) == 6 and fired == [6]                  # handled only after the whole set was written
    finally:
        signal.signal(signal.SIGTERM, old)


def test_f18_n_boot_is_not_a_cli_knob_on_the_test_look(monkeypatch):
    import sys

    mod = _orbit_test_mod()
    monkeypatch.setattr(sys, "argv", ["orbit_test.py", "--allow-test", "--look", "M2/test", "--n-boot", "200"])
    with pytest.raises(SystemExit, match="fixed"):
        mod.main()


def test_f14_an_all_skipped_run_plans_without_crashing():
    mod = _orbit_test_mod()
    planned, skips = mod.plan_registration(pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame(),
                                           experiment="x", label="SENTINEL", note="t", version="v", extra={},
                                           ev_status={"c": "not run: no events artifact"},
                                           stratum_skips=[{"kind": "target_below_label_floor", "cell": "c",
                                                           "target": "chla", "stratum": "all", "n_labelled": 3,
                                                           "reason": "fewer than 20 labelled rows"}])
    mod.validate_planned(planned)
    assert len(planned) == 1 and planned[0]["value"] == 2.0 and len(skips) == 2


def test_f9_f10_scoring_lock_and_process_identity(tmp_path, monkeypatch):
    monkeypatch.setattr(TL.paths, "RUNS_ROOT", tmp_path / "runs")
    (tmp_path / "runs" / "orbit" / TL.ROOT / "M2_test").mkdir(parents=True)
    lk = TL.acquire_scoring_lock("M2/test")
    with pytest.raises(TL.ProtectedDataError, match="SCORING.lock"):
        TL.acquire_scoring_lock("M2/test")
    lk.unlink()
    assert TL.proc_start() is not None
    d = tmp_path / "runs" / "orbit" / TL.ROOT / "M2_test"
    rec = {"look": "M2/test", "experiment": "orbit_TEST_x", "freeze_sha256": "f" * 64, "pid": os.getpid(),
           "host": __import__("socket").gethostname(), "proc_start": "1"}            # same pid, another start time
    (d / "TEST_LOOK.json").write_text(json.dumps(rec))
    assert TL.open_claims("f" * 64) == []
    rec["proc_start"] = TL.proc_start()
    (d / "TEST_LOOK.json").write_text(json.dumps(rec))
    assert TL.open_claims("f" * 64) == ["M2/test"]


def test_f5_f6_pins_cover_the_lake_cache_manifest_and_environment(tmp_path, monkeypatch):
    assert {"lake_cache", "hydrolakes_manifest"} <= set(TL.DATA_PIN_SPECS)
    assert TL._pin_root("RUNS:orbit/cache") == TL.paths.RUNS_ROOT / "orbit" / "cache"
    assert TL._pin_root("MANIFESTS:") == TL.paths.MANIFESTS
    from sentinel.models.orbit import guard as G

    assert "environment" in G.FREEZE_KEYS
    env = G.environment_pin(["numpy"])
    assert G.verify_environment({"environment": env})["n_distributions"] >= 1
    bad = json.loads(json.dumps(env))
    d0 = next(iter(bad["distributions"]))
    bad["distributions"][d0]["version"] = "0.0.0"
    with pytest.raises(G.ProtectedDataError, match="environment changed"):
        G.verify_environment({"environment": bad})
