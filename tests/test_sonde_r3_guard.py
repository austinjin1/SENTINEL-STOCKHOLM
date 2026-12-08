# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Unit tests of the M1 round-3 entry-point guard (sentinel/models/sonde_r3/guard.py) on a temporary registry and
file tree. No live project state is read."""

import hashlib
import json
from pathlib import Path

import pytest

from sentinel.models.sonde_r3 import guard as G


def _sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _row(rid, metric, extra, ts="2026-12-07T22:00:00+00:00", supersedes=None):
    return {"id": rid, "timestamp": ts, "workstream": "sonde", "experiment": G.EXPERIMENT, "model": "prereg_snapshot",
            "metric": metric, "value": 1.0, "split": "prereg", "supersedes": supersedes, "extra": extra}


@pytest.fixture
def tree(tmp_path):
    repo = tmp_path / "repo"
    (repo / "docs" / "preregistration").mkdir(parents=True)
    amend = repo / "docs" / "preregistration" / "sonde_round3_amendment.md"
    amend.write_text("amendment v0.1\n")
    route = repo / "docs" / "preregistration" / "sonde_round3_route.md"
    route.write_text("route\n")
    for p in (amend, route):
        p.chmod(0o444)
    pkg = repo / "sentinel" / "models" / "sonde_r3"
    pkg.mkdir(parents=True)
    code = pkg / "nets_hx.py"
    code.write_text("x = 1\n")
    code.chmod(0o444)
    reg = tmp_path / "registry.jsonl"
    prot = {"written_by": "lead", "sha256": {"docs/preregistration/sonde_round3_amendment.md": _sha(amend),
                                             "docs/preregistration/sonde_round3_route.md": _sha(route)}}
    reg.write_text(json.dumps(_row("aaaaaaaaaaaa", G.METRIC_PROTOCOL, prot)) + "\n")
    return repo, reg, code


def test_protocol_stamp_passes_without_codefreeze(tree):
    repo, reg, _ = tree
    out = G.require_round3("t", require_codefreeze=False, registry_path=reg, repo=repo)
    assert out["protocol_row"] == "aaaaaaaaaaaa" and out["protocol_n_files"] == 2


def test_codefreeze_required_by_default(tree):
    repo, reg, _ = tree
    with pytest.raises(G.Round3GuardError, match="code freeze is not stamped"):
        G.require_round3("t", registry_path=reg, repo=repo)


def test_changed_protocol_file_refused(tree):
    repo, reg, _ = tree
    p = repo / "docs" / "preregistration" / "sonde_round3_route.md"
    p.chmod(0o644)
    p.write_text("route edited\n")
    p.chmod(0o444)
    with pytest.raises(G.Round3GuardError, match="sha256"):
        G.require_round3("t", require_codefreeze=False, registry_path=reg, repo=repo)


def test_writable_protocol_file_refused(tree):
    repo, reg, _ = tree
    (repo / "docs" / "preregistration" / "sonde_round3_route.md").chmod(0o644)
    with pytest.raises(G.Round3GuardError, match="writable"):
        G.require_round3("t", require_codefreeze=False, registry_path=reg, repo=repo)


def test_non_lead_row_ignored(tree):
    repo, reg, _ = tree
    rows = [json.loads(line) for line in reg.read_text().splitlines()]
    rows[0]["extra"]["written_by"] = "M1"
    reg.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(G.Round3GuardError, match="no lead-written"):
        G.require_round3("t", require_codefreeze=False, registry_path=reg, repo=repo)


def test_codefreeze_passes_and_unlisted_file_refused(tree):
    repo, reg, code = tree
    verify, _ = _dep(repo)
    cf = {"written_by": "lead", "code_sha256": {"sentinel/models/sonde_r3/nets_hx.py": _sha(code)}, "verify": verify}
    with open(reg, "a") as fh:
        fh.write(json.dumps(_row("bbbbbbbbbbbb", G.METRIC_CODEFREEZE, cf, ts="2026-12-08T00:00:00+00:00")) + "\n")
    out = G.require_round3("t", registry_path=reg, repo=repo)
    assert out["codefreeze_row"] == "bbbbbbbbbbbb" and out["code_n_files"] == 1
    extra = repo / "sentinel" / "models" / "sonde_r3" / "unlisted.py"
    extra.write_text("y = 2\n")
    with pytest.raises(G.Round3GuardError, match="not in the stamped code list"):
        G.require_round3("t", registry_path=reg, repo=repo)


def test_superseding_lead_row_governs(tree):
    repo, reg, _ = tree
    amend = repo / "docs" / "preregistration" / "sonde_round3_amendment.md"
    new = {"written_by": "lead", "sha256": {"docs/preregistration/sonde_round3_amendment.md": _sha(amend)}}
    with open(reg, "a") as fh:
        fh.write(json.dumps(_row("cccccccccccc", G.METRIC_PROTOCOL, new, ts="2026-12-09T00:00:00+00:00",
                                 supersedes="aaaaaaaaaaaa")) + "\n")
    out = G.require_round3("t", require_codefreeze=False, registry_path=reg, repo=repo)
    assert out["protocol_row"] == "cccccccccccc" and out["protocol_n_files"] == 1


def test_guard_writes_nothing(tree):
    repo, reg, _ = tree
    before = {p: (p.stat().st_mtime_ns, p.stat().st_size) for p in list(repo.rglob("*")) + [reg] if p.is_file()}
    G.status(registry_path=reg, repo=repo)
    after = {p: (p.stat().st_mtime_ns, p.stat().st_size) for p in list(repo.rglob("*")) + [reg] if p.is_file()}
    assert before == after


def _pin_row(rid, code, ts="2026-12-08T01:00:00+00:00", verify=None):
    return {"id": rid, "timestamp": ts, "workstream": "M1-sonde", "experiment": G.CODEPIN_EXPERIMENT,
            "model": "codepin", "metric": G.METRIC_CODEPIN, "value": float(len(code)), "split": "prereg",
            "supersedes": None, "extra": {"pre_review": True, "code_sha256": code, "file_sha256": "f" * 64,
                                          "verify": verify if verify is not None else {}}}


def _dep(repo):
    d = repo / "sentinel" / "core" / "dep.py"
    d.parent.mkdir(parents=True, exist_ok=True)
    if not d.exists():
        d.write_text("y = 1\n")
    return {str(d): G.pin_record(d, "file")}, d


def test_development_gate_needs_codepin(tree):
    repo, reg, _ = tree
    with pytest.raises(G.Round3GuardError, match="no pre-review code-pin entry"):
        G.require_development("t", registry_path=reg, repo=repo)


def test_development_gate_passes_and_tracks_edits(tree):
    repo, reg, code = tree
    verify, _ = _dep(repo)
    with open(reg, "a") as fh:
        fh.write(json.dumps(_pin_row("dddddddddddd", {"sentinel/models/sonde_r3/nets_hx.py": _sha(code)},
                                     verify=verify)) + "\n")
    out = G.require_development("t", registry_path=reg, repo=repo)
    assert out["codepin_row"] == "dddddddddddd" and out["pre_review"] is True
    code.chmod(0o644)
    code.write_text("x = 2\n")
    with pytest.raises(G.Round3GuardError, match="does not match"):
        G.require_development("t", registry_path=reg, repo=repo)
    (repo / "sentinel" / "models" / "sonde_r3" / "new_module.py").write_text("z = 3\n")
    with pytest.raises(G.Round3GuardError, match="not in code-pin entry"):
        G.require_development("t", registry_path=reg, repo=repo)


def test_development_gate_does_not_satisfy_final(tree):
    repo, reg, code = tree
    verify, _ = _dep(repo)
    with open(reg, "a") as fh:
        fh.write(json.dumps(_pin_row("eeeeeeeeeeee", {"sentinel/models/sonde_r3/nets_hx.py": _sha(code)},
                                     verify=verify)) + "\n")
    with pytest.raises(G.Round3GuardError, match="code freeze is not stamped"):
        G.require_round3("t", registry_path=reg, repo=repo)


def test_development_gate_needs_the_dependency_map(tree):          # review F8
    repo, reg, code = tree
    with open(reg, "a") as fh:
        fh.write(json.dumps(_pin_row("ffffffffffff", {"sentinel/models/sonde_r3/nets_hx.py": _sha(code)})) + "\n")
    with pytest.raises(G.Round3GuardError, match="no dependency/data verification map"):
        G.require_development("t", registry_path=reg, repo=repo)


def test_development_gate_checks_dependencies_and_data(tree, tmp_path):   # review F8
    repo, reg, code = tree
    verify, dep = _dep(repo)
    data = tmp_path / "data.parquet"
    data.write_bytes(b"abc")
    ddir = tmp_path / "boosters"
    ddir.mkdir()
    (ddir / "b.txt").write_text("1")
    verify.update({str(data): G.pin_record(data, "file"), str(ddir): G.pin_record(ddir, "bigdir")})
    with open(reg, "a") as fh:
        fh.write(json.dumps(_pin_row("abababababab", {"sentinel/models/sonde_r3/nets_hx.py": _sha(code)},
                                     verify=verify)) + "\n")
    assert G.require_development("t", registry_path=reg, repo=repo)["verify"] == verify
    dep.write_text("y = 2\n")
    with pytest.raises(G.Round3GuardError, match="differ"):
        G.require_development("t", registry_path=reg, repo=repo)
    dep.write_text("y = 1\n")
    (ddir / "c.txt").write_text("2")
    with pytest.raises(G.Round3GuardError, match="differ"):
        G.require_development("t", registry_path=reg, repo=repo)


def test_final_stage_verifies_the_dependency_map(tree):             # re-check R4a
    repo, reg, code = tree
    verify, dep = _dep(repo)
    with open(reg, "a") as fh:                                        # the stamp names a code-pin entry with the map
        fh.write(json.dumps(_pin_row("cdcdcdcdcdcd", {"sentinel/models/sonde_r3/nets_hx.py": _sha(code)},
                                     verify=verify)) + "\n")
        cf = {"written_by": "lead", "code_sha256": {"sentinel/models/sonde_r3/nets_hx.py": _sha(code)},
              "codepin_row": "cdcdcdcdcdcd"}
        fh.write(json.dumps(_row("cfcfcfcfcfcf", G.METRIC_CODEFREEZE, cf, ts="2026-12-08T02:00:00+00:00")) + "\n")
    assert G.require_round3("t", registry_path=reg, repo=repo)["verify"] == verify
    dep.write_text("y = 3\n")
    with pytest.raises(G.Round3GuardError, match="differ"):
        G.require_round3("t", registry_path=reg, repo=repo)


def test_final_stage_needs_a_map(tree):                             # re-check R4a
    repo, reg, code = tree
    cf = {"written_by": "lead", "code_sha256": {"sentinel/models/sonde_r3/nets_hx.py": _sha(code)}}
    with open(reg, "a") as fh:
        fh.write(json.dumps(_row("cececececece", G.METRIC_CODEFREEZE, cf, ts="2026-12-08T03:00:00+00:00")) + "\n")
    with pytest.raises(G.Round3GuardError, match="no dependency/data verification map"):
        G.require_round3("t", registry_path=reg, repo=repo)


def test_environment_pin(tmp_path):                                  # re-check R1: an env's pip freeze
    import sys
    rec = G.pin_record(Path(sys.executable), "env")
    assert rec["kind"] == "env" and len(rec["sha256"]) == 64
    assert G.verify_pins({sys.executable: rec}) == {}
    assert G.verify_pins({sys.executable: {"kind": "env", "sha256": "0" * 64}}) == {sys.executable: "env differs"}


def test_environment_pin_ignores_the_projects_own_commit(monkeypatch):   # entry-11 re-check N2
    import sys
    base = ("numpy==2.2.6\n-e git+https://github.com/x/SENTINEL-STOCKHOLM.git@c0606d74#egg=sentinel\n"
            "-e git+https://github.com/y/other.git@abc#egg=other\ntorch==2.7.1+cu118\n")
    monkeypatch.setattr(G, "env_freeze", lambda py: base)
    rec = G.pin_record(Path(sys.executable), "env")
    monkeypatch.setattr(G, "env_freeze", lambda py: base.replace("c0606d74", "ffffffff"))   # a new commit
    assert G.verify_pins({sys.executable: rec}) == {}
    monkeypatch.setattr(G, "env_freeze", lambda py: base.replace("numpy==2.2.6", "numpy==2.3.0"))
    assert G.verify_pins({sys.executable: rec}) == {sys.executable: "env differs"}        # third-party lines count
    monkeypatch.setattr(G, "env_freeze", lambda py: base.replace("other.git@abc", "other.git@abd"))
    assert G.verify_pins({sys.executable: rec}) == {sys.executable: "env differs"}        # so do other editables


def test_freeze_filter_drops_only_the_projects_own_line():             # entry-12 re-check A1
    text = ("-e git+https://github.com/x/SENTINEL-STOCKHOLM.git@c0606d74#egg=sentinel\n"
            "-e git+https://github.com/z/sentinelhub-py.git@abc#egg=sentinelhub\n"
            "sentinelsat==1.2.1\nnumpy==2.2.6\n")
    out = G.freeze_for_pin(text)
    assert "#egg=sentinel\n" not in out and "#egg=sentinelhub" in out and "sentinelsat==1.2.1" in out
    assert G.freeze_for_pin(text.replace("@abc#", "@abd#")) != out          # another editable install still counts
