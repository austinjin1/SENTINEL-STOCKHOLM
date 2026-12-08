# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""R3-A stamp guard (sentinel/models/microbe_r3/guard.py). Every case uses a synthetic repository root and a
synthetic registry under tmp_path; the real registry and the real files are never read or written."""

from __future__ import annotations

import hashlib
import json

import pytest

from sentinel.models.microbe_r3 import guard as G

AMD, ROUTE = G.GOVERNING


def _repo(tmp_path):
    root = tmp_path / "repo"
    for rel, text in ((AMD, "amendment v1\n"), (ROUTE, "route v1\n")):
        f = root / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(text)
    return root


def _sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _row(shas: dict, written_by="lead", experiment=G.STAMP_EXPERIMENT, rid="aaaaaaaaaaaa"):
    return {"id": rid, "timestamp": "2026-12-07T22:28:48+00:00", "workstream": "M3-microbe",
            "experiment": experiment, "extra": {"written_by": written_by, "sha256": shas}}


def _registry(tmp_path, rows):
    reg = tmp_path / "registry.jsonl"
    reg.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return reg


def test_refuses_when_unstamped(tmp_path):
    root = _repo(tmp_path)
    reg = _registry(tmp_path, [])
    with pytest.raises(G.Round3StampError):
        G.require_round3_stamp("R3-A test", reg, root)


def test_refuses_with_no_registry_file(tmp_path):
    root = _repo(tmp_path)
    with pytest.raises(G.Round3StampError):
        G.require_round3_stamp("R3-A test", tmp_path / "absent.jsonl", root)


def test_accepts_when_both_files_stamped_by_lead_at_current_hash(tmp_path):
    root = _repo(tmp_path)
    reg = _registry(tmp_path, [_row({AMD: _sha(root / AMD), ROUTE: _sha(root / ROUTE)})])
    st = G.require_round3_stamp("R3-A test", reg, root)
    assert all(v["stamped"] and v["row_id"] == "aaaaaaaaaaaa" for v in st.values())


def test_accepts_upper_case_digest_in_the_row(tmp_path):
    root = _repo(tmp_path)
    reg = _registry(tmp_path, [_row({AMD: _sha(root / AMD).upper(), ROUTE: _sha(root / ROUTE)})])
    G.require_round3_stamp("R3-A test", reg, root)


def test_refuses_when_the_amendment_changed_after_its_stamp(tmp_path):
    root = _repo(tmp_path)
    reg = _registry(tmp_path, [_row({AMD: _sha(root / AMD), ROUTE: _sha(root / ROUTE)})])
    (root / AMD).write_text("amendment v1 edited after the stamp\n")
    with pytest.raises(G.Round3StampError, match="microbe_round3_amendment"):
        G.require_round3_stamp("R3-A test", reg, root)


def test_refuses_when_the_route_file_changed_after_its_stamp(tmp_path):
    root = _repo(tmp_path)
    reg = _registry(tmp_path, [_row({AMD: _sha(root / AMD), ROUTE: _sha(root / ROUTE)})])
    (root / ROUTE).write_text("route v2\n")
    with pytest.raises(G.Round3StampError, match="microbe_round3_route"):
        G.require_round3_stamp("R3-A test", reg, root)


def test_refuses_when_a_governing_file_is_missing(tmp_path):
    root = _repo(tmp_path)
    reg = _registry(tmp_path, [_row({AMD: _sha(root / AMD), ROUTE: _sha(root / ROUTE)})])
    (root / ROUTE).unlink()
    with pytest.raises(G.Round3StampError, match="missing"):
        G.require_round3_stamp("R3-A test", reg, root)


def test_refuses_when_only_one_file_is_stamped(tmp_path):
    root = _repo(tmp_path)
    reg = _registry(tmp_path, [_row({AMD: _sha(root / AMD)})])
    with pytest.raises(G.Round3StampError, match="microbe_round3_route"):
        G.require_round3_stamp("R3-A test", reg, root)


def test_refuses_a_row_not_written_by_the_lead(tmp_path):
    root = _repo(tmp_path)
    reg = _registry(tmp_path, [_row({AMD: _sha(root / AMD), ROUTE: _sha(root / ROUTE)}, written_by="M3")])
    with pytest.raises(G.Round3StampError):
        G.require_round3_stamp("R3-A test", reg, root)


def test_refuses_a_row_of_another_experiment(tmp_path):
    root = _repo(tmp_path)
    reg = _registry(tmp_path, [_row({AMD: _sha(root / AMD), ROUTE: _sha(root / ROUTE)},
                                    experiment="microbe/prereg_snapshot_draft")])
    with pytest.raises(G.Round3StampError):
        G.require_round3_stamp("R3-A test", reg, root)


def test_a_stamp_of_an_older_version_does_not_cover_the_current_one(tmp_path):
    root = _repo(tmp_path)
    old = {AMD: _sha(root / AMD), ROUTE: _sha(root / ROUTE)}
    (root / AMD).write_text("amendment v2\n")
    reg = _registry(tmp_path, [_row(old)])
    with pytest.raises(G.Round3StampError):
        G.require_round3_stamp("R3-A test", reg, root)
    reg = _registry(tmp_path, [_row(old), _row({AMD: _sha(root / AMD)}, rid="bbbbbbbbbbbb")])
    st = G.require_round3_stamp("R3-A test", reg, root)
    assert st[AMD]["row_id"] == "bbbbbbbbbbbb" and st[ROUTE]["row_id"] == "aaaaaaaaaaaa"


def test_the_guard_never_imports_the_arch_v2_stamp_module():
    import inspect

    src = inspect.getsource(G)
    assert "from sentinel.models.microbe import stamp" not in src and "microbe.stamp import" not in src
