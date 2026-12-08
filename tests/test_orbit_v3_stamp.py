# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Round-3 stamp gate (sentinel/models/orbit_v3/stamp.py): scratch repo and registry only."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sentinel.models.orbit_v3 import stamp as S  # noqa: E402


def _repo(tmp_path, *, read_only=True):
    for rel in S.STAMPED_FILES:
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(f"content of {rel}\n")
        if read_only:
            os.chmod(p, 0o444)
    return tmp_path


def _row(repo, *, written_by="lead", metric=S.STAMP_METRIC, drop=None, wrong=None):
    shas = {rel: hashlib.sha256((repo / rel).read_bytes()).hexdigest() for rel in S.STAMPED_FILES}
    if drop:
        shas.pop(drop)
    if wrong:
        shas[wrong] = "0" * 64
    return {"id": "abc123def456", "timestamp": "2026-12-07T23:00:00+00:00", "experiment": S.STAMP_EXPERIMENT,
            "metric": metric, "extra": {"written_by": written_by, "sha256": shas}}


def _reg(tmp_path, rows):
    reg = tmp_path / "registry.jsonl"
    reg.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return reg


def test_a_valid_lead_row_opens_the_gate(tmp_path):
    repo = _repo(tmp_path)
    st = S.require_round3_stamp("t", _reg(tmp_path, [_row(repo)]), repo)
    assert st["stamped"] and st["row_id"] == "abc123def456"


@pytest.mark.parametrize("kw", [{"written_by": "M2 engineer"}, {"metric": "n_files"},
                                {"drop": S.STAMPED_FILES[3]}, {"wrong": S.STAMPED_FILES[0]}])
def test_wrong_writer_metric_or_hashes_keep_it_shut(tmp_path, kw):
    repo = _repo(tmp_path)
    with pytest.raises(S.Round3StampError):
        S.require_round3_stamp("t", _reg(tmp_path, [_row(repo, **kw)]), repo)


def test_an_edit_or_a_writable_file_closes_the_gate(tmp_path):
    repo = _repo(tmp_path)
    reg = _reg(tmp_path, [_row(repo)])
    p = repo / S.STAMPED_FILES[0]
    os.chmod(p, 0o644)
    assert not S.stamp_status(reg, repo)["stamped"]                       # writable
    p.write_text("edited\n")
    os.chmod(p, 0o444)
    assert not S.stamp_status(reg, repo)["stamped"]                       # hash no longer matches


def test_the_real_round3_stamp_is_valid():
    st = S.stamp_status()
    assert st["stamped"], st["reason"]
