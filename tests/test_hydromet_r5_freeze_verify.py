# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Enumeration-based freeze verification (ruling ``e8c2c99778e4``), with positive controls.

The ruling: a freeze is verified against its recorded ``frozen_files`` enumeration, never against a fresh glob
expansion, and divergence between the two is reported as a finding rather than raised as a failure.

These tests pin the two behaviours that matter and prove each can fail:

* the enumeration reproduces the recorded hash for the real M6 freeze, and stops reproducing when an enumerated file
  is modified or deleted (the real integrity failure);
* the divergence report is purely additive for M6 today and is never raised.
"""

from __future__ import annotations

import json
import pathlib
import shutil

import pytest

from sentinel.hydromet_sota.r5.freeze_verify import (expansion_divergence, report, verify_by_enumeration)

REPO = pathlib.Path(__file__).resolve().parents[1]
FREEZE = "docs/preregistration/FREEZE_hydromet.json"
GUARD = "sentinel.models.hydromet.guard"


def test_m6_freeze_verifies_against_its_own_enumeration():
    """The authoritative check. 46 enumerated files, reproducing 5bd7d329..., with none missing."""
    res = verify_by_enumeration(FREEZE)
    assert res["reproduces"], res
    assert res["n_enumerated"] == 46, res
    assert not res["missing_enumerated_files"], res


def test_the_glob_expansion_diverges_and_that_is_only_a_finding():
    """Divergence is real, purely additive, and must never be raised as a failure.

    This is the state the ruling describes: `load_freeze(check_code=True)` raises on a re-expansion while the
    freeze itself is sound.
    """
    d = expansion_divergence(FREEZE, GUARD)
    assert d["error"] is None, d
    assert d["n_recorded"] == 46, d
    assert d["n_expanded_now"] > d["n_recorded"], "expected additive drift; see hydromet_round5_deviations_01.md"
    assert not d["no_longer_expanded"], f"an enumerated file is no longer matched: {d['no_longer_expanded']}"
    assert d["is_purely_additive"] is True, d
    assert d["severity"] == "finding, not failure"


def test_report_gives_both_answers_and_keeps_them_apart():
    r = report(FREEZE, GUARD)
    assert r["verification"]["reproduces"] is True
    assert "VERIFIED by enumeration" in r["verdict"]
    assert "finding only" in r["verdict"]


def _clone(tmp_path) -> pathlib.Path:
    """A tiny fake repo: a freeze enumerating two files, with a hash computed over them."""
    import hashlib
    root = tmp_path / "repo"
    (root / "docs" / "preregistration").mkdir(parents=True)
    (root / "pkg").mkdir()
    (root / "pkg" / "a.py").write_text("A = 1\n")
    (root / "pkg" / "b.py").write_text("B = 2\n")
    rels = ["pkg/a.py", "pkg/b.py"]
    h = hashlib.sha256()
    for rel in sorted(rels):
        h.update(rel.encode())
        h.update((root / rel).read_bytes())
    (root / "docs" / "preregistration" / "FREEZE_x.json").write_text(
        json.dumps({"frozen_files": rels, "scoring_code_sha256": h.hexdigest()}))
    return root


def test_positive_control_a_modified_enumerated_file_fails_verification(tmp_path):
    """POSITIVE CONTROL. Without this, the passing test above could be a verifier that always says yes."""
    root = _clone(tmp_path)
    assert verify_by_enumeration("docs/preregistration/FREEZE_x.json", root)["reproduces"] is True
    (root / "pkg" / "a.py").write_text("A = 999\n")               # modify an ENUMERATED file
    res = verify_by_enumeration("docs/preregistration/FREEZE_x.json", root)
    assert res["reproduces"] is False, "a modified enumerated file must fail verification"
    assert "MODIFIED or DELETED" in res["reading"]


def test_positive_control_a_deleted_enumerated_file_fails_and_is_named(tmp_path):
    """POSITIVE CONTROL. Deletion must fail AND be named, so the failure is actionable."""
    root = _clone(tmp_path)
    (root / "pkg" / "b.py").unlink()
    res = verify_by_enumeration("docs/preregistration/FREEZE_x.json", root)
    assert res["reproduces"] is False
    assert res["missing_enumerated_files"] == ["pkg/b.py"], res


def test_negative_control_an_added_file_does_not_affect_verification(tmp_path):
    """The whole point of the ruling: a file added alongside the frozen set must NOT break verification."""
    root = _clone(tmp_path)
    (root / "pkg" / "c_added_later.py").write_text("C = 3\n")
    res = verify_by_enumeration("docs/preregistration/FREEZE_x.json", root)
    assert res["reproduces"] is True, "an added file must not disturb an enumeration-based verification"


def test_a_freeze_without_an_enumeration_is_refused(tmp_path):
    """A freeze that records no file list cannot be verified this way, and must say so rather than pass vacuously."""
    root = tmp_path / "r"
    (root / "docs" / "preregistration").mkdir(parents=True)
    (root / "docs" / "preregistration" / "FREEZE_y.json").write_text(json.dumps({"scoring_code_sha256": "x" * 64}))
    with pytest.raises(ValueError, match="records no 'frozen_files'"):
        verify_by_enumeration("docs/preregistration/FREEZE_y.json", root)


def test_divergence_reports_an_unimportable_guard_rather_than_hiding_it(tmp_path):
    """A guard module that cannot be imported is reported, because a check that silently did nothing is worse."""
    root = _clone(tmp_path)
    d = expansion_divergence("docs/preregistration/FREEZE_x.json", "sentinel.not_a_real_module", root)
    assert d["error"] is not None and "ModuleNotFoundError" in d["error"], d
