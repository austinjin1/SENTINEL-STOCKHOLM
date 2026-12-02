# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Round 3 (entry 21, 2026-11-13): the counted arm ``context_free`` is A3's change with KD weight 0 and nothing
else altered. Synthetic only — no row, checkpoint or registry row is read."""

from __future__ import annotations

from sentinel.models.litev2 import fit as FT
from sentinel.models.litev2 import harness as H


def test_context_free_is_anchor_lite_without_context_and_without_kd():
    """Everything else unchanged is a property worth asserting, not a claim in a document: the fitted config must
    differ from ANCHOR-Lite's in exactly ``use_context`` and ``kd_weight``."""
    a, c = FT.arm_config("anchor_lite"), FT.arm_config("context_free")
    assert c["use_context"] is False and a["use_context"] is True
    assert c["kd_weight"] == 0.0 and a["kd_weight"] == 0.3
    differ = {k for k in set(a) | set(c) if a.get(k) != c.get(k)}
    assert differ == {"use_context", "kd_weight", "arm"}, differ


def test_context_free_is_a_candidate_and_not_a_comparator():
    assert H.is_candidate("context_free")
    assert "context_free" not in H.COMPARATORS


def test_context_free_matches_a3_apart_from_kd():
    """A3 is the round-2 ablation this arm promotes; the only difference is the KD weight."""
    a3, c = FT.arm_config("A3"), FT.arm_config("context_free")
    differ = {k for k in set(a3) | set(c) if a3.get(k) != c.get(k)}
    assert differ == {"kd_weight", "arm"}, differ
    assert a3["kd_weight"] == 0.3 and c["kd_weight"] == 0.0
