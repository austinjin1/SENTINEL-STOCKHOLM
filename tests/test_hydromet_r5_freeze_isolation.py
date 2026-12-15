# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""M6 round 5: every round-5 file lies outside every workstream's freeze globs (determination ``7fddec3997e3``).

**Why this is a test and not a note in the amendment.** M3 checked its paths against the one glob it had quoted in
its own amendment, matched a different entry of the seven in ``microbe.testlook.FROZEN_GLOBS``, and the scoring-code
hash of a spent, closed, unrepeatable test look stopped reproducing. A description of isolation is not isolation; a
test with a positive control is.

M6 made the same mistake tonight and these tests are what caught it: four round-5 development scripts were created at
``scripts/eval/hydromet_r5_*.py``, which matches ``sentinel.models.hydromet.guard.FROZEN_GLOBS``'s own
``scripts/eval/hydromet_*.py``. They were moved to ``scripts/eval/hydromet_r5/`` and their sha256s are unchanged by
the move. See ``docs/preregistration/hydromet_round5_deviations_01.md``.

The checks run against the globs as DISCOVERED at run time
(:func:`sentinel.hydromet_sota.r5.freeze_globs.all_freeze_globs`), not against a list copied into this file, because
a copied list is the failure mode being guarded.
"""

from __future__ import annotations

import pathlib

import pytest

from sentinel.hydromet_sota.r5.freeze_globs import (all_freeze_globs, assert_outside_every_freeze, matches,
                                                    scoring_hashes)

REPO = pathlib.Path(__file__).resolve().parents[1]

# Every file round 5 has created. Kept explicit so that adding one to the round without adding it here is itself a
# visible omission rather than a silent gap.
R5_FILES = [
    "sentinel/hydromet_sota/r5/__init__.py",
    "sentinel/hydromet_sota/r5/pins.py",
    "sentinel/hydromet_sota/r5/freeze_globs.py",
    "scripts/eval/hydromet_r5/headroom.py",
    "scripts/eval/hydromet_r5/confounds.py",
    "scripts/eval/hydromet_r5/attr_screen.py",
    "scripts/eval/hydromet_r5/d4_controls.py",
    "scripts/data/hydromet_r5_code_pins.py",
    "scripts/data/hydromet_r5_ea_schema_lock.py",
    "tests/test_hydromet_r5_freeze_isolation.py",
    "docs/preregistration/hydromet_round5_amendment_draft.md",
    "docs/preregistration/hydromet_round5_ea_schema_lock.json",
]


def test_every_round5_file_lies_outside_every_freeze_glob():
    """The property. Checked one glob at a time, against all of them, for each file individually."""
    assert_outside_every_freeze(R5_FILES)


def test_the_round5_file_list_is_not_stale():
    """A list naming files that do not exist would pass the test above while protecting nothing."""
    missing = [p for p in R5_FILES if not (REPO / p).is_file()]
    assert not missing, f"R5_FILES names file(s) that do not exist; update the list: {missing}"


def test_no_round5_file_was_left_in_the_old_location():
    """The four moved scripts must not reappear under ``scripts/eval/hydromet_r5_*.py``.

    A re-created file there would silently move ``hydromet.guard.scoring_code_sha256()`` again."""
    stragglers = sorted(p.relative_to(REPO).as_posix()
                        for p in (REPO / "scripts" / "eval").glob("hydromet_r5_*.py"))
    assert not stragglers, (
        "round-5 script(s) are back inside sentinel.models.hydromet.guard.FROZEN_GLOBS' "
        f"'scripts/eval/hydromet_*.py': {stragglers}")


@pytest.mark.parametrize("planted,expect_source", [
    ("scripts/eval/hydromet_r5_headroom.py", "sentinel.models.hydromet.guard.FROZEN_GLOBS"),
    ("scripts/train/microbe_r4_dev.py", "sentinel.models.microbe.testlook.FROZEN_GLOBS"),
    ("sentinel/models/hydromet/anything.py", "sentinel.models.hydromet.guard.FROZEN_GLOBS"),
    ("configs/hydromet/anything.yaml", "sentinel.models.hydromet.guard.FROZEN_GLOBS"),
])
def test_positive_control_the_matcher_catches_paths_that_do_match(planted, expect_source):
    """POSITIVE CONTROL. Without it, the checks above would pass just as happily on a matcher that never matches.

    The second case is M3's actual incident path, so this suite is known to catch the failure it was written for."""
    hits = matches(planted)
    assert hits, f"{planted} must be detected as inside a freeze glob, but the matcher returned nothing"
    assert any(src == expect_source for src, _ in hits), f"{planted}: expected {expect_source}, got {hits}"
    with pytest.raises(RuntimeError, match="inside a freeze glob"):
        assert_outside_every_freeze([planted])


def test_negative_control_a_subdirectory_does_not_match_a_single_star_glob():
    """The move only works because ``*`` does not cross a separator. If that ever stops holding, the remedy is
    wrong and this test says so before a hash moves."""
    assert not matches("scripts/eval/hydromet_r5/headroom.py")
    assert matches("scripts/eval/hydromet_r5_headroom.py")


def test_every_declared_glob_source_is_readable():
    """A glob that cannot be read is a glob that cannot be checked against, so an unreadable source is a failure
    rather than a skip."""
    unreadable = {k: v for k, v in all_freeze_globs().items()
                  if any(str(g).startswith("<UNREADABLE") for g in v)}
    assert not unreadable, f"freeze glob source(s) could not be read: {unreadable}"


def test_at_least_the_known_glob_sources_are_discovered():
    """Guards against a discovery list that silently shrinks to nothing."""
    found = all_freeze_globs()
    assert len(found) >= 10, f"only {len(found)} glob sources discovered; the project has at least ten"
    total = sum(len(v) for v in found.values())
    assert total >= 40, f"only {total} globs discovered across {len(found)} sources"


def test_m6_frozen_file_enumeration_still_reproduces_the_v1_freeze_hash():
    """The v1 test look must remain provable BY ITS OWN ENUMERATION.

    ``scoring_code_sha256()`` re-expands the globs and therefore does NOT reproduce ``5bd7d329...`` -- 48 round-3 and
    round-4 development scripts have landed inside ``scripts/{eval,train}/hydromet_*.py`` since the freeze, which is
    a pre-existing finding recorded in ``hydromet_round5_deviations_01.md`` for the lead, and is NOT round 5's to
    remedy. What this test protects is the thing that still works: hashing the freeze's own ``frozen_files`` list
    reproduces the recorded hash exactly, so the spent look can still prove it was scored by the code it names.

    If this ever fails, a frozen file has been MODIFIED rather than merely added alongside, which is a different and
    far more serious thing.
    """
    import hashlib
    import json

    fz = json.loads((REPO / "docs" / "preregistration" / "FREEZE_hydromet.json").read_text())
    h = hashlib.sha256()
    for rel in sorted(fz["frozen_files"]):
        f = REPO / rel
        h.update(rel.encode())
        h.update(f.read_bytes() if f.is_file() else b"<missing>")
    assert h.hexdigest() == fz["scoring_code_sha256"], (
        "the 46 files the v1 freeze enumerates no longer reproduce its scoring_code_sha256: a FROZEN FILE HAS BEEN "
        "MODIFIED OR DELETED, which is not the additive glob drift recorded in the deviations entry")


def test_scoring_hashes_are_measurable():
    """`scoring_hashes()` is how a caller measures before and after rather than asserting nothing moved."""
    h = scoring_hashes()
    assert h, "no scoring_code_sha256 source was reachable"
    broken = {k: v for k, v in h.items() if str(v).startswith("<")}
    assert not broken, f"scoring_code_sha256 unreadable for: {broken}"
