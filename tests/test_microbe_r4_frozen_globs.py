# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Round-4 files must match NO glob of either microbe look's frozen set — and the spent NEON
look's scoring hash must still equal its stamped value.

**Why this test exists (incident row `7fddec3997e3`, 2026-12-15).** `scripts/train/microbe_r4_dev.py`
and `scripts/train/microbe_r4_prep.py` were created inside `testlook.FROZEN_GLOBS[3]`,
`scripts/train/microbe_*.py`. That glob captures *any* file whose name begins with `microbe_`, from
any workstream. Adding those two files moved `testlook.scoring_code_sha256()` from the stamped
`20343b04…` to `68bea25f…`, so re-verification of the **spent, unrepeatable** NEON look refused.

The error was not the glob; it was the check. M3 verified against the single glob it had quoted in
prose (`sentinel/models/microbe/*.py`) instead of against `FROZEN_GLOBS` itself. This test removes
the prose from the loop: it asserts non-membership against the **whole** list, programmatically, and
it carries a positive control so that a test which has silently stopped checking anything fails.

Scope: this test reads source and hashes files. It acquires no GPU, opens no label, and touches no
look state.
"""

from __future__ import annotations

import fnmatch
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]

# Every file the round-4 workstream owns. A new round-4 file is added HERE, and this test is what
# says whether it may exist at that path.
ROUND4_FILES = (
    "sentinel/models/microbe_r4/__init__.py",
    "sentinel/models/microbe_r4/viae.py",
    "sentinel/models/microbe_r4/comparators.py",
    "scripts/train/round4/r4a_dev.py",
    "scripts/train/round4/r4a_prep.py",
    "scripts/train/round4/r4a_guard_pin.py",
    "tests/test_microbe_r4_frozen_globs.py",
)

# The stamped NEON scoring-code hash of the spent look `M3/test` (F-1 ruling, 2026-12-15).
STAMPED_NEON_SCORING_SHA256 = "20343b04c74f4d5505e43f753cdba3a73f499aa9cbe3825393de6e11d0e7b7f0"
# The value the 2026-12-15 breach produced. Re-review C6: this is a RECORD OF THE INCIDENT, not a
# detection. A re-breach would not reproduce it -- both scripts' bytes changed when they moved, so a
# simulated re-breach hashes to 1adae1b3..., not to this. The real check is equality to the stamped
# value below; this constant only makes the incident recognisable in the diff if it ever recurs.
BREACH_NEON_SCORING_SHA256 = "68bea25f671ada68d6a16e388c55707113138921233cb8153d3de681da3de11e"


def _glob_sets():
    from sentinel.models.microbe import testlook, testlook_ea

    return {"NEON testlook.FROZEN_GLOBS": tuple(testlook.FROZEN_GLOBS),
            "England testlook_ea.FROZEN_GLOBS": tuple(testlook_ea.FROZEN_GLOBS)}


def test_glob_lists_are_the_expected_size():
    """Guards the guard: if a glob is added, this test's coverage claim must be re-read, not assumed."""
    g = _glob_sets()
    assert len(g["NEON testlook.FROZEN_GLOBS"]) == 7, g["NEON testlook.FROZEN_GLOBS"]
    assert len(g["England testlook_ea.FROZEN_GLOBS"]) == 8, g["England testlook_ea.FROZEN_GLOBS"]


def test_round4_files_exist_where_this_test_says_they_do():
    """A stale path list would make the non-membership test below vacuously true."""
    missing = [f for f in ROUND4_FILES if not (REPO / f).is_file()]
    assert not missing, f"ROUND4_FILES names files that do not exist: {missing}"


@pytest.mark.parametrize("rel", ROUND4_FILES)
def test_round4_file_matches_no_frozen_glob(rel):
    """Every round-4 file, against EVERY glob of BOTH frozen sets, one glob at a time."""
    hits = []
    for label, globs in _glob_sets().items():
        for g in globs:
            if fnmatch.fnmatch(rel, g):
                hits.append(f"{label}: {g}")
    assert not hits, (
        f"{rel} matches a frozen glob {hits}. A file inside a frozen set changes that look's "
        f"scoring_code_sha256() and breaks re-verification of a spent look. Move it to a path no "
        f"glob matches (a subdirectory works: pathlib's single '*' does not cross '/')."
    )


def test_no_round4_file_is_in_the_live_frozen_file_sets():
    """The filesystem view, not just the string view: frozen_files() must contain no round-4 path."""
    from sentinel.models.microbe import testlook, testlook_ea

    for label, files in (("NEON", testlook.frozen_files()), ("England", testlook_ea.frozen_files())):
        bad = [f for f in files if "microbe_r4" in f or "/round4/" in f or "r4a_" in f]
        assert not bad, f"{label} frozen set contains round-4 files: {bad}"


def test_positive_control_a_matching_path_is_caught():
    """If this test suite has stopped detecting anything, this is what fails.

    Two controls. The first is the exact path that caused the incident, checked by the same
    `fnmatch` loop the real test uses. The second builds a throw-away directory tree and runs the
    same glob expansion `frozen_files()` uses against it, so the filesystem path is exercised too.
    """
    planted = "scripts/train/microbe_r4_dev.py"          # the path of the real incident
    hits = [g for globs in _glob_sets().values() for g in globs if fnmatch.fnmatch(planted, g)]
    assert "scripts/train/microbe_*.py" in hits, (
        "the fnmatch control did not fire: this test can no longer detect a file placed inside "
        f"scripts/train/microbe_*.py (hits={hits})"
    )


def test_positive_control_glob_expansion_catches_a_planted_file(tmp_path):
    """Plant a matching file in a temporary tree and confirm the glob expansion finds it.

    Nothing is written inside the repository; `tmp_path` is pytest's per-test directory.
    """
    from sentinel.models.microbe import testlook

    (tmp_path / "scripts" / "train").mkdir(parents=True)
    safe = tmp_path / "scripts" / "train" / "round4"
    safe.mkdir()
    (tmp_path / "scripts" / "train" / "microbe_r4_dev.py").write_text("# planted\n")
    (safe / "r4a_dev.py").write_text("# safe\n")

    found = set()
    for g in testlook.FROZEN_GLOBS:
        found |= {str(f.relative_to(tmp_path)) for f in tmp_path.glob(g) if f.is_file()}

    assert "scripts/train/microbe_r4_dev.py" in found, (
        "glob expansion did not catch the planted file; the non-recursive glob check is not working"
    )
    assert "scripts/train/round4/r4a_dev.py" not in found, (
        "the relocated path was caught, so the subdirectory does not in fact escape the glob"
    )


def test_spent_neon_look_scoring_hash_is_still_the_stamped_value():
    """The whole point: the spent look must hash to its stamped value forever."""
    from sentinel.models.microbe import testlook

    got = testlook.scoring_code_sha256()
    assert got != BREACH_NEON_SCORING_SHA256, (
        "scoring_code_sha256() equals the value produced by the 2026-12-15 breach: a file matching "
        "scripts/train/microbe_*.py has been added again"
    )
    assert got == STAMPED_NEON_SCORING_SHA256, (
        f"NEON scoring_code_sha256() is {got}, not the stamped {STAMPED_NEON_SCORING_SHA256}. "
        "Re-verification of the spent look M3/test refuses while this holds."
    )


def test_neon_frozen_set_equals_the_stamped_manifest_as_a_set():
    """Not only the count: 68 files, the same 68. Counting alone hid this incident twice."""
    from sentinel.models.microbe import testlook

    fz = json.loads((REPO / "docs" / "preregistration" / "FREEZE_microbe.json").read_text())
    stamped = set(fz["scoring_code_files"])
    live = set(testlook.frozen_files())
    assert len(stamped) == 68, f"stamped manifest is {len(stamped)} files, expected 68"
    assert live == stamped, (
        f"frozen set differs from the stamped manifest: "
        f"extra={sorted(live - stamped)}, missing={sorted(stamped - live)}"
    )
    assert testlook.scoring_code_sha256() == fz["scoring_code_sha256"]


def test_england_scoring_hash_is_unchanged():
    """England is held and unread; its scoring hash must not move either."""
    from sentinel.models.microbe import testlook_ea

    assert testlook_ea.scoring_code_sha256() == (
        "6f2c66da393fbad8e8ce8999fa431dbe3dc916ab988a7efeb7b79500a7a5f68b"
    )


# ---------------------------------------------------------------------------------------------------
# Re-review C1: the arm name was the one unguarded axis of the prediction filename, and registering
# R4-A's own 224 rows made "best registered comparator" self-referential. These tests assert, by name,
# the three exclusions that keep a candidate arm and an oracle out of a comparator pool. They are the
# promoted form of the ad-hoc `ORACLE_label_leaking` probe that found the defect.
# ---------------------------------------------------------------------------------------------------

def _dev_module():
    import importlib.util

    spec = importlib.util.spec_from_file_location("r4a_dev", REPO / "scripts/train/round4/r4a_dev.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_score_refuses_an_arm_outside_the_registry(tmp_path):
    """Positive control for the C1 fix: a planted unknown arm must make score() refuse, not register.

    Nothing real is touched: one genuine fold file is copied into `tmp_path` under a forged arm name and
    the module's OUT is redirected there.
    """
    import numpy as np
    import pytest as _pytest
    from sentinel.models.microbe_r4.viae import ALL_ARMS

    src = sorted((Path("/shared/data03/bcheng/microbe_r4/dev")).glob("lodo__viae__seed0__fold*.npz"))
    if not src:
        _pytest.skip("no fitted folds on disk to copy")
    m = _dev_module()
    forged = "oracle_label_leaking"
    assert forged not in ALL_ARMS
    np.savez(tmp_path / f"lodo__{forged}__seed0__fold00.npz", **dict(np.load(src[0], allow_pickle=True)))
    m.OUT = tmp_path

    class _Args:
        score = True
        log_registry = False

    with _pytest.raises(SystemExit) as e:
        m.score(_Args())
    assert forged in str(e.value), str(e.value)
    assert not (tmp_path / "scores.json").exists(), "a refused run must write no scores file"


def test_known_arms_are_still_scorable(tmp_path):
    """The refusal must not be so broad that it blocks the real arms."""
    import numpy as np
    import pytest as _pytest

    src = sorted((Path("/shared/data03/bcheng/microbe_r4/dev")).glob("lodo__viae__seed0__fold*.npz"))
    if not src:
        _pytest.skip("no fitted folds on disk to copy")
    m = _dev_module()
    np.savez(tmp_path / "lodo__viae__seed0__fold00.npz", **dict(np.load(src[0], allow_pickle=True)))
    m.OUT = tmp_path

    class _Args:
        score = True
        log_registry = False

    assert m.score(_Args()) == 0
    assert (tmp_path / "scores.json").exists()


def test_round4_arms_are_excluded_from_the_comparator_pool_by_name():
    """A candidate arm may never be returned as a comparator — asserted by name, not by a key mismatch."""
    from sentinel.models.microbe_r4 import comparators as C
    from sentinel.models.microbe_r4.viae import ALL_ARMS

    for arm in ALL_ARMS:
        row = {"workstream": "M3-microbe", "metric": "r2", "target": "log_doc", "model": arm,
               "experiment": "microbe_round4/r4a_dev", "value": 9.9, "id": "x"}
        assert not C.eligible(row, named_only=False), f"{arm} was accepted as a comparator"
        assert arm not in C.NAMED_COMPARATORS


def test_oracle_is_excluded_by_name_and_by_experiment():
    """Belt and braces: the oracle is refused on its experiment AND on its arm-name prefix."""
    from sentinel.models.microbe_r4 import comparators as C

    by_exp = {"workstream": "M3-microbe", "metric": "r2", "target": "log_doc",
              "model": "Ridge[genus-CLR]", "experiment": C.ORACLE_EXPERIMENT, "value": 9.9, "id": "x"}
    by_name = {"workstream": "M3-microbe", "metric": "r2", "target": "log_doc",
               "model": C.ORACLE_ARM_PREFIX + "ridge", "experiment": "microbe_phase1_cv",
               "value": 9.9, "id": "x"}
    assert C.is_oracle(C.ORACLE_EXPERIMENT, "")
    assert C.is_oracle("", C.ORACLE_ARM_PREFIX + "ridge")
    assert not C.eligible(by_exp, named_only=False), "oracle row accepted via its experiment"
    assert not C.eligible(by_name, named_only=False), "oracle row accepted via its arm name"
    assert C.ORACLE_DIR != Path("/shared/data03/bcheng/microbe_r4/dev")
    assert "oracle" not in str(_dev_module().OUT), "the fitting output dir must not be the oracle dir"


def test_no_oracle_row_or_file_exists_yet():
    """The oracle may not run until its guard is built, pinned and reviewed (lead ruling).

    **This test's first version was itself the pattern it exists to catch.** It asked
    ``C.ORACLE_EXPERIMENT in line`` — a substring match standing in for a lookup — and so failed the moment
    the guard-pin row `9d400f20d014` recorded the oracle namespace as *configuration data*. The row's own
    experiment is `microbe_round4/guard_pin`; it merely names the oracle experiment in its `allow_lists`
    block, which is exactly what a pin should do. Mentioning a name is not being that thing. The check is
    now a field lookup on the parsed row.
    """
    import json as _json

    from sentinel.models.microbe_r4 import comparators as C

    reg = REPO / "results" / "registry.jsonl"
    offenders = []
    with open(reg) as fh:
        for line in fh:
            if C.ORACLE_EXPERIMENT not in line:       # cheap prefilter only; never the decision
                continue
            row = _json.loads(line)
            if row.get("experiment") == C.ORACLE_EXPERIMENT:
                offenders.append(row["id"])
            elif C.is_oracle("", str(row.get("model", ""))):
                offenders.append(row["id"])
    assert not offenders, f"oracle rows exist: {offenders}"
    assert not C.ORACLE_DIR.exists(), f"{C.ORACLE_DIR} exists but the oracle guard has not been reviewed"


def test_round4_row_counts_are_measured_by_field_not_substring():
    """Counting `microbe_round4/r4a_dev` by substring gives 225; by field lookup it gives 224.

    The extra line is the guard-pin row, which lists `r4a_dev` in `CANDIDATE_EXPERIMENTS`. Any count this
    workstream reports is a field lookup, so a pin that names an experiment cannot inflate it.
    """
    import json as _json

    reg = REPO / "results" / "registry.jsonl"
    by_field = 0
    with open(reg) as fh:
        for line in fh:
            if '"microbe_round4/r4a_dev"' not in line:
                continue
            if _json.loads(line).get("experiment") == "microbe_round4/r4a_dev":
                by_field += 1
    assert by_field == 224, f"expected 224 r4a_dev rows by field lookup, got {by_field}"


def test_round4_arms_cannot_reach_the_freeze_candidate_parity_list():
    """Make the `registry_table()` barrier a decision, not a field-name accident (re-review C1).

    `registry_table()` drops all 224 round-4 rows because it requires `config["model"]` while `score()`
    writes `config["arm"]`. That barrier holds only until someone renames the key. The declared barrier is
    `PARITY`, and this test asserts that one by name so the exclusion survives such a rename.
    """
    import importlib.util

    from sentinel.models.microbe_r4.viae import ALL_ARMS

    spec = importlib.util.spec_from_file_location(
        "mfc", REPO / "scripts" / "eval" / "microbe_freeze_candidate_v2.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    parity = set(mod.PARITY)
    assert not (parity & set(ALL_ARMS)), f"round-4 arms reached PARITY: {parity & set(ALL_ARMS)}"
    from sentinel.models.microbe_r4 import comparators as C
    assert C.ORACLE_ARM_PREFIX not in " ".join(parity)
