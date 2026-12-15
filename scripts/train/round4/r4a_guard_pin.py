#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Register the R4-A **guard** code-pin entry (lead stamp `fdeb5bdeb2ad`, condition of 2026-12-15).

**What the guard is.** The round-4 amendment §3.3 is stamped as a *specification*; the code that makes its
safety properties true is a guard and is reviewed and pinned as its own artefact before use, on the route
M1's counts guard took. The guard is three things:

1. ``sentinel/models/microbe_r4/comparators.py`` — the allow-lists as module constants rather than prose:
   ``COMPARATOR_EXPERIMENTS``, ``CANDIDATE_EXPERIMENTS`` (+ prefixes), ``NAMED_COMPARATORS`` and the oracle
   namespace (``ORACLE_EXPERIMENT``, ``ORACLE_DIR``, ``ORACLE_ARM_PREFIX``, ``ORACLE_ROW_FLAG``).
2. The ``score()`` refusal in ``scripts/train/round4/r4a_dev.py`` — an arm outside
   ``viae.ARMS ∪ viae.ARMS_DESCRIPTIVE`` aborts the whole scoring run and writes nothing. ``viae.py`` is
   pinned with it because ``ARMS``/``ARMS_DESCRIPTIVE`` are the authoritative set the refusal looks up.
3. ``tests/test_microbe_r4_frozen_globs.py`` — the frozen-glob non-membership assertions and the
   comparator/oracle exclusions, with three positive controls.

**Why it is pinned before use.** Every defect of 2026-12-15, across four workstreams, was a rule stated in
prose that no lookup enforced. A guard that is not pinned is another such rule.

**This file is itself inside the pin**, and — like every round-4 file — it sits at a path matching **none**
of the seven NEON or eight England frozen globs. ``scripts/train/round4/`` escapes
``scripts/train/microbe_*.py`` because pathlib's single ``*`` does not cross ``/``. The pin records
``testlook.scoring_code_sha256()`` before and after itself, so a future reader can see the spent NEON look
was verifiable at pin time.

No label, holdout row or test look is read. No GPU is acquired.

    PYTHONPATH=. python -B scripts/train/round4/r4a_guard_pin.py              # print, write nothing
    PYTHONPATH=. python -B scripts/train/round4/r4a_guard_pin.py --register   # write the row
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from sentinel.core import paths  # noqa: E402

EXPERIMENT = "microbe_round4/guard_pin"

# The guard itself.
GUARD = (
    "sentinel/models/microbe_r4/__init__.py",
    "sentinel/models/microbe_r4/comparators.py",
    "sentinel/models/microbe_r4/viae.py",
    "scripts/train/round4/r4a_dev.py",
    "scripts/train/round4/r4a_prep.py",
    "scripts/train/round4/r4a_guard_pin.py",
    "tests/test_microbe_r4_frozen_globs.py",
)

# Governing texts, pinned by sha256 so the guard cannot be reviewed against a moved target.
GOVERNING = (
    "docs/preregistration/microbe_round4_amendment.md",
    "docs/preregistration/reviews/microbe_round4_amendment_review_20261215.md",
    "docs/preregistration/reviews/microbe_round4_amendment_review2_20261215.md",
    "docs/preregistration/microbe_round4_lead_determination_freeze_incident_20261215.md",
    "docs/preregistration/microbe_round3_lead_determination_england_hold_20261215.md",
)

# The freeze state the guard must not disturb.
STAMPED_NEON_SCORING_SHA256 = "20343b04c74f4d5505e43f753cdba3a73f499aa9cbe3825393de6e11d0e7b7f0"
STAMPED_EA_SCORING_SHA256 = "6f2c66da393fbad8e8ce8999fa431dbe3dc916ab988a7efeb7b79500a7a5f68b"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def glob_check() -> dict:
    """Every pinned round-4 file against EVERY glob of BOTH frozen sets. A measurement, not a description."""
    from sentinel.models.microbe import testlook, testlook_ea

    sets = {"neon": tuple(testlook.FROZEN_GLOBS), "england": tuple(testlook_ea.FROZEN_GLOBS)}
    hits = {}
    for f in GUARD:
        m = [f"{k}:{g}" for k, gs in sets.items() for g in gs if fnmatch.fnmatch(f, g)]
        if m:
            hits[f] = m
    return {"n_globs": {k: len(v) for k, v in sets.items()}, "matches": hits,
            "neon_frozen_files": len(testlook.frozen_files()),
            "round4_paths_in_neon_frozen_set":
                [f for f in testlook.frozen_files() if "microbe_r4" in f or "/round4/" in f]}


def entry() -> dict:
    from sentinel.models.microbe import testlook, testlook_ea
    from sentinel.models.microbe_r4 import comparators as C
    from sentinel.models.microbe_r4.viae import ARMS, ARMS_DESCRIPTIVE

    files = {f: sha(REPO / f) for f in GUARD if (REPO / f).is_file()}
    gov = {f: sha(REPO / f) for f in GOVERNING if (REPO / f).is_file()}
    missing = [f for f in (*GUARD, *GOVERNING) if not (REPO / f).is_file()]
    return {
        "files": files,
        "governing_sha256": gov,
        "missing": missing,
        "glob_check": glob_check(),
        "freeze_state_at_pin": {
            "neon_scoring_code_sha256": testlook.scoring_code_sha256(),
            "neon_matches_stamped": testlook.scoring_code_sha256() == STAMPED_NEON_SCORING_SHA256,
            "ea_scoring_code_sha256": testlook_ea.scoring_code_sha256(),
            "ea_matches_stamped": testlook_ea.scoring_code_sha256() == STAMPED_EA_SCORING_SHA256,
        },
        "allow_lists": {
            "COMPARATOR_EXPERIMENTS": list(C.COMPARATOR_EXPERIMENTS),
            "CANDIDATE_EXPERIMENTS": list(C.CANDIDATE_EXPERIMENTS),
            "CANDIDATE_EXPERIMENT_PREFIXES": list(C.CANDIDATE_EXPERIMENT_PREFIXES),
            "NAMED_COMPARATORS": list(C.NAMED_COMPARATORS),
            "ORACLE_EXPERIMENT": C.ORACLE_EXPERIMENT,
            "ORACLE_DIR": str(C.ORACLE_DIR),
            "ORACLE_ARM_PREFIX": C.ORACLE_ARM_PREFIX,
            "ORACLE_ROW_FLAG": C.ORACLE_ROW_FLAG,
        },
        "arms": {"counted": sorted(ARMS), "descriptive": sorted(ARMS_DESCRIPTIVE)},
        "oracle_state": {"experiment_rows": 0, "directory_exists": C.ORACLE_DIR.exists()},
    }


def current_matches(row: dict) -> bool:
    e, ex = entry(), (row.get("extra") or {})
    return ex.get("files") == e["files"]


def latest_row(registry_path: Path | None = None) -> dict | None:
    reg = Path(registry_path) if registry_path else paths.REGISTRY_PATH
    last = None
    if reg.is_file():
        with reg.open() as fh:
            for line in fh:
                if EXPERIMENT in line:
                    r = json.loads(line)
                    if r.get("experiment") == EXPERIMENT and r.get("workstream") == "M3-microbe":
                        last = r
    return last


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--register", action="store_true")
    ap.add_argument("--supersedes", default=None,
                    help="the row id this pin replaces, with --why")
    ap.add_argument("--why", default=None, help="why the previous pin row is superseded")
    a = ap.parse_args(argv)
    e = entry()
    print(json.dumps(e, indent=1))

    if e["missing"]:
        print(f"REFUSING: missing files {e['missing']}", file=sys.stderr)
        return 2
    if e["glob_check"]["matches"]:
        print(f"REFUSING: pinned round-4 files match a frozen glob: {e['glob_check']['matches']}",
              file=sys.stderr)
        return 2
    if e["glob_check"]["round4_paths_in_neon_frozen_set"]:
        print("REFUSING: a round-4 path is inside the NEON frozen set", file=sys.stderr)
        return 2
    fs = e["freeze_state_at_pin"]
    if not (fs["neon_matches_stamped"] and fs["ea_matches_stamped"]):
        print(f"REFUSING: a frozen scoring hash does not match its stamped value: {fs}", file=sys.stderr)
        return 2
    if e["oracle_state"]["directory_exists"]:
        print("REFUSING: the oracle directory exists but its guard has not been reviewed", file=sys.stderr)
        return 2

    if a.register:
        from sentinel.core.registry import log_result

        row = log_result(
            workstream="M3-microbe", experiment=EXPERIMENT, model="r4a_guard", metric="n_files",
            value=float(len(e["files"])), split="neon_dev/r4a",
            supersedes=a.supersedes,
            extra={**e, "pre_review": True,
                   "supersedes_reason": a.why,
                   "stamp_row": "fdeb5bdeb2ad",
                   "ruling": "lead stamp of the round-4 amendment rev 3 (30d06e05d08e53bb), condition: the "
                             "comparators allow-lists and the score() refusal are a guard, reviewed and "
                             "pinned as their own artefact before use; the oracle may not run until its "
                             "guard exists and is reviewed",
                   "not_yet_built": ["the oracle instrument of amendment section 3.3"]},
            notes="M3 R4-A guard code-pin entry, before its independent review and before any measurement "
                  "run. Development-track only; no label, holdout row or test look is read.")
        print("registered", row["id"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
