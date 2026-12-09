#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Register the sha256 of the Atlas §2.3 selection / K2 script after the independent reviewer has checked it and
before it reads any validation number (lead ruling O23, rulings 05 row 16fcea711795; O24-O26, rulings 06 row
e6d6953279ed). ``scripts/adhoc/orbit/orbit_r3_atlas_selection.py`` refuses to run unless a row of
``orbit_round3/atlas_selection_pin`` carries its exact sha256.

The pin row records the sha256 of every file the script imports (its static import closure, ``codepin.pin_map``;
review R-2), which the script checks before it reads anything. Refuses when the review file does not exist, or when a
row of ``orbit_round3/atlas_selection`` already exists: once a run exists, a re-pin needs a lead note (review R-3),
given with ``--lead-note``; the note's sha256 and the existing run rows are then recorded in the new pin.

    python -B scripts/adhoc/orbit/orbit_r3_atlas_selection_pin.py --review <reviewer's check> [--lead-note <note>] [--dry-run]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from sentinel.core.registry import log_result, read_registry  # noqa: E402
from sentinel.core.runlog import TrainingRun  # noqa: E402

SCRIPT = "scripts/adhoc/orbit/orbit_r3_atlas_selection.py"
TESTS = ("tests/test_orbit_r3_atlas_selection.py",)
EXPERIMENT = "orbit_round3/atlas_selection_pin"
RUN_EXPERIMENT = "orbit_round3/atlas_selection"
RULINGS = ("docs/preregistration/orbit_round3_lead_rulings_05.md", "docs/preregistration/orbit_round3_lead_rulings_06.md",
           "docs/preregistration/orbit_units_py_provenance_note_20261208.md")


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--review", required=True)
    ap.add_argument("--lead-note", default=None, help="the lead note that allows a re-pin after a run (review R-3)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    review = Path(a.review)
    if not review.is_file():
        raise SystemExit(f"--review {review} does not exist")
    reg = read_registry()
    ran = [r["id"] for r in reg if r.get("experiment") == RUN_EXPERIMENT]
    note = Path(a.lead_note) if a.lead_note else None
    if ran and note is None:
        raise SystemExit(f"{RUN_EXPERIMENT} already has rows {ran[:3]}: the pin must precede any run (a re-pin needs a "
                         "lead note, --lead-note)")
    if note is not None and not note.is_file():
        raise SystemExit(f"--lead-note {note} does not exist")
    from sentinel.models.orbit_v3 import codepin as CP

    code = CP.pin_map((SCRIPT,))            # review R-2: the script's whole static import closure, by sha256
    if code.get(SCRIPT) != sha(REPO / SCRIPT):
        raise SystemExit("the code map does not contain the script itself")
    rec = {"sha256": sha(REPO / SCRIPT), "path": SCRIPT, "tests_sha256": {t: sha(REPO / t) for t in TESTS},
           "review": str(review), "review_sha256": sha(review), "code_sha256": code, "n_code_files": len(code),
           "units_py_sha256": code.get("sentinel/models/orbit_v2/units.py"),
           "rulings": {r: sha(REPO / r) for r in RULINGS},
           "rulings_rows": ["16fcea711795", "e6d6953279ed", "64d95f656935"],
           "lead_note": None if note is None else {"path": str(note), "sha256": sha(note)},
           "run_rows_before_this_pin": ran}
    prev = [r["id"] for r in reg if r.get("experiment") == EXPERIMENT]
    print(json.dumps({**{k: v for k, v in rec.items() if k != "code_sha256"}, "previous_pins": prev}, indent=1))
    for k in sorted(code):
        print(f"  code {code[k][:16]}  {k}")
    if a.dry_run:
        return 0
    with TrainingRun("M2-orbit", EXPERIMENT, config={"script": SCRIPT},
                     plan_ref="orbit_round3_lead_rulings_05.md O23; orbit_round3_lead_rulings_06.md O24-O26") as run:
        r = log_result(workstream="M2-orbit", experiment=EXPERIMENT, model="orbit_r3_atlas_selection",
                       metric="script_sha256_pinned", value=1.0, n=1, split="pre-run pin (O23)",
                       supersedes=prev[-1] if prev else None,
                       notes="O23: sha256 of the Atlas §2.3 selection / K2 script after the reviewer's check and "
                             "before it reads any validation number; the script refuses to run without this row.",
                       extra=rec)
        run.metric("pinned", 1.0)
        print(json.dumps({"pin_row": r["id"], "sha256": rec["sha256"], "timestamp": r["timestamp"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
