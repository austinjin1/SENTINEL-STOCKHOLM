#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Binding row for the v1 candidate regenerated BEFORE any claim, to seal and score the per-seed rule (R-5; protocol
§1 H1; §15.1(iii)), after the lead chose option B (HOLD) at the pre-flight of 2026-12-08. Written from this file, never
from stdin (A7).

**What it binds.** The current v1 selection row ``cd8afa764afb`` to the regenerated candidate and its scoring-code
sha256. It supersedes ``84843641c426``, which binds candidate ``cc2d1376…``, whose FREEZE (``1aa51a15…``, commit
``c0606d7``) is superseded unused: ``docs/preregistration/orbit_round3_deviations_01.md``.

**Refusals.** It writes nothing unless all of these hold:
- the candidate on disk has the sha passed on the command line;
- the code hashes to the candidate's ``scoring_code_sha256``, and the frozen-file list matches;
- the selection row exists, is current and is not superseded;
- the old binding row exists;
- no look experiment has a row.

    python -B scripts/adhoc/orbit/orbit_r3_governance_rows_v3.py --candidate-sha <sha256> [--dry]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from sentinel.core import paths  # noqa: E402
from sentinel.core.registry import log_result, read_registry  # noqa: E402
from sentinel.core.runlog import TrainingRun  # noqa: E402
from sentinel.models.orbit import guard  # noqa: E402

SELECTION_ROW = "cd8afa764afb"
OLD_BINDING = "84843641c426"
FAILED_CANDIDATE = "cc2d1376c8599c0a471ce4ffb319a0b4de1a1fb80a87198e697002b409bac903"   # superseded unused
SUPERSEDED_FREEZE = "1aa51a15cc5093bf0b69f99eec8cbd66f3059ed810d5af633cda99cdeeea7a41"
DEVIATIONS = "docs/preregistration/orbit_round3_deviations_01.md"
E1_CORRECTION = "docs/plans/round3/LEAD_RULINGS_ROUND3_20261207_part2_E1_correction.md"
E1_CORRECTION_SHA = "0363bf27ca01e5563d245b640dee2460833b11637d650387426b1a35dccb6853"
CITED = ("docs/plans/round3/LEAD_RULINGS_ROUND3_20261207.md", "docs/plans/round3/LEAD_RULINGS_ROUND3_20261207_part2.md",
         E1_CORRECTION, "docs/preregistration/orbit_arch_v2_lead_rulings_03.md",
         "docs/preregistration/reviews/orbit_v1_rereview_20261207.md",
         "docs/preregistration/reviews/orbit_v1_focused_rereview_20261208.md",
         "docs/plans/round3/LEAD_RULINGS_ROUND3_20261207_part2_E1_correction_addendum_01.md", DEVIATIONS)
P1_EXPERIMENT = "orbit_round3/crossrole_v1cells"
TOPUP_EXPERIMENT = "orbit_round3/lake_cache_topup"


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate-sha", required=True, help="sha256 of docs/preregistration/orbit_freeze_candidate.json")
    ap.add_argument("--dry", action="store_true", help="print the row, write nothing")
    a = ap.parse_args()
    cand_path = guard.CANDIDATE_FILE
    cand_sha = sha(cand_path)
    if cand_sha != a.candidate_sha:
        raise SystemExit(f"candidate on disk is {cand_sha}, not {a.candidate_sha}: refusing")
    if cand_sha == FAILED_CANDIDATE:
        raise SystemExit("the candidate on disk is the superseded one: regenerate first")
    for exp in ("orbit_TEST_dev_v5", "orbit_TEST_dev_v5_trackU"):
        if any(r.get("experiment") == exp for r in read_registry()):
            raise SystemExit(f"{exp} has registry rows: a look was claimed; this binding cannot be written")
    cand = json.loads(cand_path.read_text())
    code_sha = guard.scoring_code_sha256()
    if cand["scoring_code_sha256"] != code_sha:
        raise SystemExit(f"code on disk hashes to {code_sha}, candidate says {cand['scoring_code_sha256']}: refusing")
    if cand["frozen_files"] != guard.frozen_files():
        raise SystemExit("frozen-file list on disk differs from the candidate's: refusing")
    if sha(paths.REPO_ROOT / E1_CORRECTION) != E1_CORRECTION_SHA:
        raise SystemExit("the E1 correction ruling file changed: refusing")
    rows = read_registry()
    sel = [r for r in rows if r.get("id") == SELECTION_ROW]
    if len(sel) != 1 or sel[0].get("experiment") != "orbit_arch_v2/v1_selection":
        raise SystemExit(f"selection row {SELECTION_ROW} missing or in the wrong experiment")
    if [r["id"] for r in rows if r.get("supersedes") == SELECTION_ROW]:
        raise SystemExit(f"selection row {SELECTION_ROW} is superseded: refusing")
    if not [r for r in rows if r.get("id") == OLD_BINDING]:
        raise SystemExit(f"old binding row {OLD_BINDING} not found")
    p1 = [r for r in rows if r.get("experiment") == P1_EXPERIMENT]
    top = [r for r in rows if r.get("experiment") == TOPUP_EXPERIMENT]
    if not p1 or not top:
        raise SystemExit("the P-1 count row and the lake-cache top-up row must exist first")
    binding = dict(
        workstream="M2-orbit", experiment="orbit_arch_v2/selection_candidate_binding", model=sel[0]["model"],
        metric="candidate_bound", value=1.0, split="record", supersedes=OLD_BINDING,
        notes=("Binds the current v1 selection row to the candidate regenerated BEFORE any claim so that the look "
               "seals and scores the per-seed rule (R-5; protocol section 1 H1; RESEARCH_PLAN 15.1(iii)), which the "
               "frozen scorer could not evaluate (pre-flight 2026-12-08; lead option B, HOLD). Supersedes "
               "84843641c426 (candidate cc2d1376...); FREEZE 1aa51a15... (commit c0606d7) is superseded unused, "
               f"no look claimed: {DEVIATIONS}. E1 as corrected ({E1_CORRECTION}, sha256 {E1_CORRECTION_SHA}) and its "
               "addendum 01 apply. No number, selection, cost or interval changes; validation: ssl3 vs MDN_B -3.957 "
               "[-8.944, 0.942], all_seeds_better False (903323f1393c). A focused re-review is commissioned by the "
               "lead; no current FREEZE exists."),
        extra={"selection_row": SELECTION_ROW, "candidate_sha256": cand_sha, "candidate_created": cand["created"],
               "scoring_code_sha256": code_sha, "n_frozen_files": len(cand["frozen_files"]),
               "superseded_binding_row": OLD_BINDING, "superseded_candidate_sha256": FAILED_CANDIDATE,
               "superseded_freeze_sha256": SUPERSEDED_FREEZE, "superseded_freeze_commit": "c0606d7",
               "deviations_file": DEVIATIONS, "per_seed_rule": "R-5; protocol §1 H1; RESEARCH_PLAN §15.1(iii)",
               "e1_rule_file": E1_CORRECTION, "e1_rule_sha256": E1_CORRECTION_SHA,
               "cited_sha256": {p: sha(paths.REPO_ROOT / p) for p in CITED},
               "p1_row": p1[-1]["id"], "p1_total_rows_with_twin": p1[-1]["value"],
               "lake_cache_topup_row": top[-1]["id"],
               "new_data_pins": {k: cand["data_pins"][k] for k in ("lake_cache", "hydrolakes_manifest")},
               "environment_distributions": {d: v["version"] for d, v in cand["environment"]["distributions"].items()},
               "dryrun_dir": cand.get("dryrun_dir"), "freeze_sha256": None,
               "freeze_note": "the third element of the triple is recorded when the lead writes FREEZE_orbit.json",
               "section_15_1_met": False, "written_by": "M2 engineer"})
    if a.dry:
        print(json.dumps(binding, indent=1, default=str))
        return 0
    with TrainingRun("M2-orbit", "orbit_arch_v2/governance_rows_r3_v3",
                     config={"candidate_sha256": cand_sha, "scoring_code_sha256": code_sha},
                     plan_ref="orbit_v1_rereview_20261207.md §4; E1 correction 0363bf27") as run:
        b = log_result(**binding)
        run.metric("rows_written", 1)
        run.note(f"binding {b['id']}")
    print(json.dumps({"binding_row": b["id"], "candidate_sha256": cand_sha, "scoring_code_sha256": code_sha}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
