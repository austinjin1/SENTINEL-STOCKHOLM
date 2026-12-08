#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Two governance rows for the SENTINEL-Orbit v1 freeze path (lead ruling round 3 part 2, E2, 2026-12-07). Written
from this file, never from stdin (A7).

1. **Binding row** (``orbit_arch_v2/selection_candidate_binding``). It binds the current v1 selection row to the
   regenerated freeze candidate and that candidate's scoring-code sha256.
   - It supersedes ``3c3cbefee051``, which is stale: it names candidate ``bd0dcacc…``, replaced first by the unbound
     ``5a900f3e…`` (W8) and then by this regeneration.
   - It refuses to write unless all of these hold: the candidate on disk has the sha passed on the command line; the
     code on disk hashes to the candidate's ``scoring_code_sha256``; the frozen-file list matches; and the selection
     row exists, is in ``orbit_arch_v2/v1_selection`` and is not superseded.
2. **Dry-run index row** (``orbit_arch_v2/dryrun_index``). It names the three row sets of ``orbit_dryrun_dev_v5``,
   none of which carries ``supersedes``. For each set it gives the label, selection, scorer sha, row count, first and
   last row ids and timestamps. It also states which set is nearest to the current code. No row is edited.

    python -B scripts/adhoc/orbit/orbit_r3_governance_rows.py --candidate-sha <sha256> [--dry]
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
STALE_BINDING = "3c3cbefee051"
STALE_CANDIDATES = {"bd0dcacc6b77842c10c435e5a7533fd27f5a3646990bef8305ea0ce9e7946961": "bound by 3c3cbefee051 "
                    "(2026-11-14T02:22:20); replaced at 03:37 by the R-07/R-08/B-02 regeneration",
                    "5a900f3efcdee3ca42056a28cfe267b9bd7e5dd39a6fbe1dfdebb7833361a6d8": "on disk 2026-11-14T03:37:17 "
                    "to 2026-12-07, bound by no row (review W8); replaced by the E1/E2 regeneration"}
RULINGS = ("docs/plans/round3/LEAD_RULINGS_ROUND3_20261207.md", "docs/plans/round3/LEAD_RULINGS_ROUND3_20261207_part2.md",
           "docs/preregistration/orbit_arch_v2_lead_rulings_03.md")


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def dryrun_sets(rows: list[dict]) -> list[dict]:
    sets: dict[tuple, dict] = {}
    for r in rows:
        if r.get("experiment") != "orbit_dryrun_dev_v5":
            continue
        c = r.get("code") or {}
        key = (c.get("script_sha256"), (r.get("extra") or {}).get("freeze_sha256"), r["timestamp"][:10])
        s = sets.setdefault(key, {"scorer_script_sha256": c.get("script_sha256"),
                                  "label": (r.get("extra") or {}).get("freeze_sha256"), "n_rows": 0,
                                  "first_row": r["id"], "first_timestamp": r["timestamp"],
                                  "git_commit": c.get("git_commit"), "package_hash": c.get("package_hash"),
                                  "argv": c.get("argv")})
        s["n_rows"] += 1
        s["last_row"], s["last_timestamp"] = r["id"], r["timestamp"]
        s["n_with_supersedes"] = s.get("n_with_supersedes", 0) + (r.get("supersedes") is not None)
    out = sorted(sets.values(), key=lambda s: s["first_timestamp"])
    for s in out:
        argv = s.pop("argv") or []
        s["satwq"] = [x for x in argv if x.startswith("satwq_")]
        s["selection"] = s["satwq"][0].rsplit("_s", 1)[0] if s["satwq"] else None
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate-sha", required=True, help="sha256 of docs/preregistration/orbit_freeze_candidate.json")
    ap.add_argument("--dry", action="store_true", help="print the rows, write nothing")
    a = ap.parse_args()
    cand_path = guard.CANDIDATE_FILE
    cand_sha = sha(cand_path)
    if cand_sha != a.candidate_sha:
        raise SystemExit(f"candidate on disk is {cand_sha}, not {a.candidate_sha}: refusing")
    cand = json.loads(cand_path.read_text())
    code_sha = guard.scoring_code_sha256()
    if cand["scoring_code_sha256"] != code_sha:
        raise SystemExit(f"code on disk hashes to {code_sha}, candidate says {cand['scoring_code_sha256']}: refusing")
    if cand["frozen_files"] != guard.frozen_files():
        raise SystemExit("frozen-file list on disk differs from the candidate's: refusing")
    rows = read_registry()
    sel = [r for r in rows if r.get("id") == SELECTION_ROW]
    if len(sel) != 1 or sel[0].get("experiment") != "orbit_arch_v2/v1_selection":
        raise SystemExit(f"selection row {SELECTION_ROW} missing or in the wrong experiment")
    if [r["id"] for r in rows if r.get("supersedes") == SELECTION_ROW]:
        raise SystemExit(f"selection row {SELECTION_ROW} is superseded: refusing")
    if not [r for r in rows if r.get("id") == STALE_BINDING]:
        raise SystemExit(f"stale binding row {STALE_BINDING} not found")
    ds = dryrun_sets(rows)
    if len(ds) != 3:
        raise SystemExit(f"expected three dry-run row sets, found {len(ds)}: refusing")
    rulings = {p: sha(paths.REPO_ROOT / p) for p in RULINGS}
    binding = dict(
        workstream="M2-orbit", experiment="orbit_arch_v2/selection_candidate_binding", model=sel[0]["model"],
        metric="candidate_bound", value=1.0, split="record", supersedes=STALE_BINDING,
        notes=("Binds the current v1 selection row to the freeze candidate regenerated under lead ruling round 3 part 2 "
               "E1 (no metric row for a skipped cell; one n_skipped_cells row per scoring run) and E2 option (i) (the "
               "look's full runtime import closure added to the frozen set). Supersedes 3c3cbefee051, which is stale: "
               "it names candidate bd0dcacc..., and the intermediate candidate 5a900f3e... was bound by no row (W8). "
               "No number, selection, cost or interval changes. section 15.1 remains unmet by either configuration. "
               "The independent re-review of this candidate is commissioned by the lead; no FREEZE exists."),
        extra={"selection_row": SELECTION_ROW, "candidate_sha256": cand_sha, "candidate_created": cand["created"],
               "scoring_code_sha256": code_sha, "n_frozen_files": len(cand["frozen_files"]),
               "look_closure_added": list(guard.LOOK_CLOSURE), "stale_binding_row": STALE_BINDING,
               "stale_candidates": STALE_CANDIDATES, "rulings_sha256": rulings,
               "dryrun_dir": cand.get("dryrun_dir"), "freeze_sha256": None,
               "freeze_note": "the third element of the triple is recorded when the lead writes FREEZE_orbit.json",
               "section_15_1_met": False, "written_by": "M2 engineer"})
    index = dict(
        workstream="M2-orbit", experiment="orbit_arch_v2/dryrun_index", model="orbit_test.py --dry-run-dev",
        metric="n_dryrun_sets", value=float(len(ds)), split="valxval_lake@dev_v5", n=sum(s["n_rows"] for s in ds),
        notes=("Index of the three row sets of orbit_dryrun_dev_v5, none of which carries supersedes (review W8). "
               "Set 1 is the incumbent satwq_v5_noaug (selection superseded by cd8afa764afb). Set 2 is ssl3 under the "
               "pre-B-01 scorer. Set 3 is ssl3 under the R-07/R-08/B-02 scorer. No dry run has run under the E1/E2 "
               "code: E1 changes only how skips are registered and E2 only the frozen set, so set 3 is the nearest. "
               "Development rows, not claims. No row is edited."),
        extra={"sets": ds, "nearest_to_current_code": 3, "current_candidate_sha256": cand_sha,
               "current_scoring_code_sha256": code_sha, "written_by": "M2 engineer"})
    if a.dry:
        print(json.dumps({"binding": binding, "index": index}, indent=1, default=str))
        return 0
    with TrainingRun("M2-orbit", "orbit_arch_v2/governance_rows_r3",
                     config={"candidate_sha256": cand_sha, "scoring_code_sha256": code_sha},
                     plan_ref="LEAD_RULINGS_ROUND3_20261207_part2.md E1/E2") as run:
        b = log_result(**binding)
        i = log_result(**index)
        run.metric("rows_written", 2)
        run.note(f"binding {b['id']} index {i['id']}")
    print(json.dumps({"binding_row": b["id"], "index_row": i["id"], "candidate_sha256": cand_sha,
                      "scoring_code_sha256": code_sha}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
