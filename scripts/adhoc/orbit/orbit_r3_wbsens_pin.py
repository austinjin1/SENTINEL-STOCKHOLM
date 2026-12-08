#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Register the sha256 of the post-look water-body sensitivity script BEFORE any v1 look is claimed (lead ruling O19,
row f81c867a13b3). ``scripts/adhoc/orbit/orbit_wb_sensitivity.py`` refuses to run on a real look unless a row of
``orbit_round3/wb_sensitivity_pin`` with its exact sha256 is older than the look's ``look_claimed`` row.

Refuses when: either v1 look already has a registry row or a claim marker; the frozen file set or its code hash differs
from the candidate's (the script must sit outside the frozen globs); or the candidate is not ``3a7eab0b…``.

    python -B scripts/adhoc/orbit/orbit_r3_wbsens_pin.py [--dry-run]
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
from sentinel.models.orbit import guard  # noqa: E402
from sentinel.models.orbit import testlook as TL  # noqa: E402

SCRIPT = "scripts/adhoc/orbit/orbit_wb_sensitivity.py"
TESTS = ("tests/test_orbit_wb_sensitivity.py", "tests/test_orbit_perseed.py")
EXPERIMENT = "orbit_round3/wb_sensitivity_pin"
CANDIDATE_SHA = "3a7eab0b305fe2d42c278040c030c021458d05d38abaa25af7a3b80fa0244745"
RULINGS = "docs/preregistration/orbit_round3_lead_rulings_04.md"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    cand_path = REPO / "docs" / "preregistration" / "orbit_freeze_candidate.json"
    cand = json.loads(cand_path.read_text())
    if sha(cand_path) != CANDIDATE_SHA:
        raise SystemExit(f"candidate is {sha(cand_path)[:12]}…, not {CANDIDATE_SHA[:12]}…")
    frozen, code = guard.frozen_files(), guard.scoring_code_sha256()
    if SCRIPT in frozen or sorted(frozen) != sorted(cand["frozen_files"]) or code != cand["scoring_code_sha256"]:
        raise SystemExit(f"the frozen set moved: {len(frozen)} files, code {code[:12]}… (candidate "
                         f"{len(cand['frozen_files'])} files, {cand['scoring_code_sha256'][:12]}…)")
    looks = {}
    for look in TL.LOOKS:
        exp = TL.experiment(look, cand["data_version"])
        looks[look] = {"experiment": exp, "registry_rows": TL.registry_rows(exp),
                       "claim_marker": TL.marker(look).exists()}
        if looks[look]["registry_rows"] or looks[look]["claim_marker"]:
            raise SystemExit(f"{look} is already claimed or has rows ({looks[look]}): too late to pin")
    s = sha(REPO / SCRIPT)
    rec = {"sha256": s, "path": SCRIPT, "tests_sha256": {t: sha(REPO / t) for t in TESTS},
           "candidate_sha256": CANDIDATE_SHA, "scoring_code_sha256": code, "n_frozen_files": len(frozen),
           "rulings_file": RULINGS, "rulings_file_sha256": sha(REPO / RULINGS), "rulings_row": "f81c867a13b3",
           "looks_at_pin": looks, "pre_review": True}
    prev = [r["id"] for r in read_registry() if r.get("experiment") == EXPERIMENT]
    print(json.dumps({**rec, "previous_pins": prev}, indent=1))
    if a.dry_run:
        return 0
    with TrainingRun("M2-orbit", EXPERIMENT, config={"script": SCRIPT},
                     plan_ref=f"{RULINGS} O19 (row f81c867a13b3)") as run:
        r = log_result(workstream="M2-orbit", experiment=EXPERIMENT, model="orbit_wb_sensitivity",
                       metric="script_sha256_pinned", value=1.0, n=1, split="pre-claim pin (O19)",
                       supersedes=prev[-1] if prev else None,
                       notes="O19: sha256 of the post-look water-body sensitivity script, registered before any v1 "
                             "look is claimed; the script refuses a real look unless this row predates the claim. "
                             "Written outside the frozen globs (lead note 2026-12-08); the reviewer's check of the "
                             "script and the N-2 tests is pending.",
                       extra=rec)
        run.metric("pinned", 1.0)
        print(json.dumps({"pin_row": r["id"], "sha256": s, "timestamp": r["timestamp"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
