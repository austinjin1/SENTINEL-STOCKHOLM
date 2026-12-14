#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Register the sha256 of the M2S post-look water-body sensitivity script BEFORE the look ``M2S/test`` is claimed (lead
ruling O19, extended to M2S by O30 F2: "the water-body sensitivity script is hashed before the claim").
``scripts/adhoc/orbit/orbit_m2s_wb_sensitivity.py`` refuses a real look unless a row of
``orbit_round3/m2s_wb_sensitivity_pin`` older than the look's ``look_claimed`` row carries:
- its exact sha256;
- the freeze's ``candidate_sha256``.

Refuses when:
- the M2S candidate is not the one named with ``--candidate-sha`` (pasted from the review, never computed here);
- a lead-written FREEZE_orbit_S.json names another candidate;
- the script, its tests or this file sit inside the frozen globs, or the scoring-code hash differs from the
  candidate's;
- the script or its tests are writable (they are pinned as 0444, as the v1 script was);
- the look already has a registry row, a claim marker or anything in its folder;
- the sensitivity experiment already holds rows.

    python -B scripts/adhoc/orbit/orbit_r3_m2s_wbsens_pin.py --candidate-sha <64 hex> [--dry-run]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import stat
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from sentinel.models.orbit_v2 import looks as LK

SCRIPT = "scripts/adhoc/orbit/orbit_m2s_wb_sensitivity.py"
TESTS = ("tests/test_orbit_m2s_wb_sensitivity.py",)
SELF = "scripts/adhoc/orbit/orbit_r3_m2s_wbsens_pin.py"
EXPERIMENT = "orbit_round3/m2s_wb_sensitivity_pin"
LOOK = LK.LOOKS[0]
RULINGS = {"docs/preregistration/orbit_round3_lead_rulings_04.md": "O19",
           "docs/preregistration/orbit_round3_lead_rulings_07.md": "O30 F2"}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def checks(candidate_sha: str) -> dict:
    """Every refusal of the module docstring; returns the record to register. Writes nothing."""
    if not re.fullmatch(r"[0-9a-f]{64}", candidate_sha or ""):
        raise SystemExit("--candidate-sha must be the full 64-hex sha256 of the reviewed M2S candidate")
    cand_path = LK.CANDIDATE_FILE
    if not cand_path.is_file():
        raise SystemExit(f"{cand_path} does not exist: the pin is made against the reviewed candidate")
    if sha(cand_path) != candidate_sha:
        raise SystemExit(f"candidate is {sha(cand_path)[:12]}…, not {candidate_sha[:12]}…")
    cand = json.loads(cand_path.read_text())
    if cand.get("look") != LOOK:
        raise SystemExit(f"the candidate is for {cand.get('look')!r}, not {LOOK}")
    if LK.FREEZE_FILE.is_file():
        fz = json.loads(LK.FREEZE_FILE.read_text())
        if fz.get("candidate_sha256") != candidate_sha:
            raise SystemExit(f"{LK.FREEZE_FILE.name} names candidate {str(fz.get('candidate_sha256'))[:12]}…")
    frozen, code = LK.frozen_files(), LK.scoring_code_sha256()
    inside = [f for f in (SCRIPT, *TESTS, SELF) if f in frozen]
    if inside or code != cand.get("scoring_code_sha256"):
        raise SystemExit(f"the frozen set moved or holds this script ({inside}): code {code[:12]}… (candidate "
                         f"{str(cand.get('scoring_code_sha256'))[:12]}…)")
    writable = [f for f in (SCRIPT, *TESTS) if (REPO / f).stat().st_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH)]
    if writable:
        raise SystemExit(f"{writable} must be read-only (0444) before the pin")
    exp = LK.experiment(LOOK, cand["data_version"])
    state = {"experiment": exp, "registry_rows": LK.registry_rows(exp), "claim_marker": LK.marker(LOOK).exists(),
             "folder_entries": len(LK.folder_entries(LOOK)), "wbsens_rows": LK.registry_rows(f"{exp}_wbsens")}
    if state["registry_rows"] or state["claim_marker"] or state["folder_entries"] or state["wbsens_rows"]:
        raise SystemExit(f"{LOOK} is already claimed, has rows or files ({state}): too late to pin")
    return {"sha256": sha(REPO / SCRIPT), "path": SCRIPT, "tests_sha256": {t: sha(REPO / t) for t in TESTS},
            "pin_writer_sha256": sha(REPO / SELF), "candidate_sha256": candidate_sha,
            "scoring_code_sha256": code, "n_frozen_files": len(frozen), "data_version": cand["data_version"],
            "rulings": {f: {"items": v, "sha256": sha(REPO / f)} for f, v in RULINGS.items()},
            "look_at_pin": state, "pre_review": True}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--candidate-sha", required=True, help="sha256 of the reviewed M2S candidate (pasted)")
    ap.add_argument("--dry-run", action="store_true", help="print the record; register nothing")
    a = ap.parse_args(argv)
    rec = checks(a.candidate_sha)
    from sentinel.core.registry import read_registry

    prev = [r["id"] for r in read_registry() if r.get("experiment") == EXPERIMENT]
    print(json.dumps({**rec, "previous_pins": prev}, indent=1))
    if a.dry_run:
        return 0
    from sentinel.core.registry import log_result
    from sentinel.core.runlog import TrainingRun

    with TrainingRun("M2-orbit", EXPERIMENT, config={"script": SCRIPT},
                     plan_ref="docs/preregistration/orbit_round3_lead_rulings_07.md O30 F2 (O19 extends)") as run:
        r = log_result(workstream="M2-orbit", experiment=EXPERIMENT, model="orbit_m2s_wb_sensitivity",
                       metric="script_sha256_pinned", value=1.0, n=1, split="pre-claim pin (O19 / O30 F2)",
                       supersedes=prev[-1] if prev else None,
                       notes="O19 as extended by O30 F2: sha256 of the M2S post-look water-body sensitivity script, "
                             "registered before M2S/test is claimed; the script refuses a real look unless this row "
                             "(same sha256, same candidate) predates the claim. Written outside the frozen globs.",
                       extra=rec)
        run.metric("pinned", 1.0)
        print(json.dumps({"pin_row": r["id"], "sha256": rec["sha256"], "timestamp": r["timestamp"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
