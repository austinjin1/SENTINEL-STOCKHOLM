#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""M5-F: the unlocked chemistry (rows dated <= 2021-12-31), after the lead's G4 row (protocol §2.3 item 1, §6.3; gate
G4; addendum_12).

It runs the one audited extractor, `ftrack.extract_locked(download_date, chemistry="full")`. The extractor refuses
without the lead's G4 row, and chemistry rows dated >= 2022-01-01 never leave the locked store. This script also
refuses until both steps of the chemistry pull are complete. It writes `analyse_pc_unlocked` (and rewrites the input
and station tables with the same code). Counts only; no registry row.

    python -B scripts/data/bioassess_f_extract_chemistry.py --codepin-sha <sha256>
"""
from __future__ import annotations

import argparse
import json
import sys

from sentinel.core import paths
from sentinel.core.runlog import TrainingRun
from sentinel.models.bioassess import ftrack as F

STATE_FILE = paths.MANIFESTS / "naiades_f_pull_state.json"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--codepin-sha", default="")
    a = ap.parse_args()
    F.assert_stamped()
    F.assert_round3_stamped()
    if not a.codepin_sha:
        raise SystemExit("--codepin-sha is required (rulings part 3, P3-1)")
    F.assert_codepin(a.codepin_sha)
    F.assert_g4()
    steps = json.loads(STATE_FILE.read_text()).get("steps_c", {})
    if not all(steps.get(ep, {}).get("complete") for ep in ("station_pc", "analyse_pc")):
        raise SystemExit("the chemistry pull is not complete")
    day = json.loads(STATE_FILE.read_text())["download_date"]
    cfg = {"download_date": day, "chemistry": "full", **F.pre_review_extra(a.codepin_sha)}
    with TrainingRun("bioassess", "bioassess_f/extract_chemistry", config=cfg, data=["naiades_f"],
                     plan_ref="bioassess_f_protocol.md §2.3 item 1, §6.3; gate G4; round-3 addendum_12",
                     iteration="dev", artifacts_dir=str(F.unlocked_dir())) as run:
        counts = F.extract_locked(day, chemistry="full")
        for k, v in counts["tables"].items():
            run.metric(f"rows_{k}", v)
    print(json.dumps(counts, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
