#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""M5-F: biology inputs and station tables out of the locked store, with no chemistry (protocol §2.3 item 1;
addendum_10).

It runs the one audited extractor, `ftrack.extract_locked(download_date, chemistry="none")`, which:
- writes the unlocked `station_pc` table: station attributes, never `durete`; it gives the station altitude of the
  context list, §9.1 item 3;
- rewrites the biology input tables with the same code.

`chemistry="none"` never opens a chemistry page, and no result value is read. The script refuses until the chemistry
pull's `station_pc` step is complete. Counts only; no registry row.

    python -B scripts/data/bioassess_f_extract_inputs.py --codepin-sha <sha256>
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
    state = json.loads(STATE_FILE.read_text())
    if not state.get("steps_c", {}).get("station_pc", {}).get("complete"):
        raise SystemExit("the station_pc step of the chemistry pull is not complete")
    day = state["download_date"]
    cfg = {"download_date": day, "chemistry": "none", **F.pre_review_extra(a.codepin_sha)}
    with TrainingRun("bioassess", "bioassess_f/extract_inputs", config=cfg, data=["naiades_f"],
                     plan_ref="bioassess_f_protocol.md §2.3 item 1; round-3 addendum_10", iteration="dev",
                     artifacts_dir=str(F.unlocked_dir())) as run:
        counts = F.extract_locked(day, chemistry="none")
        for k, v in counts["tables"].items():
            run.metric(f"rows_{k}", v)
    print(json.dumps(counts, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
