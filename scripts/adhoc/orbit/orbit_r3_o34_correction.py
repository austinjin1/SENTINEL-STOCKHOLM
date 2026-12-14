#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""O34 (lead rulings 08, row b94009b10d5d): after the comparator finalize, one correction row that records the
descriptive comparators' block (global_median, index_opt, mdn_gloria, mdn_official) and marks the base targets'
(chl-a, TSS, turbidity, Secchi) season + location GBM as DESCRIPTIVE (no claim role; §2.5 requires it only for TP, TN
and DOC). It names every affected finalize row by id. No row is edited.

    python -B scripts/adhoc/orbit/orbit_r3_o34_correction.py [--dry-run]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from sentinel.core.registry import log_result, read_registry  # noqa: E402

EXP = "orbit_v2_cmp_dev_v5m"
DESC = ("cmp:global_median", "cmp:index_opt", "cmp:mdn_gloria", "cmp:mdn_official")
BASE = ("chla", "tss", "turbidity", "secchi")
SINCE = "2026-12-09T06:54"          # the finalize run of 2026-12-09 01:54 EST (O35: once)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    rows = [r for r in read_registry() if r.get("experiment") == EXP and r.get("metric") == "mdsa"
            and r["timestamp"] >= SINCE]
    desc = [r["id"] for r in rows if r["model"] in DESC]
    season = [r["id"] for r in rows if r["model"] == "cmp:season_loc_gbm" and r.get("target") in BASE]
    prev = [r["id"] for r in read_registry() if r.get("experiment") == EXP and r.get("metric") == "o34_role_correction"]
    if prev:
        raise SystemExit(f"an O34 correction row already exists: {prev}")
    rec = {"descriptive_block_rows": desc, "season_loc_gbm_base_target_rows": season,
           "descriptive_models": list(DESC), "base_targets": list(BASE), "rulings_row": "b94009b10d5d",
           "rule": "these rows are DESCRIPTIVE: never a claim comparator, never in a Holm family; reported beside every "
                   "claim (O34; arch-v2 §6.4; §2.5 for the season + location GBM)"}
    print(json.dumps({"n_rows_finalize": len(rows), "n_descriptive_block": len(desc), "n_season_base": len(season)}))
    if a.dry_run:
        return 0
    r = log_result(workstream="M2-orbit", experiment=EXP, model="comparators", metric="o34_role_correction",
                   value=float(len(desc) + len(season)), n=len(desc) + len(season), split="role record (no value)",
                   notes="O34 correction: the descriptive block and the base-target season + location GBM rows of the "
                         "2026-12-09 finalize carry no claim role", extra=rec)
    print(json.dumps({"row": r["id"], "timestamp": r["timestamp"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
