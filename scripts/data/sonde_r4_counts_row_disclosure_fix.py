#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Append-only correction of the three M1-H3 exact-G counts rows: **disclosures only, values COPIED, not recomputed.**

Lead ruling 2026-12-16 (counts accepted, row ``233ebfa16293``). The three registered rows carry the F1
"not a content hash" disclosure and the bound definition, but **not** the two the authorisation requires of any row
produced under it: that the guard pins **cardinality, not composition**, and that one pinned site is excluded from G
for having no HUC4 assignment. Their ``split`` label also states the population as 644, the pre-exclusion figure,
where ruling ``f04030821d9e`` makes 643 the population and the disclosure mandatory. Five reviews tested the guard's
behaviour and none tested the rows it writes.

**This script does not count anything.** It reads the three registered rows, copies every value and every ``extra``
key verbatim, adds the missing disclosures and the corrected ``split``, and registers superseding rows citing the
originals. ``sentinel.data.newsite_counts`` is **not imported**, ``count_block`` is **not called**, the locked tier is
**not touched**, and the run ledger is **not appended to**.

Why copying is mandatory rather than merely convenient: ``authorised_runs`` was 1 and is spent. A superseding row
whose numbers were re-measured would be a second run wearing a correction's clothes. The ledger keeps its one line.

Usage: python -B scripts/data/sonde_r4_counts_row_disclosure_fix.py [--dry-run]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from sentinel.core import paths  # noqa: E402
from sentinel.core.registry import log_result  # noqa: E402

EXPERIMENT = "sonde_r4/newsite_counts"
ORIGINALS = {"temp_c": "551c2ea1e8b6", "spcond_uscm": "53805c91e0fe", "do_mgl": "0b3ec9f536cd"}
AUTH = REPO / "docs" / "preregistration" / "sonde_round4_counts_authorisation.json"

# Verbatim from the authorisation record's scope_disclosure field; copied, not paraphrased.
EXCLUSION_DISCLOSURE = ("one pinned site, in British Columbia, carrying an hourly file and two declared variables, "
                        "excluded from G for having no HUC4 assignment. It is a structural exclusion, NOT a missing "
                        "value: HUC4 is the United States Hydrologic Unit Code system, so a site outside the United "
                        "States has no HUC4 by construction. The block stays 729; G's site population is 643 "
                        "primary (lead ruling f04030821d9e).")
POPULATION = ("M1-H3 new-site primary population: 643 HUC4-assignable sites of 729 pinned, 584 of them "
              "hourly-reachable, over 114 nominal primary HUC4 units; counts only")
REASON = ("record correction, NOT a re-run: adds the cardinality-not-composition and no-HUC4-exclusion disclosures "
          "required by the authorisation record, and corrects the split label from the pre-exclusion 644 to the "
          "ruled 643. Every value and every extra key is COPIED verbatim from the superseded row. The guard was not "
          "invoked, nothing was recounted, the locked tier was not touched and the run ledger keeps its single "
          "line: authorised_runs was 1 and is spent (lead ruling 2026-12-16, row 233ebfa16293).")


def load_rows(registry: Path) -> dict:
    want = set(ORIGINALS.values())
    found, superseded = {}, set()
    with open(registry) as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("supersedes"):
                superseded.add(r["supersedes"])
            if r.get("id") in want and r.get("experiment") == EXPERIMENT:
                found[r["id"]] = r
    missing = sorted(want - set(found))
    if missing:
        raise SystemExit(f"original counts rows not found: {missing}")
    already = sorted(want & superseded)
    if already:
        raise SystemExit(f"rows {already} are already superseded; this correction has run: refusing to repeat it")
    return found


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    scope = json.loads(AUTH.read_text())["scope_disclosure"]      # verbatim from the lead's record
    registry = paths.REPO_ROOT / "results" / "registry.jsonl"
    rows = load_rows(registry)

    out = []
    for var, rid in ORIGINALS.items():
        src = rows[rid]
        if src["target"] != var:
            raise SystemExit(f"row {rid} targets {src['target']!r}, expected {var!r}")
        extra = dict(src["extra"])                                # COPIED, key by key
        extra.update({
            "scope_disclosure": scope,
            "excluded_no_huc4_disclosure": EXCLUSION_DISCLOSURE,
            "g_site_population_primary": 643,
            "g_site_population_note": ("643 HUC4-assignable primary sites of 729 pinned; 584 hourly-reachable; 114 "
                                       "nominal primary HUC4 units. The 1 no-HUC4 exclusion and the 64 "
                                       "hourly-absent sites are DISJOINT and must not be summed: the excluded site "
                                       "is hourly-present."),
            "supersedes_row": rid,
            "values_copied_not_recomputed": True,
            "guard_invoked": False,
        })
        rec = dict(workstream=src["workstream"], experiment=EXPERIMENT, model=src["model"], metric=src["metric"],
                   value=float(src["value"]), target=var, split=POPULATION,
                   notes=src["notes"] + " | " + REASON, supersedes=rid, extra=extra)
        out.append(rec)
        print(f"{var:12s} supersedes {rid}  metric {rec['metric']}  value {rec['value']:.0f}  "
              f"extra keys {len(src['extra'])} -> {len(extra)}")

    if a.dry_run:
        print("\ndry run: nothing registered")
        return 0
    for rec in out:
        row = log_result(**rec)
        print(json.dumps({"new_row": row["id"], "target": rec["target"], "value": rec["value"],
                          "supersedes": rec["supersedes"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
