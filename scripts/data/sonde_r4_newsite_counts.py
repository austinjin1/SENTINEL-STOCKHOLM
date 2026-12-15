#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""M1-H3 exact-G counts row (round-4 amendment §2, RQ4-1). STAGED FOR INDEPENDENT REVIEW (2026-12-15), §10 step 0:
pinned by the round-4 code-pin entry, but NOT yet reviewed, NOT yet stamped and NOT authorised. Never run before its
review, the lead's stamp and a 0444 lead authorisation record pinning THIS file's sha256. It has never been run
against the real tier.

It reads the locked hourly tier only through ``sentinel.data.newsite_counts.count_block`` (allow-listed columns, one
file unlocked at a time) and registers ONE aggregates-only row: per variable, the HUC4 count G and the site count of
the primary population (644), S1b (minus legacy) and S-T, under each candidate G definition. No site ID is written
anywhere: not in the row, not in the run record, not in a file.

G is **HUC4 units with at least 30 scorable +72 h rows** (lead ruling on F1-F4, row ``13a381d9c627``, fixed before
any count was computed): the rule the gate statistic scores by. The other two readings considered -- >= 1 scorable row,
and round-3's planning rule (>= 395 observed hourly-days, issue window > 0.25 yr) -- are computed and registered too,
each marked "descriptive, not the bound definition of G". The authorisation record must still name ``g_definition``,
and it must be the bound one, so the binding cannot be supplied after a count is seen.

Usage (only after authorisation): python -B scripts/data/sonde_r4_newsite_counts.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from sentinel.core.registry import log_result  # noqa: E402
from sentinel.core.runlog import TrainingRun  # noqa: E402
from sentinel.data import newsite_counts as NC  # noqa: E402

TIERS_V2 = REPO / "docs" / "preregistration" / "sonde_newsites_tiers_v2.json"
TIERS_V2_SHA = "cee6b019"          # prefix pinned in the round-3 amendment §2.2; the full sha is checked at pin time
G_MIN = {"temp_c": 34, "spcond_uscm": 36, "do_mgl": 53}
BOUND = "rows_ge30"                      # lead ruling F4 (row 13a381d9c627), fixed before any count
RULES = {"rows_ge1": lambda c: c["scorable72"] >= 1,
         "rows_ge30": lambda c: c["scorable72"] >= 30,
         "planning_395d_0p25yr": lambda c: c["days_with_data"] >= 395 and c["issue_days"] > 0.25 * 365.25}
DESCRIPTIVE = tuple(r for r in RULES if r != BOUND)
NOT_BOUND = "descriptive, not the bound definition of G"


def aggregate(per: dict, sites: dict, hard: set, legacy: set) -> dict:
    """Aggregates only: {variable: {population: {rule: {"sites": int, "G": int}}}} plus S-T under rows_ge30."""
    out = {}
    for v in NC.VARS:
        pops = {"primary": [s for s in sites if s not in hard],
                "S1b": [s for s in sites if s not in hard and s not in legacy]}
        out[v] = {}
        for pop, members in pops.items():
            out[v][pop] = {}
            for rule, ok in RULES.items():
                keep = [s for s in members if (s, v) in per and per[(s, v)]["window"] and ok(per[(s, v)])]
                out[v][pop][rule] = {"sites": len(keep), "G": len({sites[s]["huc"][:4] for s in keep})}
            keep_st = [s for s in members if (s, v) in per and per[(s, v)]["scorable72_st"] >= 30]
            out[v][pop]["S-T_rows_ge30"] = {"sites": len(keep_st), "G": len({sites[s]["huc"][:4] for s in keep_st})}
    return out


def main() -> int:
    auth = json.loads(NC.AUTH.read_text()) if NC.AUTH.exists() else {}
    rule = auth.get("g_definition")
    if rule != BOUND:
        raise SystemExit(f"the authorisation must name g_definition = {BOUND!r} (lead ruling F4); got {rule!r}")
    tiers = json.loads(TIERS_V2.read_text())
    hard, legacy = set(tiers["hard"]), set(tiers["legacy"])
    with TrainingRun("M1-sonde", "sonde_r4/newsite_counts", config={"g_definition": rule, "aggregates_only": True},
                     plan_ref="docs/preregistration/sonde_round4_amendment.md §2") as run:
        r = NC.count_block(script_path=Path(__file__).resolve())
        sites = NC.pinned_sites(NC.NG.LIST, NC.NG.LIST_SHA256)
        agg = aggregate(r["per_site_var"], sites, hard, legacy)
        for v in NC.VARS:
            g = agg[v]["primary"][rule]["G"]
            log_result(workstream="M1-sonde", experiment="sonde_r4/newsite_counts", model="counts",
                       metric=f"exact_G_{rule}", value=float(g), target=v,
                       split="M1-H3 new-site primary population (644), counts only",
                       notes=f"bound definition of G (lead ruling F4): HUC4 units with >= 30 scorable +72 h rows; "
                             f"confirmatory if G >= {G_MIN[v]} (round-3 §2.6, mechanical). The content check was an "
                             f"os.stat snapshot, NOT a content hash (lead ruling F1)",
                       extra={"aggregates": agg[v], "confirmatory": g >= G_MIN[v], "n_files_read": r["n_files_read"],
                              "auth_sha256": r["auth"]["auth_sha256"], "aggregates_only": True,
                              "g_definition": rule, "descriptive_definitions": {d: NOT_BOUND for d in DESCRIPTIVE},
                              "snapshot_is_not_a_content_hash": True})
            run.metric(f"G_{v}", g)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
