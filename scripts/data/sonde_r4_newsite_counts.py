#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""M1-H3 exact-G counts row (round-4 amendment §2, RQ4-1). STAGED FOR INDEPENDENT REVIEW (2026-12-15), §10 step 0:
pinned by the round-4 code-pin entry, but NOT yet reviewed, NOT yet stamped and NOT authorised. Never run before its
review, the lead's stamp and a 0444 lead authorisation record pinning **both** files' sha256 (m6, review 2): since
M1 the record must carry ``script_sha256`` for this driver **and** ``module_sha256`` for
``sentinel/data/newsite_counts.py``, which does every refusal and every count, and the module refuses without the
second. It has never been run against the real tier.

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
from sentinel.models.sonde_r4 import pins  # noqa: E402

TIERS_V2 = REPO / "docs" / "preregistration" / "sonde_newsites_tiers_v2.json"
# M5 (review 2026-12-15): the FULL sha, asserted in main() before the row is built, and the file is in the pin entry.
# The prefix comment used to claim it was "checked at pin time" while the file was in no pin and the constant was
# never referenced again. tiers["hard"] and tiers["legacy"] define the 644 primary and 598 S1b populations whose
# HUC4 units are G, so it gets the same treatment as the site list, which pinned_sites() already refuses without.
TIERS_V2_SHA = "cee6b01947d12c76fadecc49cdac7031f68d32289717a42272fa9f4ec15476b1"
# M1: the two files this run depends on. verify_entry re-measures every pinned object; naming both makes the
# dependency explicit rather than incidental, and the module below does all the work.
PINNED_FILES = ("scripts/data/sonde_r4_newsite_counts.py", "sentinel/data/newsite_counts.py")
# B2 (lead ruling, review 2): what a FAILED run is allowed to persist. TrainingRun.__exit__ appends
# f"{exc_type.__name__}: {exc}" and a traceback tail to TRAINING_LOG.md and logs/training_runs.jsonl, both
# git-tracked and pushed. The guard's own refusals name a site INDEX ("pinned site 7 of 729"), which joins 1:1
# against the published pinned list -- 729 of 729 sites, all reserved -- so persisting one is evidence of contact
# with one held-out site: 729x smaller than the rejected per-event log, but not different in kind. The driver is the
# only thing between that message and a tracked file, so the driver catches. The full message, index included, goes
# to STDERR, which is not persisted.
REFUSAL_NOTE = ("the counts run was REFUSED by the guard; the condition is on stderr. No site index, path or count "
                "of held-out sites touched is recorded here (lead ruling B2, 2026-12-15, row 4ea9148ea92c).")
G_MIN = {"temp_c": 34, "spcond_uscm": 36, "do_mgl": 53}
BOUND = "rows_ge30"                      # lead ruling F4 (row 13a381d9c627), fixed before any count
RULES = {"rows_ge1": lambda c: c["scorable72"] >= 1,
         "rows_ge30": lambda c: c["scorable72"] >= 30,
         "planning_395d_0p25yr": lambda c: c["days_with_data"] >= 395 and c["issue_days"] > 0.25 * 365.25}
DESCRIPTIVE = tuple(r for r in RULES if r != BOUND)
NOT_BOUND = "descriptive, not the bound definition of G"


def check_tiers_sha(path: Path = TIERS_V2, expected: str = TIERS_V2_SHA) -> str:
    """M5: bind the populations behind G by sha, as ``pinned_sites`` binds the site list. Returns the sha.

    Extracted from ``main()`` so it is reachable by a test: mutant **N11** (the comparison removed) SURVIVED the
    31-mutant revision-2 run because the only M5 test asserted that the constant equals the file on disk and never
    exercised the refusal. An assertion that is never executed is the same shape as the defects this guard exists to
    prevent."""
    got = NC._sha(path)
    if got != expected:
        raise SystemExit(f"{Path(path).name} sha256 {got} != the pinned {expected}: refused. tiers['hard'] and "
                         "tiers['legacy'] define the 644 primary and 598 S1b populations whose HUC4 units are G.")
    return got


def aggregate(per: dict, sites: dict, hard: set, legacy: set) -> dict:
    """Aggregates only: {variable: {population: {rule: {"sites": int, "G": int}}}} plus S-T under rows_ge30.

    **Sites with no HUC4 assignment are EXCLUDED from G's population** (lead ruling 2026-12-15, row
    ``f04030821d9e``). HUC4 is the United States Hydrologic Unit Code system, so a site outside the United States has
    no HUC4 by construction; G is a statistic over HUC4 units, and such a site is outside the population rather than
    absent from it. One pinned site -- a British Columbia stream carrying an hourly file and two declared variables --
    is excluded on this ground. **The block stays 729; G's site population becomes 728.** It is a structural
    exclusion, not a missing value, and it is disclosed in these terms beside every counts row.
    """
    out = {}
    excluded = sorted(s for s in sites if not NC.has_huc4(sites, s))
    for v in NC.VARS:
        pops = {"primary": [s for s in sites if s not in hard and NC.has_huc4(sites, s)],
                "S1b": [s for s in sites if s not in hard and s not in legacy and NC.has_huc4(sites, s)]}
        out[v] = {}
        for pop, members in pops.items():
            out[v][pop] = {}
            for rule, ok in RULES.items():
                keep = [s for s in members if (s, v) in per and per[(s, v)]["window"] and ok(per[(s, v)])]
                out[v][pop][rule] = {"sites": len(keep), "G": len({sites[s]["huc"][:4] for s in keep})}
            keep_st = [s for s in members if (s, v) in per and per[(s, v)]["scorable72_st"] >= 30]
            out[v][pop]["S-T_rows_ge30"] = {"sites": len(keep_st), "G": len({sites[s]["huc"][:4] for s in keep_st})}
            out[v][pop]["population_sites"] = len(members)
        out[v]["excluded_no_huc4"] = {
            "n": len(excluded), "n_pinned": len(sites),
            "disclosure": ("sites carrying an hourly file but no HUC4 assignment are EXCLUDED from G's population "
                           "(lead ruling f04030821d9e). HUC4 is the United States Hydrologic Unit Code system, so a "
                           "site outside the United States has no HUC4 by construction: this is a structural "
                           "exclusion, NOT a missing value. The block stays at its full size; G's site population "
                           "is that size minus these sites.")}
    return out


def main() -> int:
    # M1: the project's own pin rule, as the other four round-4 scripts apply it. verify_entry re-measures every
    # pinned object and refuses a superseded or unregistered entry, so this binds sentinel/data/newsite_counts.py --
    # which performs every refusal and every count -- at run time, not only the driver the auth record hashes.
    entry_sha, _body, codepin_row = pins.verify_entry(must_pin=PINNED_FILES)
    pin = {"entry_sha256": entry_sha, "codepin_row": codepin_row}
    auth = json.loads(NC.AUTH.read_text()) if NC.AUTH.exists() else {}
    rule = auth.get("g_definition")
    if rule != BOUND:
        raise SystemExit(f"the authorisation must name g_definition = {BOUND!r} (lead ruling F4); got {rule!r}")
    tiers_sha = check_tiers_sha()
    tiers = json.loads(TIERS_V2.read_text())
    hard, legacy = set(tiers["hard"]), set(tiers["legacy"])
    with TrainingRun("M1-sonde", "sonde_r4/newsite_counts", config={"g_definition": rule, "aggregates_only": True},
                     plan_ref="docs/preregistration/sonde_round4_amendment.md §2") as run:
        try:
            r = NC.count_block(script_path=Path(__file__).resolve())
        except NC.CountsRefused as e:
            # B2: the condition, with its index, to stderr only; a sanitised SystemExit is what TrainingRun records.
            print(f"[counts] REFUSED: {e}", file=sys.stderr, flush=True)
            raise SystemExit(REFUSAL_NOTE) from None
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
                              "snapshot_is_not_a_content_hash": True, **pin,            # M1: ties the row to the pin
                              "tiers_v2_sha256": tiers_sha,                             # M5
                              "n_hourly_files_expected": r["n_hourly_files_expected"],  # M2
                              "n_pinned_sites": r["n_pinned_sites"]})
            run.metric(f"G_{v}", g)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
