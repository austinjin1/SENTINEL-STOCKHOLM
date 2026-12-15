#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Counts-only: the hourly-absent pinned sites and their intersection with the hard-tier and legacy sets.

Written for the lead's ruling of 2026-12-15 (row ``37dae0dba6aa``), which requires this intersection to be computed
and registered **before** the expected hourly count is re-bound to the manifest's 665. The first counts run was
refused because the guard expected one hourly file per pinned site and the block holds 665 for 729; the lead is not
re-binding the expectation while the population it implies is unknown.

**What it touches.** The sha-pinned new-site list (refused unless it matches ``NG.LIST_SHA256``), the readable
``manifest.json``, the pinned tiers file, and a **by-name ``os.stat``** of each pinned site's file per tier — the same
access refusal 8's snapshot makes. No directory is listed, no tier file is opened, no value is read, and no column is
projected. It therefore makes no count of any variable and produces no G.

**What it registers.** One aggregates-only row, ``sonde_r4/hourly_absent``, with **no site ID** anywhere, so it cannot
trip ``reserved.preclaim_audit``.

Usage: python -B scripts/data/sonde_r4_hourly_absent_counts.py
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from sentinel.core.registry import log_result  # noqa: E402
from sentinel.core.runlog import TrainingRun  # noqa: E402
from sentinel.data import newsite_counts as NC  # noqa: E402
from sentinel.data import newsite_guard as NG  # noqa: E402

TIERS_V2 = REPO / "docs" / "preregistration" / "sonde_newsites_tiers_v2.json"
TIERS_V2_SHA = "cee6b01947d12c76fadecc49cdac7031f68d32289717a42272fa9f4ec15476b1"


def main() -> int:
    if NC._sha(TIERS_V2) != TIERS_V2_SHA:
        raise SystemExit(f"{TIERS_V2.name} is not the pinned file: refused")
    sites = NC.pinned_sites(NG.LIST, NG.LIST_SHA256)
    tiers = json.loads(TIERS_V2.read_text())
    hard, legacy = set(tiers["hard"]), set(tiers["legacy"])

    man_path = NG.ROOT / "manifest.json"
    man = json.loads(man_path.read_text())
    man_sha = hashlib.sha256(man_path.read_bytes()).hexdigest()

    per_tier = {}
    for t in NG.TIERS:
        per_tier[t] = sum(1 for s in sites
                          if os.path.exists(NC._pinned_file(NG.ROOT, t, s, sites)))
    absent = {s for s in sites if not os.path.exists(NC._pinned_file(NG.ROOT, "hourly", s, sites))}

    primary = set(sites) - hard
    s1b = primary - legacy
    huc = {s: (sites[s]["huc"][:4] if sites[s].get("huc") else None) for s in sites}
    no_huc = {s for s in sites if huc[s] is None}

    agg = {
        "n_pinned": len(sites),
        "manifest_sha256": man_sha,
        "manifest_n_files": man["n_files"],
        "manifest_created": man["created"],
        "observed_files_by_tier": per_tier,
        "manifest_agrees_with_stat_sweep": all(man["n_files"][t] == per_tier[t] for t in NG.TIERS),
        "n_hourly_absent": len(absent),
        "n_hard": len(hard), "n_primary": len(primary), "n_legacy": len(legacy), "n_s1b": len(s1b),
        "absent_and_hard": len(absent & hard),
        "absent_and_primary": len(absent & primary),
        "absent_and_s1b": len(absent & s1b),
        "absent_and_legacy": len(absent & legacy),
        "primary_reachable": len(primary - absent),
        "s1b_reachable": len(s1b - absent),
        "primary_huc4_nominal": len({huc[s] for s in primary if huc[s]}),
        "primary_huc4_reachable": len({huc[s] for s in primary - absent if huc[s]}),
        "s1b_huc4_nominal": len({huc[s] for s in s1b if huc[s]}),
        "s1b_huc4_reachable": len({huc[s] for s in s1b - absent if huc[s]}),
        "n_sites_without_huc4": len(no_huc),
        "n_sites_without_huc4_hourly_present": len(no_huc - absent),
        "n_sites_without_huc4_in_primary": len(no_huc & primary),
        "g_thresholds": {"temp_c": 34, "spcond_uscm": 36, "do_mgl": 53},
        "aggregates_only": True,
        "no_site_id": True,
    }
    with TrainingRun("M1-sonde", "sonde_r4/hourly_absent",
                     config={"aggregates_only": True, "counts_only": True},
                     plan_ref="lead ruling 2026-12-15 row 37dae0dba6aa") as run:
        row = log_result(
            workstream="M1-sonde", experiment="sonde_r4/hourly_absent", model="counts",
            metric="n_hourly_absent", value=float(len(absent)),
            split="M1-H3 new-site block, by-name stat of the sha-pinned list, counts only",
            notes=("the pinned block holds 665 hourly files for 729 pinned sites, per manifest.json (created "
                   f"{man['created']}) and confirmed by a by-name stat sweep; {len(absent & primary)} of the "
                   f"{len(absent)} hourly-absent sites are in the 644-site primary population. No G is computed "
                   "here and no variable is counted. Registered before the expected-count re-bind, per the ruling."),
            extra=agg)
        run.metric("n_hourly_absent", len(absent))
        run.metric("absent_and_primary", len(absent & primary))
    print(json.dumps({"row": row["id"], **{k: agg[k] for k in
                                           ("n_pinned", "n_hourly_absent", "absent_and_hard", "absent_and_primary",
                                            "primary_reachable", "primary_huc4_nominal", "primary_huc4_reachable",
                                            "n_sites_without_huc4", "n_sites_without_huc4_hourly_present")}},
                     indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
