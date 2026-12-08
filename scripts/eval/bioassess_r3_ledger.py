#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""The M5-F comparator-development ledger: its opening balance and its status (`sentinel.models.bioassess.fledger`;
amendment §7 G10; the lead's unit ruling of 2026-12-08).

    opening-balance [--write]   CPU already spent on comparator development before the ledger existed
    status                      total, limit and the last entries

**The opening balance is a conservative estimate**, upper-bounding CPU.
- Where a job recorded its user + sys CPU, that is used.
- Where it recorded only wall time, the estimate is wall × threads / 6 / 3,600 job-hours, i.e. every thread busy for
  the whole wall time.

**Sources:**
- the November UK reference units (`ukdev/pred`, 5 threads);
- the round-3 UK units, superseded ones included (`ukdev/pred_r3*`);
- the MEMLM probe (6 threads);
- the MEMLMc probe's pre-R7 units (CPU recorded);
- the K-GBM parity check, a lead-requested comparator check, counted to stay on the safe side (6 threads,
  per-unit seconds from its logs).

`--write` appends one `opening_balance` row (refused if one exists) and one registry row.
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import sys
from pathlib import Path

from sentinel.core import paths
from sentinel.core.registry import log_result
from sentinel.models.bioassess import fledger as LG
from sentinel.models.bioassess import ftrack as F

RUNS = paths.RUNS_ROOT / "bioassess"


def _units(pattern: str, threads_default: int) -> tuple[float, int]:
    jh, n = 0.0, 0
    for f in glob.glob(pattern):
        try:
            r = json.loads(Path(f).read_text())
        except (OSError, ValueError):
            continue
        if "cpu_seconds" in r:
            jh += float(r["cpu_seconds"]) / 6.0 / 3600.0
        elif "seconds" in r:
            jh += float(r["seconds"]) * int(r.get("threads", threads_default)) / 6.0 / 3600.0
        else:
            continue
        n += 1
    return jh, n


def opening() -> dict:
    out = {}
    out["uk_november_units"] = _units(str(RUNS / "f_track/ukdev/pred/*/seed0/*.json"), 5)
    out["uk_round3_units"] = _units(str(RUNS / "f_track/ukdev/pred_r3/*/seed0/*.json"), 6)
    out["uk_round3_superseded_units"] = _units(str(RUNS / "f_track/ukdev/pred_r3_superseded/*/seed0/*.json"), 6)
    mem, n = 0.0, 0
    for f in glob.glob(str(RUNS / "round3/memlm_probe/*/combine.json")):
        r = json.loads(Path(f).read_text())
        for impl in ("authors", "ours"):
            mem += float(r[impl]["seconds_total"]) * 6 / 6.0 / 3600.0
            n += 1
    out["memlm_probe"] = (mem, n)
    out["memlmc_probe_pre_r7"] = _units(str(RUNS / "round3/memlmc_probe/*/pre_r7/*.cost.json"), 4)
    kg, n = 0.0, 0
    for f in glob.glob(str(RUNS / "round3/kgbm/w*.log")):
        for m in re.finditer(r"\((\d+)s\)\s*$", Path(f).read_text(), re.M):
            kg += float(m.group(1)) * 6 / 6.0 / 3600.0
            n += 1
    out["kgbm_parity_check"] = (kg, n)
    # Passes killed before they wrote a unit file, so no record holds their time (the lead's CPU rules and the
    # code-pin switches of 2026-12-07/08). Estimated as wall x threads / 6: w1 b2_lgbm_zs about 55 min at 6 threads;
    # w2 lgbm_full_tuned about 20 min at 6; w3 rf__nocoords and idx units about 5 min at 6; the queue's prepare and
    # glove steps and the killed tests about 5 min at 4. The re-check of addendum_08 puts it at about 1 job-hour.
    out["killed_unrecorded_passes"] = (1.0, 4)
    total = sum(v[0] for v in out.values())
    return {"items": {k: {"job_hours": round(v[0], 3), "n_records": v[1]} for k, v in out.items()},
            "job_hours": round(total, 3)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["opening-balance", "status"])
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    if a.cmd == "status":
        R = LG.rows()
        print(json.dumps({"total_job_hours": round(LG.total_job_hours(), 3), "limit": LG.limit(),
                          "n_rows": len(R), "stop_flag": (LG.LEDGER_DIR / "STOP").exists(),
                          "last": R[-3:]}, indent=1, default=str))
        return 0
    F.assert_stamped()
    ob = opening()
    print(json.dumps(ob, indent=1))
    if not a.write:
        return 0
    if any(r.get("kind") == "opening_balance" for r in LG.rows()):
        raise SystemExit("an opening balance already exists; the ledger is append-only")
    row = {"kind": "opening_balance", "line": LG.LINE, "job_hours": ob["job_hours"], "items": ob["items"],
           "method": "user + sys CPU where recorded, else wall x threads / 6 (every thread busy: an upper bound)"}
    LG._append(row)
    log_result(workstream="bioassess", experiment="bioassess_f/comparator_ledger", model="none (CPU ledger)",
               metric="opening_balance_job_hours", value=float(ob["job_hours"]), split="M5-F comparator development",
               notes="G10 comparator-development ledger: opening balance of the jobs run before it existed "
                     "(conservative; see the items).", extra={**row, "limit_job_hours": LG.LIMIT_JOB_HOURS})
    print(f"opening balance written: {ob['job_hours']:.1f} six-thread job-hours; limit {LG.LIMIT_JOB_HOURS:.0f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
