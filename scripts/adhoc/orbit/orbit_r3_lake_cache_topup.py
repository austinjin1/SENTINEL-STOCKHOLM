#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Top up the orbit lake-assignment cache with every point the v1 look will assign (re-review 2026-12-07, F-4 / F-5).

**Why.** The new pre-claim check ``orbit_test.lake_cache_precheck`` found 22 look points that are not in
``lake_assign_v3_a6f462455a18.parquet``. They are AquaCorr chip requests extracted after the cache's last write on
2026-11-11. ``data.build_table`` would assign them inside the claim and **write** the cache there:
- with the cache 0444, as the re-review asks at the FREEZE, the look would fail after its claim;
- with the cache writable, a pinned file would change during the look.

**What this does.** It assigns those points now, with the frozen rule code ``split.assign_lakes(use_cache=True)``.
That function computes and appends only points absent from the cache, so no existing entry changes; the script checks
this. The new cache is then content-pinned by the regenerated candidate (``testlook.DATA_PIN_SPECS['lake_cache']``).

Geometry only: no label, no value and no split role of any row is read or printed. One registry row, from this file.

    python -B scripts/adhoc/orbit/orbit_r3_lake_cache_topup.py [--dry-run]
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from sentinel.core import paths  # noqa: E402
from sentinel.core.runlog import TrainingRun  # noqa: E402
from sentinel.models.orbit import split as SP  # noqa: E402


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    spec = importlib.util.spec_from_file_location("orbit_test_topup", paths.REPO_ROOT / "scripts/eval/orbit_test.py")
    ot = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ot)
    cp = SP._lake_cache_path()
    before = pd.read_parquet(cp)
    sha0 = sha(cp)
    need = ot.look_point_keys()
    missing = np.setdiff1d(need, before.point_key.to_numpy().astype(str))
    print(json.dumps({"cache": cp.name, "sha256_before": sha0, "n_cached": len(before), "n_needed": int(need.size),
                      "n_missing": int(missing.size)}, indent=1))
    if a.dry_run or not missing.size:
        return 0
    lat = np.array([float(k.split("_")[0]) for k in missing])
    lon = np.array([float(k.split("_")[1]) for k in missing])
    with TrainingRun("M2-orbit", "orbit_round3/lake_cache_topup", config={"n_missing": int(missing.size)},
                     plan_ref="orbit_v1_rereview_20261207.md F-4/F-5; orbit_test.lake_cache_precheck") as run:
        SP.assign_lakes(lon, lat, use_cache=True, log=lambda *x: print(*x, flush=True))
        after = pd.read_parquet(cp)
        sha1 = sha(cp)
        old = after[after.point_key.isin(before.point_key)].set_index("point_key").sort_index()
        same = old.equals(before.set_index("point_key").sort_index()[old.columns])
        left = np.setdiff1d(need, after.point_key.to_numpy().astype(str))
        if not same or left.size or len(after) != len(before) + missing.size:
            raise SystemExit(f"top-up check failed: existing entries unchanged={same}, still missing {left.size}")
        run.metric("n_added", int(missing.size))
        from sentinel.core.registry import log_result

        r = log_result(workstream="M2-orbit", experiment="orbit_round3/lake_cache_topup", model="split.assign_lakes",
                       metric="n_points_added", value=float(missing.size), n=int(missing.size),
                       split="lake-assignment cache (geometry only)",
                       notes="Re-review F-4/F-5: the v1 look would have assigned these points inside its claim and "
                             "written the cache there. Added now with the frozen rule code; no existing entry changed. "
                             "The regenerated candidate content-pins the new cache.",
                       extra={"cache": str(cp), "sha256_before": sha0, "sha256_after": sha1,
                              "n_before": int(len(before)), "n_after": int(len(after)),
                              "points_added": [str(k) for k in missing]})
        print(json.dumps({"row": r["id"], "sha256_after": sha1, "n_after": len(after)}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
