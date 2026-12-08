#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Keys-only count of cross-role pseudo-replicates for the v1 look cells (plan §3.3c and §3.6 step 6; re-review
2026-12-07 P-1). Registered before the FREEZE.

**Question.** How many rows of the v1 look cells have a fit-cell or inner-cell row within 100 m on the same date?
Such a row could carry the same sample's label across roles.
- Look cells: ``headline``, ``testB_2026``, ``pooled_2024_2026`` and ``trackU_test``.
- Fit and inner cells: the ``base`` scheme for M2/test and the ``track_u`` scheme for M2U/test, on the freeze's data
  version (dev_v5).

**Look-cell rows are an upper bound.** Every WQP sample point-date with a same-day, chip-ok matchup counts, and every
AquaCorr chip request with an ok chip, under the frozen split rule (``split.assign``, read-only lake lookups). Image QC
and label filters are not applied, because they need values. Each cell is the ``orbit_test._predict_and_seal`` cell
rule applied to keys.

Keys only: coordinates, dates, roles and blocks. No label, prediction or value column of any row is read. Values are
never compared, so the count also covers pairs whose values differ. One registry row, written from this file.

    python -B scripts/adhoc/orbit/orbit_r3_crossrole_v1cells.py [--no-register]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from sentinel.core import paths  # noqa: E402
from sentinel.core.runlog import TrainingRun  # noqa: E402
from sentinel.models.orbit import data as D  # noqa: E402
from sentinel.models.orbit import features as F1  # noqa: E402
from sentinel.models.orbit import split as SP  # noqa: E402
from sentinel.models.orbit import track_u as U  # noqa: E402
from sentinel.models.orbit_v3 import devv6a as V  # noqa: E402

TESTB_END = pd.Timestamp("2026-09-30")


def look_keys() -> pd.DataFrame:
    parts = []
    for name in D.WQP_MATCHUP_SETS:
        d = paths.PROCESSED / name
        if not ((d / "samples.parquet").exists() and (d / "matchups.parquet").exists()):
            continue
        mt = pd.read_parquet(d / "matchups.parquet", columns=["point_key", "date", "win_same_day", "chip_ok"])
        mt = mt[mt.win_same_day.astype(bool) & mt.chip_ok.astype(bool)][["point_key", "date"]]
        mt["date"] = pd.to_datetime(mt.date).dt.normalize()
        smp = pd.read_parquet(d / "samples.parquet", columns=["point_key", "lat", "lon"]).drop_duplicates("point_key")
        parts.append(mt.drop_duplicates().merge(smp, on="point_key").assign(source="wqp")[["lat", "lon", "date",
                                                                                          "source"]])
    req = pd.read_parquet(paths.PROCESSED / "aquacorr_global" / "s2_chip_requests.parquet",
                          columns=["chip_request_key", "lat", "lon", "date_insitu"])
    ok = set(D._index("aquacorr").request_key.astype(str))
    req = req[req.chip_request_key.astype(str).isin(ok)]
    parts.append(pd.DataFrame({"lat": req.lat, "lon": req.lon, "date": pd.to_datetime(req.date_insitu).dt.normalize(),
                               "source": "aquacorr"}))
    k = pd.concat(parts, ignore_index=True).drop_duplicates(["lat", "lon", "date"]).reset_index(drop=True)
    lon, lat = k.lon.to_numpy(float), k.lat.to_numpy(float)
    sp = SP.assign(lon, lat, k.date.to_numpy(), lakes=V.lakes_readonly(lon, lat), log=lambda *a: None)
    k = pd.concat([k, sp.reset_index(drop=True)], axis=1)
    base = (k.role == "test") & k.in_lake.astype(bool) & ~k.buffer_excluded.astype(bool)
    k["headline"] = base & (k.tblock == "test")
    k["testB_2026"] = base & (k.tblock == "test_b") & (k.date <= TESTB_END)
    k["pooled_2024_2026"] = k.headline | k.testB_2026
    k["trackU_test"] = U.test_mask(k, U.assign(k.anchor_lon, k.anchor_lat))
    k["dkey"] = V.dkey_of(k.date)
    return k


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-register", action="store_true")
    a = ap.parse_args()
    with TrainingRun("M2-orbit", "orbit_round3/crossrole_v1cells", config={"radius_m": V.DUP_M},
                     plan_ref="M2_round3_plan.md §3.3c, §3.6 step 6; orbit_v1_rereview_20261207.md P-1") as run:
        k = look_keys()
        dev = D.load_dev("dev_v5", training=True)[0]
        dev["dkey"] = V.dkey_of(pd.to_datetime(dev.date))
        out, ranges = {}, {}
        for look, scheme, cells in (("M2/test", "base", ("headline", "testB_2026", "pooled_2024_2026")),
                                    ("M2U/test", "track_u", ("trackU_test",))):
            fit, inner = F1.fit_and_inner(dev, scheme)
            ref = dev[fit | inner]
            ranges[scheme] = [str(pd.to_datetime(ref.date).min().date()), str(pd.to_datetime(ref.date).max().date())]
            for c in cells:
                rows = k[k[c]]
                hit = V.near_same_date(rows.lat, rows.lon, rows.dkey, ref.lat, ref.lon, ref.dkey, V.DUP_M)
                out[c] = {"n_cell_rows_upper_bound": int(len(rows)), "n_with_fit_or_inner_twin": int(hit.sum()),
                          "cell_dates": [str(rows.date.min().date()) if len(rows) else None,
                                         str(rows.date.max().date()) if len(rows) else None],
                          "fit_inner_scheme": scheme}
        total = int(sum(v["n_with_fit_or_inner_twin"] for v in out.values() if v is not out["pooled_2024_2026"]))
        rec = {"cells": out, "fit_inner_date_range": ranges, "total_rows_with_twin": total,
               "declared_sensitivity": ("none needed: no look-cell row has a fit or inner row within 100 m on the same "
                                        "date" if total == 0 else
                                        "M2/test: the cell without these rows, computed from the sealed row_ids, as a "
                                        "declared sensitivity (the frozen protocol's primary cell is unchanged)")}
        print(json.dumps(rec, indent=1))
        run.metric("total_rows_with_twin", total)
        if not a.no_register:
            from sentinel.core.registry import log_result

            r = log_result(workstream="M2-orbit", experiment="orbit_round3/crossrole_v1cells",
                           model="keys_only_count", metric="n_cell_rows_with_fit_or_inner_twin", value=float(total),
                           n=total, split="v1 look cells (keys only, upper bound)",
                           notes="Plan §3.3c / §3.6 step 6 (re-review P-1): v1 look-cell rows with a fit- or inner-cell "
                                 "row within 100 m on the same date. Keys only; no value read. Registered before the "
                                 "FREEZE.", extra=rec)
            print(json.dumps({"row": r["id"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
