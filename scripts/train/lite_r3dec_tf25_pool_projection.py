# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Planning projection for the lead (message of 2026-12-08): the icc-1.0 MDE of the TF25 Secchi primary cell if
TF25 were pooled with a 2026 block (TF26) in a later round. Keys and imagery metadata only; no label value is read.

    nice -n 10 python -B scripts/train/lite_r3dec_tf25_pool_projection.py      # CPU, seconds, + 48 STAC searches

**Inputs.**
- The locked TF25 pairs (sha256 checked against entry 23) and the label-free eligibility table. Only the columns
  stratum, target, water body, state and NAIP year are used.
- The pinned planning rule `tf25.mde_icc1` (§23.2): MDE = 1.65 · h · √(n_eff,ref ÷ units). For Secchi, h is 3.98
  at n_eff 92 (row `c1a2d428364e`). The committed effect is 3.5.
- One STAC search per CONUS state for `naip:year` 2026 on the Planetary Computer (limit 1: existence only).

**Outputs (one registry row, `lite_r3dec/tf25_pool_projection`).**
- The pooled units needed for MDE ≤ 3.5, and the new TF26 water bodies that implies.
- TF25's eligible primary Secchi units by NAIP year, and their overlap.
- The MDE for a grid of new TF26 units, and for scenarios built from TF25's per-year yields.
- The CONUS states with any 2026 NAIP item at query time.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "4"                         # lead CPU rule of 2026-12-07
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sentinel.models.lite import runner as R  # noqa: E402

R.cpu_threads(4)

import pandas as pd  # noqa: E402

from sentinel.core import paths  # noqa: E402
from sentinel.core.registry import log_result  # noqa: E402
from sentinel.models.litev2 import r3dec as X  # noqa: E402
from sentinel.models.litev2 import stamp  # noqa: E402
from sentinel.models.litev2 import tf25 as TF  # noqa: E402

PAIRS_SHA = "aed1ff47a03b82a4aa1ed8fab0dddbaf812e2203a3a98eadd847a652cec1345f"     # entry 23 §23.12
TARGET = "secchi"
GRID_NEW_UNITS = (0, 25, 50, 75, 100, 125, 150, 175, 195, 225, 250)
REPEAT_FRACTIONS = (0.0, 0.25, 0.5)
ASSUMPTIONS = [
    "icc 1.0: one independent observation per water body (the pinned A2 planning rule, §23.2)",
    "the same MDE reference (Secchi h 3.98 at n_eff 92, row c1a2d428364e), factor 1.65 and committed effect 3.5",
    "TF26 is built by TF25's pinned rules: strata, every exclusion (including M2 test-role water bodies), 2 km "
    "buffers, label-free eligibility",
    "pooled units are distinct water bodies of the two primary strata; a water body in both counts once",
    "no TF25 or TF26 water body enters any training set before the pooled look",
    "TF26's yield is modelled on TF25's per-NAIP-year yields, less a repeat fraction (water bodies already in TF25)",
    "the floors (>= 200 chips, >= 60 units, >= 40 effective units) are met whenever the MDE floor is met",
]


def stac_2026(log) -> dict:
    found = {}
    for st in TF.CONUS_STATES:
        body = {"collections": ["naip"], "limit": 1, "filter-lang": "cql2-json",
                "filter": {"op": "and", "args": [{"op": "=", "args": [{"property": "naip:year"}, "2026"]},
                                                  {"op": "=", "args": [{"property": "naip:state"}, st]}]},
                "fields": {"include": ["id", "properties.datetime"], "exclude": ["assets", "links", "geometry"]}}
        d = TF._post(body)
        feats = d.get("features", [])
        if feats:
            found[st] = {"example_item": feats[0]["id"],
                         "example_datetime": feats[0].get("properties", {}).get("datetime"),
                         "matched": d.get("numberMatched", (d.get("context") or {}).get("matched"))}
    log(f"NAIP 2026 on the Planetary Computer: {len(found)} CONUS states with >= 1 item: {sorted(found)}")
    return found


def main() -> int:
    stamp.require_stamp("lite_r3dec TF25 pooling projection (keys and imagery metadata only)")
    pin, pin_sha = X.current_codepin()
    X.verify_codepin(pin)
    d = TF.out_dir()
    run_dir = paths.run_dir("lite", "r3dec_tf25_pool_projection")
    cfg = {"target": TARGET, "grid": list(GRID_NEW_UNITS), "repeat_fractions": list(REPEAT_FRACTIONS),
           "mde_ref": TF.MDE_REF[TARGET], "committed_effect": TF.COMMITTED_EFFECT[TARGET], "code_pin_sha256": pin_sha}
    with R.training_run("lite_r3dec/tf25_pool_projection", cfg, run_dir) as run:
        log = lambda m: (print(m, flush=True), run.note(m))[0]  # noqa: E731
        f_pairs = d / "pairs_locked.parquet"
        if TF.sha256_file(f_pairs) != PAIRS_SHA:
            raise SystemExit("pairs_locked.parquet differs from the sha256 pinned in entry 23")
        pairs = pd.read_parquet(f_pairs, columns=["site_id", "item_id", "target", "wb", "stratum", "state",
                                                  "naip_year"])
        el = pd.read_parquet(d / "eligibility.parquet", columns=["request_key", "eligible"])
        ok = set(el.loc[el["eligible"], "request_key"])
        key = pairs["site_id"].astype(str) + "|" + pairs["item_id"].astype(str)
        prim = pairs[key.isin(ok) & (pairs["stratum"] == "test_tf25") & (pairs["target"] == TARGET)]
        units = int(prim["wb"].nunique())
        counted = json.loads((d / "imagery_counts.json").read_text())
        reg_units = counted["cells_eligible_by_stratum"]["test_tf25"][TARGET]["units"]
        if units != reg_units:
            raise SystemExit(f"recomputed primary units {units} differ from the registered {reg_units} (97a71ffa3d85)")
        by_year = {int(y): set(g["wb"]) for y, g in prim.groupby("naip_year")}
        yields = {y: len(s) for y, s in by_year.items()}
        overlap = len(set.intersection(*by_year.values())) if len(by_year) > 1 else 0
        states = {int(y): sorted(g["state"].unique()) for y, g in prim.groupby("naip_year")}
        units_by_state = {f"{y}:{st}": int(g["wb"].nunique()) for (y, st), g in prim.groupby(["naip_year", "state"])}
        mde = lambda u: round(TF.mde_icc1(TARGET, u), 3)  # noqa: E731
        need = next(u for u in range(1, 100000) if TF.mde_icc1(TARGET, u) <= TF.COMMITTED_EFFECT[TARGET])
        new_needed = need - units
        grid = {str(k): {"pooled_units": units + k, "mde_icc1": mde(units + k)}
                for k in sorted({*GRID_NEW_UNITS, new_needed})}
        scenarios = {}
        for y, n in sorted(yields.items()):
            for r in REPEAT_FRACTIONS:
                k = int(round(n * (1 - r)))
                scenarios[f"TF26 like TF25-{y} ({len(states[y])} states, {n} units), repeat {r:.2f}"] = {
                    "new_units": k, "pooled_units": units + k, "mde_icc1": mde(units + k),
                    "reaches_committed_effect": bool(TF.mde_icc1(TARGET, units + k) <= TF.COMMITTED_EFFECT[TARGET])}
        t0 = time.time()
        naip26 = stac_2026(log)
        out = {"target": TARGET, "tf25_primary_units": units, "tf25_mde_icc1": mde(units),
               "pooled_units_needed": need, "new_tf26_units_needed": new_needed,
               "committed_effect": TF.COMMITTED_EFFECT[TARGET], "mde_ref": TF.MDE_REF[TARGET],
               "tf25_units_by_naip_year": yields, "tf25_units_in_both_years": overlap,
               "tf25_states_by_naip_year": states, "tf25_units_by_year_state": units_by_state,
               "grid_new_units": grid, "scenarios": scenarios,
               "naip_2026_states_found": sorted(naip26), "naip_2026_detail": naip26,
               "stac_query_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "stac_seconds": round(time.time() - t0, 1), "assumptions": ASSUMPTIONS,
               "inputs": {"pairs_sha256": PAIRS_SHA, "eligibility": str(d / "eligibility.parquet"),
                          "imagery_counts_row": "97a71ffa3d85", "lock_row": "acf5544ed650"}}
        f = run_dir / "projection.json"
        R.write_json(f, out)
        row = log_result(workstream=X.WS, experiment="lite_r3dec/tf25_pool_projection",
                         model="tf25_plus_tf26_secchi_primary", metric="new_tf26_units_needed_icc1",
                         value=float(new_needed), split="planning only (TF25 keys, label-free eligibility, NAIP "
                         "metadata; no label value)", n=units, target=TARGET, artifacts=[str(f)],
                         notes="Planning projection for the lead (2026-12-08): pooled TF25 + TF26 Secchi primary "
                               "cell, icc 1.0, pinned MDE rule of entry 23 §23.2. No label read.",
                         extra={**X.pre_review_extra(pin, pin_sha), **{k: v for k, v in out.items()
                                                                       if k != "tf25_units_by_year_state"}})
        out["row"] = row["id"]
        R.write_json(f, out)
        run.metric("new_tf26_units_needed", new_needed)
        log(f"TF25 primary Secchi units {units} (MDE {mde(units)}); by NAIP year {yields}, in both {overlap}; "
            f"pooled units needed {need} -> TF26 must add {new_needed}; row {row['id']}")
        for k, v in scenarios.items():
            log(f"  {k}: +{v['new_units']} -> {v['pooled_units']} units, MDE {v['mde_icc1']}")
        log(f"  grid: {({k: v['mde_icc1'] for k, v in grid.items()})}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
