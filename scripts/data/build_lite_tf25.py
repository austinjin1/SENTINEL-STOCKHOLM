# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Build block TF25 for SENTINEL-Lite (project Round 3, Dec 2026; lead rulings part 2 F2). Imagery and keys only.

    python -B scripts/data/build_lite_tf25.py plan            # keys, NAIP 2024-25 catalogue, footprints, strata
    python -B scripts/data/build_lite_tf25.py lock            # writes docs/preregistration/lite_tf25_lock.json
    python -B scripts/data/build_lite_tf25.py chips [--workers 4]   # chips + label-free eligibility + counts

No WQP value column is read by any subcommand (``sentinel.models.litev2.tf25``). Label presence is added later through
M2's ``load_wqp_v2``; label values are read only inside M7's sealed TF25 look. Every subcommand runs inside
``TrainingRun``; registry rows are written only by this script.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "6")

import pandas as pd  # noqa: E402

from sentinel.core import paths, registry  # noqa: E402
from sentinel.core.runlog import TrainingRun  # noqa: E402
from sentinel.models.litev2 import tf25 as T  # noqa: E402

WS = "lite"
CODE_FILES = ["sentinel/models/litev2/tf25.py", "scripts/data/build_lite_tf25.py", "sentinel/models/litev2/p2.py",
              "sentinel/models/litev2/p2_index.py", "sentinel/models/lite/data.py", "sentinel/data/naip.py",
              "sentinel/data/sources/stac.py", "sentinel/models/orbit/split.py", "sentinel/data/reserved.py",
              "sentinel/data/matchups.py", "sentinel/data/chips.py"]


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def code_sha() -> dict:
    return {f: T.sha256_file(paths.REPO_ROOT / f) for f in CODE_FILES}


def cmd_plan(_a) -> None:
    with TrainingRun(WS, "lite_r3dec/tf25_plan", config={"step": "plan", "keys_only": True},
                     plan_ref="docs/plans/round3/LEAD_RULINGS_ROUND3_20261207_part2.md F2",
                     artifacts_dir=str(T.out_dir())) as run:
        pairs, counts, _items = T.build_plan(log)
        pairs.to_parquet(T.out_dir() / "plan_pairs.parquet", index=False)
        counts["cells_primary"] = T.cell_counts(pairs, "test_tf25")
        counts["cells_by_stratum"] = {s: T.cell_counts(pairs, s) for s in sorted(pairs["stratum"].unique())}
        counts["code_sha256"] = code_sha()
        (T.out_dir() / "plan_counts.json").write_text(json.dumps(counts, indent=1, default=str))
        run.metric("pairs", len(pairs))
        log(json.dumps(counts["cells_primary"], indent=1))


def cmd_lock(_a) -> None:
    if T.LOCK_FILE.exists():
        raise SystemExit(f"{T.LOCK_FILE} exists; the lock is written once and never rebuilt")
    with TrainingRun(WS, "lite_r3dec/tf25_lock", config={"step": "lock"},
                     plan_ref="docs/preregistration/lite_round3_amendment.md (entry 23) §TF25",
                     artifacts_dir=str(T.out_dir())) as run:
        pairs = pd.read_parquet(T.out_dir() / "plan_pairs.parquet")
        counts = json.loads((T.out_dir() / "plan_counts.json").read_text())
        pf = T.out_dir() / "pairs_locked.parquet"
        pairs.to_parquet(pf, index=False)
        cat_f = T.out_dir() / "catalogue_light.parquet"
        lab_f = paths.processed("lite_labels") / "labels_national2b.parquet"
        wb = (pairs.drop_duplicates("wb")[["wb", "stratum"]].groupby("stratum")["wb"]
              .apply(lambda s: sorted(map(str, s))).to_dict())
        rec = {
            "track": "lite_tf25", "entry": "lite_round3_amendment.md (entry 23)",
            "rulings": ["docs/plans/round3/LEAD_RULINGS_ROUND3_20261207.md §A2-A3",
                        "docs/plans/round3/LEAD_RULINGS_ROUND3_20261207_part2.md F2, F3, D1",
                        "docs/plans/round3/RESERVATIONS_ROUND3.md (WQP rows dated 2024-01-01 or later)"],
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "labels_read": "none: identifiers, coordinates, site types, HUC8, states and sample dates only",
            "params": {"date_window": [T.DATE_MIN, T.DATE_MAX], "naip_years": list(T.NAIP_YEARS),
                       "window_days": T.WINDOW_D, "target_variables": {k: list(v) for k, v in T.TARGET_VARS.items()},
                       "classes": list(T.CLASSES), "gsd_rule": "0.6 m; native 0.3 m is 2x2 block-averaged",
                       "chip_px": T.CHIP, "water_body_rule": {**T.WB_PARAMS, "flowing_huc8": True, "hydrolakes": True},
                       "buffer_km_from_training_sites": T.BUFFER_KM, "floors": T.FLOORS,
                       "mde_rule": {"factor": T.MDE_FACTOR, "reference": T.MDE_REF,
                                    "formula": "factor * h * sqrt(n_eff_ref / units), icc 1.0 (A2)"},
                       "committed_effect_mdsa": T.COMMITTED_EFFECT,
                       "eligibility": "P2 rule: >= 50 m2 dark-NIR water within 30 m of the site; <= 1% outside image",
                       "primary_estimand": "macro-average over units (water bodies) of per-unit MdSA differences; "
                                           "the natural row-weighted MdSA beside it (A2)"},
            "strata_rule": "test_tf25 primary; dev_tf25, known_tf25, spent4_tf25 descriptive; dropped: Test-N, "
                           "test_time_n, test_p2 water bodies (F2c), M2 orbit-v3 test-role water bodies (F2a), "
                           "primary sites within 2 km of a training site",
            "sources": {"naip_catalogue_light_sha256": T.sha256_file(cat_f),
                        "wqp_partition_sha256": counts.get("wqp_partition_sha256"),
                        "labels_national2b_sha256": T.sha256_file(lab_f),
                        "lite_split_national2b_sha256": T.sha256_file(
                            paths.REPO_ROOT / "docs/preregistration/lite_split_national2b.json"),
                        "lite_p2_lock_sha256": T.sha256_file(paths.REPO_ROOT / "docs/preregistration/lite_p2_lock.json"),
                        "sonde_split_sha256": T.sha256_file(paths.REPO_ROOT / "docs/preregistration/sonde_split.json"),
                        "m6_track_n_stations_sha256": T.sha256_file(
                            paths.REPO_ROOT / "docs/preregistration/hydromet_track_n_stations.json"),
                        "reserved_newsites_sha256": T.sha256_file(
                            paths.REPO_ROOT / "docs/preregistration/sonde_newsites_list.json")},
            "pairs_file": str(pf), "pairs_file_sha256": T.sha256_file(pf), "pairs_frame_sha256": T.sha256_frame(pairs),
            "counts": counts, "water_bodies_by_stratum": wb, "code_sha256": code_sha(),
        }
        T.LOCK_FILE.write_text(json.dumps(rec, indent=1, default=str))
        sha = T.sha256_file(T.LOCK_FILE)
        prim = counts.get("cells_primary", {})
        row = registry.log_result(
            workstream=WS, experiment="lite_r3dec/tf25_lock", model="tf25_lock", metric="n_pairs_locked",
            value=float(len(pairs)), split="prereg", n=int(len(pairs)),
            artifacts=[str(T.LOCK_FILE), str(pf)],
            notes="TF25 lock (imagery and keys only; no label value read). Strata from frozen roles; M2 test-role, "
                  "Test-N, test_time_n and test_p2 water bodies dropped; 4-state spent water bodies descriptive.",
            extra={"lock_sha256": sha, "pairs_file_sha256": rec["pairs_file_sha256"], "cells_primary": prim,
                   "pairs_by_stratum_target": counts.get("pairs_by_stratum_target")})
        run.metric("pairs_locked", len(pairs))
        run.note(f"lock sha256 {sha}; registry row {row['id']}")
        log(f"lock written {T.LOCK_FILE} sha256 {sha}; registry row {row['id']}")


def cmd_chips(a) -> None:
    lock = json.loads(T.LOCK_FILE.read_text())
    pf = Path(lock["pairs_file"])
    if T.sha256_file(pf) != lock["pairs_file_sha256"]:
        raise SystemExit("pairs_locked.parquet differs from the lock")
    with TrainingRun(WS, "lite_r3dec/tf25_chips", config={"step": "chips", "workers": a.workers},
                     plan_ref="docs/preregistration/lite_round3_amendment.md (entry 23) §TF25",
                     artifacts_dir=str(T.chip_store())) as run:
        pairs = pd.read_parquet(pf)
        keep = pairs[~pairs["stratum"].str.startswith("dropped")]
        req = keep.drop_duplicates(["site_id", "item_id"])[["site_id", "item_id", "lon", "lat", "stratum", "wb"]].copy()
        req["request_key"] = req["site_id"].astype(str) + "|" + req["item_id"].astype(str)
        items = T.full_items(sorted(req["item_id"].unique()), log)
        c = T.extract(req, items, workers=a.workers, log=log)
        el = T.eligibility_table()
        el.to_parquet(T.out_dir() / "eligibility.parquet", index=False)
        ok = el[el["eligible"]]["request_key"]
        pe = pairs.assign(request_key=pairs["site_id"].astype(str) + "|" + pairs["item_id"].astype(str))
        pe = pe[pe["request_key"].isin(set(ok))]
        cells = {s: T.cell_counts(pe, s) for s in sorted(pe["stratum"].unique())}
        rec = {"extract": c, "eligible_chips": int(len(ok)), "cells_eligible_by_stratum": cells,
               "note": "keys-level presence (a sample exists in the window); load_wqp_v2 presence replaces it"}
        (T.out_dir() / "imagery_counts.json").write_text(json.dumps(rec, indent=1, default=str))
        row = registry.log_result(
            workstream=WS, experiment="lite_r3dec/tf25_imagery_counts", model="tf25_chips",
            metric="n_eligible_chips", value=float(len(ok)), split="test_tf25 and descriptive strata (keys only)",
            n=int(len(ok)), artifacts=[str(T.out_dir() / "imagery_counts.json")],
            notes="Label-free eligibility counts on the locked TF25 pairs; no label value read.",
            extra={"lock_sha256": T.sha256_file(T.LOCK_FILE), "cells_eligible_by_stratum": cells, "extract": c})
        run.metric("eligible_chips", len(ok))
        run.note(f"registry row {row['id']}")
        log(json.dumps(rec, indent=1, default=str))


def main() -> None:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("plan").set_defaults(fn=cmd_plan)
    sp.add_parser("lock").set_defaults(fn=cmd_lock)
    c = sp.add_parser("chips")
    c.add_argument("--workers", type=int, default=4)
    c.set_defaults(fn=cmd_chips)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
