# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Lock the SENTINEL-Lite round-4 FRESH-S block (version 03, superseding rows deb936ea7590 and fa0e3d415404), keys
only, together with its development analogue VAL-PM7, and audit that FRESH-S is unseen.

Version 03 (lead ruling 02, row 94859ee60225): exclusion 9 (water bodies sharing a 25-km block with a test_time_n
chip: Test-N's pristine status covers test_time_n); VAL-PM7 keeps only pm7_new chips, drops chips sharing a NAIP
tile+date with FRESH-S, and flags chips at sites that also hold a selection-used val/val_n chip.

    python -B scripts/data/build_lite_r4_fresh_lock.py lock     # once; refuses if lock 03 exists
    python -B scripts/data/build_lite_r4_fresh_lock.py audit    # after lock; registers lite_r4/fresh_audit

Rules: ``docs/plans/round4/M7_round4_plan.md`` §5 as fixed by lead ruling 01 (2026-12-15, row ``af45a39b4184``):
B2 (label-source overlap: every label source of every arm, teacher, anchor and comparator, W8 rule), Test-N
adjacency (exclude national test-block water bodies), shared NAIP tile+date (drop), B3a (VAL-PM7 dev analogue),
B3b (2022-23 chips stay in the primary; a <= 2021 stratum is flagged), LAGOS-US LANDSAT subset pre-declared.
Version 01 of this script (sha256 ``df146345…`` in ``lite_r4_fresh_lock.json``) wrote the superseded lock.

Only key and presence columns are read (``sentinel.models.litev2.r4.KEY_COLS``); no ``y_*``, ``cens_*`` or ``lim_*``
column and no WQP value. Both subcommands run inside ``TrainingRun`` and register their rows from this file.
"""

from __future__ import annotations

import argparse
import json
import os
import stat
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from sentinel.core import paths  # noqa: E402
from sentinel.core.registry import log_result  # noqa: E402
from sentinel.core.runlog import TrainingRun  # noqa: E402
from sentinel.models.litev2 import r4 as R  # noqa: E402

WS = "lite"
PLAN = ("docs/plans/round4/M7_round4_plan.md §5; lead rulings 01 (row af45a39b4184) and 02 (row 94859ee60225)")
CODE_FILES = ["sentinel/models/litev2/r4.py", "scripts/data/build_lite_r4_fresh_lock.py",
              "sentinel/models/litev2/tf25.py", "sentinel/models/litev2/p2.py", "sentinel/models/orbit/split.py",
              "sentinel/data/reserved.py", "sentinel/eval/splits.py", "sentinel/models/lite/guard.py",
              "sentinel/models/lite/distill.py"]
TF25_PAIRS = paths.processed("naip_matchups") / "lite_tf25" / "pairs_locked.parquet"
P2_INDEX = paths.processed("naip_matchups") / "lite_p2" / "index.parquet"
LAGOS_LAST_DATE = "2020-12-31"            # LAGOS-US LANDSAT covers 1984-2020, lakes >= 4 ha (Hanly et al. 2025)
TRAIN_ROLES = ("train",)
ALL_LABELLED_ROLES = ("train", "val", "val_n", "test", "test_n", "test_time", "test_time_n")


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def code_sha() -> dict:
    return {f: R.sha256_file(paths.REPO_ROOT / f) for f in CODE_FILES}


def site_exclusions(s: pd.DataFrame, counts: dict, tag: str) -> pd.DataFrame:
    from sentinel.models.litev2 import tf25 as T

    c: dict = {}
    k = T.site_exclusions(s[["site_id"]].drop_duplicates().assign(site_id=lambda d: d["site_id"].astype(str)), c)
    out = R.drop_wb(s, ~s["site_id"].astype(str).isin(set(k["site_id"])), tag, counts)
    counts[tag]["site_counts"] = c
    return out


def m2_test_role(s: pd.DataFrame, counts: dict, tag: str) -> pd.DataFrame:
    from sentinel.models.litev2 import tf25 as T

    return R.drop_wb(s, T.orbit_test_role(s["lat"].to_numpy(float), s["lon"].to_numpy(float)), tag, counts)


def label_sources(s: pd.DataFrame, sources: pd.DataFrame, counts: dict, tag: str) -> pd.DataFrame:
    f = R.label_source_overlap(s, sources)
    bad_sites = set(f.loc[f["overlap"], "site_id"])
    out = R.drop_wb(s, s["site_id"].astype(str).isin(bad_sites), tag, counts)
    counts[tag]["sites_overlap"] = {"same_site_id": int(f["ov_site"].sum()), "within_2km": int(f["ov_dist"].sum()),
                                    "same_lake": int(f["ov_lake"].sum()), "any": int(f["overlap"].sum())}
    return out


def labelled_items(keys: pd.DataFrame, roles: tuple, p2_roles: tuple | None) -> set:
    """NAIP item ids (DOQQ + flight date) of labelled chips of the given national-2b roles (and P2 index roles)."""
    k = R.with_roles(keys, R.chip_roles())
    items = set(k.loc[k["role"].isin(roles), "naip_item_id"].astype(str))
    if p2_roles is not None:
        p2 = pd.read_parquet(P2_INDEX, columns=["naip_item_id", "role"])
        items |= set(p2.loc[p2["role"].isin(p2_roles) if p2_roles else slice(None), "naip_item_id"].astype(str))
    return items


def build(counts: dict, dev_counts: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    from sentinel.models.lite.guard import load_split as load_4state

    keys = R.read_keys()
    roles = R.chip_roles()
    sources_all = R.label_source_points(ALL_LABELLED_ROLES)
    # ---------------- FRESH-S
    s = R.fresh_secchi_lake(keys, roles)
    counts["0_fresh_lake_secchi"] = R.cell(s)
    s = site_exclusions(s, counts, "1_reserved_m1_m6")
    s = m2_test_role(s, counts, "2_m2_orbit_v3_test_role")
    tf = pd.read_parquet(TF25_PAIRS, columns=["site_id", "lat", "lon", "hylak_id"]).drop_duplicates("site_id")
    hy = set(pd.to_numeric(tf["hylak_id"], errors="coerce").dropna().astype("int64"))
    s_hy = pd.to_numeric(s["hylak_id"], errors="coerce").fillna(-1).astype("int64")
    m3 = (s["site_id"].astype(str).isin(set(tf["site_id"].astype(str))).to_numpy()
          | s_hy.isin(hy).to_numpy() | R.within_km(s, tf["lat"], tf["lon"], R.BUFFER_KM))
    s = R.drop_wb(s, m3, "3_tf25_any_stratum", counts)
    rec = __import__("sentinel.models.litev2.p2", fromlist=["load_lock"]).load_lock()
    p2 = pd.DataFrame([{"lat": x["lat"], "lon": x["lon"]} for w in rec["water_bodies"] for x in w["sites"]])
    s = R.drop_wb(s, R.within_km(s, p2["lat"], p2["lon"], R.BUFFER_KM), "4_p2_2km", counts)
    br = R.block_roles()
    blk = s["national2b_wb"].map(R.wb_blocks(s))
    four = br["lite_split.json"]
    s = R.drop_wb(s, blk.isin({b for b, r in four.items() if r == "test"}).to_numpy(), "5_4state_test_blocks", counts)
    s = label_sources(s, sources_all, counts, "6_B2_label_sources_w8")
    blk = s["national2b_wb"].map(R.wb_blocks(s))
    nat_test = {b for f in R.SPLIT_FILES[1:] for b, r in br[f].items() if r == "test"}
    s = R.drop_wb(s, blk.isin(nat_test).to_numpy(), "7_testN_adjacency_national_test_blocks", counts)
    shared = labelled_items(keys, ALL_LABELLED_ROLES, ())
    s = R.drop_chips(s, s["naip_item_id"].astype(str).isin(shared).to_numpy(), "8_shared_tile_date_chips", counts)
    k_roles = R.with_roles(keys, roles)
    ttn = k_roles[k_roles["role"] == "test_time_n"]
    ttn_wb = ttn.groupby("national2b_wb").agg(lat=("lat", "mean"), lon=("lon", "mean"))
    ttn_blocks = (set(map(str, R.spatial_blocks(ttn["lat"].to_numpy(float), ttn["lon"].to_numpy(float), R.BLOCK_KM)))
                  | set(map(str, R.spatial_blocks(ttn_wb["lat"].to_numpy(float), ttn_wb["lon"].to_numpy(float),
                                                  R.BLOCK_KM))))
    blk = s["national2b_wb"].map(R.wb_blocks(s)).astype(str)
    s = R.drop_wb(s, blk.isin(ttn_blocks).to_numpy(), "9_test_time_n_adjacency", counts)
    s = s.copy()
    blk = s["national2b_wb"].map(R.wb_blocks(s)).astype(str)
    any_role = {}
    for f in R.SPLIT_FILES:
        for b, r in br[f].items():
            any_role.setdefault(str(b), set()).add(r)
    s["block25"] = blk
    s["block_roles"] = blk.map(lambda b: ",".join(sorted(any_role.get(b, {"none"}))))
    s["in_4state_block"] = blk.isin(set(map(str, four))).to_numpy()
    s["stratum_le2021"] = s["naip_year"].astype(int) <= 2021
    s["lagos_subset"] = (pd.to_numeric(s["hylak_id"], errors="coerce").notna()
                         & (pd.to_datetime(s["sample_date"]) <= pd.Timestamp(LAGOS_LAST_DATE)))
    # ---------------- VAL-PM7 (dev analogue; training label sources only)
    d = R.valpm7_secchi_lake(keys, roles)
    dev_counts["0_valpm7_raw"] = R.cell(d)
    d = site_exclusions(d, dev_counts, "1_reserved_m1_m6")
    d = m2_test_role(d, dev_counts, "2_m2_orbit_v3_test_role")
    d = label_sources(d, R.label_source_points(TRAIN_ROLES), dev_counts, "3_training_label_sources_w8")
    train_items = labelled_items(keys, TRAIN_ROLES, ("train_p2",))
    d = R.drop_chips(d, d["naip_item_id"].astype(str).isin(train_items).to_numpy(), "4_shared_tile_date_train",
                     dev_counts)
    near = R.within_km(d, s["lat"], s["lon"], R.BUFFER_KM) | d["national2b_wb"].isin(set(s["national2b_wb"])).to_numpy()
    d = R.drop_wb(d, near, "5_fresh_s_2km", dev_counts)
    d = R.drop_chips(d, d["naip_item_id"].astype(str).isin(set(s["naip_item_id"].astype(str))).to_numpy(),
                     "6_shared_tile_date_fresh_s", dev_counts).copy()
    d["stratum_le2021"] = d["naip_year"].astype(int) <= 2021
    val_sites = set(k_roles.loc[k_roles["role"].isin(["val", "val_n"]), "site_id"].astype(str))
    d["site_has_val_chip"] = d["site_id"].astype(str).isin(val_sites).to_numpy()
    return s, d


def cmd_lock(_a) -> None:
    if R.LOCK_FILE.exists() or R.keys_path().exists() or R.dev_keys_path().exists():
        raise SystemExit(f"{R.LOCK_FILE} (or its keys) exists; the lock is written once and never rebuilt")
    with TrainingRun(WS, "lite_r4/fresh_lock", config={"step": "lock_03", "keys_only": True}, plan_ref=PLAN,
                     artifacts_dir=str(R.out_dir())) as run:
        counts, dev_counts = {}, {}
        s, d = build(counts, dev_counts)
        cols = ["naip_chip_id", "site_id", "national2b_wb", "hylak_id", "lat", "lon", "state", "naip_item_id",
                "naip_date", "naip_year", "sample_date", "block25", "block_roles", "in_4state_block",
                "stratum_le2021", "lagos_subset"]
        s[cols].sort_values("naip_chip_id").reset_index(drop=True).to_parquet(R.keys_path(), index=False)
        dcols = ["naip_chip_id", "site_id", "national2b_wb", "hylak_id", "lat", "lon", "state", "naip_item_id",
                 "naip_date", "naip_year", "sample_date", "stratum_le2021", "site_has_val_chip"]
        d[dcols].sort_values("naip_chip_id").reset_index(drop=True).to_parquet(R.dev_keys_path(), index=False)
        strata = {"le2021 (descriptive, B3b)": R.cell(s[s["stratum_le2021"]]),
                  "2022_23": R.cell(s[~s["stratum_le2021"]]),
                  "outside_all_4state_blocks (sensitivity)": R.cell(s[~s["in_4state_block"]]),
                  "lagos_subset (HydroLAKES id, sample <= 2020-12-31)": R.cell(s[s["lagos_subset"]])}
        rec = {
            "block": "FRESH-S (SENTINEL-Lite round 4), lock 03", "supersedes": R.SUPERSEDED_LOCKS,
            "status": "LOCKED, keys only; not a test block until the lead's stamp of the round-4 amendment",
            "plan": PLAN, "written_by": "M7", "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "label_values_read": False, "columns_read": R.KEY_COLS,
            "definition": "national-2b lake/reservoir chips with n_secchi > 0 in water bodies whose every chip is "
                          "'excluded' (lite_split_national2b.json), minus exclusions 1-9 (counts)",
            "exclusions": {
                "1": "reserved 729 sonde sites, M1 sonde_split test sites, M6 Track-N test stations",
                "2": "water bodies holding a site whose M2 orbit-v3 role is test",
                "3": "water bodies with a site equal to, sharing a HydroLAKES id with, or <= 2 km from any TF25 "
                     "locked site of any stratum",
                "4": "water bodies <= 2 km from a P2 lock site",
                "5": "water bodies in a 4-state test-role 25-km block (spent Test-A geography)",
                "6": "B2: water bodies with a site overlapping, by the W8 rule (same site id, <= 2 km, same lake), "
                     "any label source: national-2b sites of every labelled role, P2 lock sites, and the training "
                     "rows of every Lite-safe teacher (" + ", ".join(R.TEACHER_SEEN) + ")",
                "7": "Test-N adjacency: water bodies in a test-role 25-km block of the national-1, -2 or -2b split",
                "8": "chips sharing a NAIP item (DOQQ + flight date) with any labelled national-2b chip",
                "9": "water bodies in a 25-km block holding a test_time_n chip (by chip or by its water body's mean "
                     "location); lead ruling 02: Test-N's pristine status covers test_time_n"},
            "label_sources_note": "Clay v1.5 (C2) and the ImageNet DenseNet121 were pretrained without water-quality "
                                  "labels; they add no label source. Imagery-only overlaps are disclosed in the audit.",
            "params": {"buffer_km": R.BUFFER_KM, "block_km": R.BLOCK_KM, "target": "secchi",
                       "window": "±7 d (frozen national-2b pm7 construction); FRESH-S labels are 2-7 d from the image",
                       "unit": "national2b_wb",
                       "estimand": "A2 macro over water bodies (primary) + natural row-weighted beside it",
                       "committed_effect_secchi": 3.5, "lagos_last_date": LAGOS_LAST_DATE},
            "inputs_sha256": {"labels_national2b.parquet": R.sha256_file(R.labels_path()),
                              **{f: R.sha256_file(R.PREREG / f) for f in R.SPLIT_FILES},
                              "lite_tf25/pairs_locked.parquet": R.sha256_file(TF25_PAIRS),
                              "lite_p2/index.parquet": R.sha256_file(P2_INDEX),
                              "lite_p2_lock.json": R.sha256_file(R.PREREG / "lite_p2_lock.json"),
                              "sonde_split.json": R.sha256_file(R.PREREG / "sonde_split.json"),
                              "hydromet_track_n_stations.json": R.sha256_file(R.PREREG / "hydromet_track_n_stations.json"),
                              **{t: R.sha256_file(paths.run_dir("lite", Path(t).parent.name) / Path(t).name)
                                 for t in R.TEACHER_SEEN}},
            "code_sha256": code_sha(),
            "counts": counts, "primary": R.cell(s), "strata": strata,
            "primary_by_year": {int(k): int(v) for k, v in s["naip_year"].value_counts().sort_index().items()},
            "primary_states": int(s["state"].nunique()),
            "keys_file": str(R.keys_path()), "keys_sha256": R.sha256_file(R.keys_path()),
            "chip_ids_sha256": R.sha256_ids(s["naip_chip_id"]),
            "water_bodies_sha256": R.sha256_ids(s["national2b_wb"].unique()),
            "dev_analogue": {"name": "VAL-PM7", "rule": "lead rulings 01 B3a and 02: pm7_new 'excluded' lake-Secchi "
                             "chips in water bodies whose non-excluded chips are all val/val_n; minus reserved, M2 "
                             "test-role, W8 overlap with TRAINING label sources, chips sharing a NAIP item with a "
                             "training chip, anything <= 2 km of FRESH-S, and chips sharing a NAIP item with FRESH-S. "
                             "Development data: its labels may be read. Disclosed: chips at sites that also hold a "
                             "selection-used val/val_n chip (site_has_val_chip); the subset without them is reported.",
                             "counts": dev_counts, "cell": R.cell(d),
                             "le2021": R.cell(d[d["stratum_le2021"]]),
                             "site_has_val_chip": R.cell(d[d["site_has_val_chip"]]),
                             "no_val_site_subset": R.cell(d[~d["site_has_val_chip"]]),
                             "chips_per_unit": round(len(d) / max(d["national2b_wb"].nunique(), 1), 4),
                             "fresh_s_chips_per_unit": round(len(s) / max(s["national2b_wb"].nunique(), 1), 4),
                             "keys_file": str(R.dev_keys_path()), "keys_sha256": R.sha256_file(R.dev_keys_path()),
                             "chip_ids_sha256": R.sha256_ids(d["naip_chip_id"])},
        }
        R.LOCK_FILE.write_text(json.dumps(rec, indent=1, default=str))
        for p in (R.LOCK_FILE, R.keys_path(), R.dev_keys_path()):
            os.chmod(p, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
        lsha = R.sha256_file(R.LOCK_FILE)
        row = log_result(workstream=WS, experiment="lite_r4/fresh_lock", model="fresh_s_lock_03",
                         metric="n_chips_locked", value=float(len(s)), n=int(len(s)), target="secchi",
                         split="FRESH-S keys (no label value read)",
                         artifacts=[str(R.LOCK_FILE), str(R.keys_path()), str(R.dev_keys_path())],
                         supersedes="fa0e3d415404",
                         notes="Round-4 FRESH-S keys-only lock 03 (lead rulings 01 and 02: B2, Test-N and "
                               "test_time_n adjacency, shared tile+date, VAL-PM7 pm7_new, strata); supersedes "
                               "fa0e3d415404 and deb936ea7590; not a test block until the lead's stamp",
                         extra={"lock_sha256": lsha, "keys_sha256": rec["keys_sha256"],
                                "chip_ids_sha256": rec["chip_ids_sha256"], "primary": rec["primary"],
                                "strata": strata, "counts": counts, "dev_analogue": rec["dev_analogue"],
                                "label_values_read": False, "pre_review": True, "written_by": "M7"})
        run.metric("primary_chips", len(s))
        run.metric("primary_units", rec["primary"]["units"])
        log(json.dumps({"lock": str(R.LOCK_FILE), "sha256": lsha, "row": row["id"], "primary": rec["primary"],
                        "strata": strata, "dev": rec["dev_analogue"]["cell"]}, indent=1))


def chip_centres(p: Path) -> pd.DataFrame:
    """lat/lon of every chip centre of an imagery index (keys only)."""
    import pyarrow.parquet as pq
    from pyproj import Transformer

    names = pq.read_schema(p).names
    if {"lat", "lon"} <= set(names):
        return pd.read_parquet(p, columns=["lat", "lon"]).dropna()
    d = pd.read_parquet(p, columns=["chip_crs", "chip_left", "chip_top", "gsd_m"]).dropna()
    out = []
    for crs, g in d.groupby("chip_crs"):
        x = g["chip_left"].to_numpy(float) + 128 * g["gsd_m"].to_numpy(float)
        y = g["chip_top"].to_numpy(float) - 128 * g["gsd_m"].to_numpy(float)
        lon, lat = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(x, y)
        out.append(pd.DataFrame({"lat": lat, "lon": lon}))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["lat", "lon"])


def cmd_audit(_a) -> None:
    from sentinel.eval.splits import nearest_distance_km

    with TrainingRun(WS, "lite_r4/fresh_audit", config={"step": "audit_03", "keys_only": True}, plan_ref=PLAN,
                     artifacts_dir=str(R.out_dir())) as run:
        L = R.load_lock()
        lk = L["keys"]
        dev = R.load_dev_analogue()
        ids = set(lk["naip_chip_id"].astype(str))
        res: dict = {"lock": R.LOCK_FILE.name, "lock_sha256": R.sha256_file(R.LOCK_FILE)}
        for f in R.SPLIT_FILES:
            sp = json.loads((R.PREREG / f).read_text())
            cr = {str(k): v for k, v in (sp.get("chip_role") or {}).items()}
            hit = [cr[i] for i in ids if i in cr]
            res[f"split_{f}"] = {"n_role_keys": len(cr), "locked_present": len(hit),
                                 "locked_non_excluded": int(sum(r != "excluded" for r in hit))}
        n_scan, n_hit = 0, 0
        with open(paths.REPO_ROOT / "results" / "registry.jsonl") as fh:
            for line in fh:
                if '"lite' not in line and "M7-lite" not in line:
                    continue
                r = json.loads(line)
                if r.get("workstream") not in ("lite", "M7-lite"):
                    continue
                n_scan += 1
                sp = str(r.get("split", "")).lower()
                if ("excluded" in sp or "fresh" in sp) and r.get("experiment") not in ("lite_r4/fresh_lock",
                                                                                         "lite_r4/fresh_audit"):
                    n_hit += 1
        res["registry"] = {"lite_rows_scanned": n_scan, "rows_scored_on_excluded_or_fresh": n_hit}
        # B2: every label source of every arm, teacher, anchor and comparator (W8 rule)
        try:
            res["label_sources_w8"] = R.assert_sources_clean()
        except R.R4Error as e:
            res["label_sources_w8"] = f"FAIL: {e}"
        keys = R.read_keys()
        role = keys["naip_chip_id"].astype(str).map(R.chip_roles())
        used = keys[role.isin(["train", "val", "val_n"])]
        for name, tab in (("national2b_train_val", used[["naip_chip_id", "site_id", "national2b_wb", "hylak_id",
                                                           "lat", "lon"]]),
                          ("VAL-PM7", dev[["naip_chip_id", "site_id", "national2b_wb", "hylak_id", "lat", "lon"]])):
            try:
                R.assert_disjoint(tab, name)
                res[f"disjoint_{name}"] = True
            except R.R4Error as e:
                res[f"disjoint_{name}"] = f"FAIL: {e}"
        items = set(keys.loc[role != "excluded", "naip_item_id"].astype(str))
        res["shared_tile_date_chips"] = int(lk["naip_item_id"].astype(str).isin(items).sum())
        s = lk.drop_duplicates("site_id")
        for name in ("ssl", "lite_wmae"):
            p = paths.processed("naip_chips") / name / "index.parquet"
            ix = chip_centres(p)
            dd = np.asarray(nearest_distance_km(s["lat"].to_numpy(float), s["lon"].to_numpy(float),
                                                ix["lat"].to_numpy(float), ix["lon"].to_numpy(float)))
            res[f"imagery_overlap_{name}"] = {"corpus_chips": int(len(ix)), "locked_sites": int(len(s)),
                                              "sites_within_0p11km": int((dd <= 0.11).sum()),
                                              "sites_within_2km": int((dd <= 2.0).sum())}
        clean = (all(v["locked_non_excluded"] == 0 for k, v in res.items() if k.startswith("split_"))
                 and n_hit == 0 and isinstance(res["label_sources_w8"], dict)
                 and res["disjoint_national2b_train_val"] is True and res["disjoint_VAL-PM7"] is True
                 and res["shared_tile_date_chips"] == 0)
        res["label_side_clean"] = bool(clean)
        (R.out_dir() / "audit_03.json").write_text(json.dumps(res, indent=1, default=str))
        row = log_result(workstream=WS, experiment="lite_r4/fresh_audit", model="fresh_s_audit_03",
                         metric="label_side_clean", value=float(clean), split="FRESH-S keys (no label value read)",
                         artifacts=[str(R.out_dir() / "audit_03.json")], supersedes="077969367fd3",
                         notes="Round-4 FRESH-S audit of lock 03 (lead rulings 01-02): splits, registry, every label "
                               "source (W8), dev disjointness, shared tile+date; imagery-only overlaps disclosed",
                         extra={**res, "label_values_read": False, "pre_review": True, "written_by": "M7"})
        run.metric("label_side_clean", float(clean))
        log(json.dumps({"row": row["id"], **res}, indent=1, default=str))


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("lock").set_defaults(fn=cmd_lock)
    sub.add_parser("audit").set_defaults(fn=cmd_audit)
    a = ap.parse_args()
    a.fn(a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
