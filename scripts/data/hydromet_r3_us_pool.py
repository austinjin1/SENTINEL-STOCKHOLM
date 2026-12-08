#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""M6 round 3: the US common pool (round-3 amendment §2.3, §4, §5.1; ``configs/hydromet_sota/r3/round3_config.json``
``pool_us``). Location and static tables only; counts only.

    python -B scripts/data/hydromet_r3_us_pool.py

The pool's rows, labels and site-cell forcing are those of the **pinned arch-v2 pool**
(``gso_mt.data.load_v2_train(grab=True, require_pins=True)``; ``configs/hydromet_sota/v2/pins.json``). This script
fixes, and pins, what round 3 changes about it:

* **locations kept:** every pool location (FINAL train-role sonde sites, lever new-USGS fit sites, Tier-1 grab
  stations) whose nearest RiverATLAS reach lies within 1 km (ruling E-4; symmetric with England);
* **LORO region:** every location takes the fold of its FINAL basin group (the frozen fold file's own rule; review
  of code-pin v2, F1; the first builds used a HUC2 rule that split the merged group 0712 across R3 and R4);
* **statics:** the 40 RiverATLAS attributes of the round-3 schema (no lat/lon) and ``elev_m`` = ``ele_mt_cav``;
  latitude is kept in the location table for the solar channels only;
* **DO rows dropped** at sites whose daily DO statistics come from different sensors on any day (review W6; detected
  from the ``do_mgl_*_ts`` series-id columns of ``processed/sonde_daily``; no value read);
* **grab cross-organisation duplicates:** same date and value at another kept grab station within 100 m. The later
  key in sort order is flagged and its grab rows are dropped by the round-3 loader. Values are compared only for
  equality.

Writes ``processed/hydromet_r3_pool/{locations,statics_riveratlas,grab_duplicates}.parquet``,
``CONTENT_PINS.json`` and the manifest ``hydromet_r3_pool``.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


def _sha(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _hav_m(lat1, lon1, lat2, lon2):
    r = 6371008.8
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp, dl = p2 - p1, np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


def main() -> int:
    from sentinel.core import paths
    from sentinel.core.manifest import write_manifest
    from sentinel.core.runlog import TrainingRun
    from sentinel.hydromet_sota.gso_mt import data as VD
    from sentinel.hydromet_sota.r3 import guards as G
    from sentinel.models.hydromet import tracks as TR

    G.install_open_guard()
    cfg = json.loads((paths.REPO_ROOT / "configs/hydromet_sota/r3/round3_config.json").read_text())
    static_cols = list(cfg["schema"]["static"])
    folds = TR.load_folds()
    if folds["sha256"] != cfg["loro_dev"]["folds_body_sha256"]:
        raise SystemExit("track-R fold file is not the pinned one")
    # (the region rule below uses the FINAL group's fold; the HUC2 map is no longer used)
    out = paths.PROCESSED / "hydromet_r3_pool"
    t0 = time.time()
    with TrainingRun("M6-hydromet", "hydromet_round3/us_pool_build", config={"config_version": cfg["version"]},
                     data=["hydromet_sota_v2 pinned pool", "riveratlas_us_sites", "sonde_daily series ids"],
                     plan_ref="hydromet_round3_amendment.md §2.3, §4", iteration="round3", artifacts_dir=str(out)) as run:
        v2 = VD.load_v2_train(grab=True, require_pins=True)
        sites = list(v2.data.sites)
        kind = np.array(["?"] * len(sites), dtype=object)
        kind[np.r_[v2.final_fit_idx, v2.inner_idx].astype(int)] = "final_sonde"
        lever = np.setdiff1d(v2.fit_idx, v2.final_fit_idx)
        kind[lever.astype(int)] = "lever_usgs"
        kind[np.r_[v2.grab_fit_idx, v2.grab_inner_idx].astype(int)] = "grab"
        if (kind == "?").any():
            raise SystemExit(f"{int((kind == '?').sum())} pool locations of unknown kind")
        loc = pd.DataFrame({"site": sites, "kind": kind, "basin_group": np.asarray(v2.data.basin_group, str)})
        loc["arch_v2_set"] = "fit"
        loc.loc[v2.inner_idx, "arch_v2_set"] = "inner"
        loc.loc[v2.grab_inner_idx, "arch_v2_set"] = "grab_inner"
        loc.loc[v2.grab_fit_idx, "arch_v2_set"] = "grab_fit"
        loc["rkey"] = np.where(loc["site"].str.startswith("WQP:"), loc["site"],
                               np.where(loc["site"].str.startswith("USGS-"), loc["site"], "USGS-" + loc["site"]))
        ra = G.guarded_read_parquet(paths.PROCESSED / "hydromet_sota" / "riveratlas_us_sites.parquet")
        ra = ra.drop_duplicates("site_key").set_index("site_key")
        missing_cols = [c for c in static_cols + ["ele_mt_cav"] if c not in ra.columns]
        if missing_cols:
            raise SystemExit(f"RiverATLAS table lacks {missing_cols}")
        loc["snap_m"] = loc["rkey"].map(ra["snap_m"])
        loc["hyriv_id"] = loc["rkey"].map(ra["HYRIV_ID"])
        st = v2.data.static
        loc["lat"] = st["lat"].to_numpy() if "lat" in st.columns else np.nan
        loc["lon"] = st["lon"].to_numpy() if "lon" in st.columns else np.nan
        # LORO region (independent review of code-pin v2, F1, 2026-12-07): every location takes the fold of its FINAL
        # basin group, the fold file's own rule (no FINAL group straddles folds). The first builds took a grab
        # station's region from its group label's first two digits and a lever site's from its own HUC4, which split
        # the merged group 0712 across R3 and R4 and let fold R4 train on held-out-region rows.
        split = json.loads((paths.REPO_ROOT / "docs" / "preregistration" / "sonde_split.json").read_text())
        group_fold = {}
        for s, f in folds["fold_of"].items():
            g = split["basin_group"].get(s)
            if g is not None and group_fold.setdefault(str(g), f) != f:
                raise SystemExit(f"FINAL basin group {g} straddles folds: the group rule does not apply")
        loc["region"] = [group_fold.get(str(g)) for g in loc["basin_group"]]
        fin = loc["kind"] == "final_sonde"
        own = loc.loc[fin, "site"].map(folds["fold_of"])
        if not (own.isna() | (own == loc.loc[fin, "region"])).all():
            raise SystemExit("a FINAL site's own fold differs from its group's fold")
        loc["keep"] = (loc["snap_m"] <= 1000.0) & loc["region"].notna()
        loc["drop_reason"] = np.where(loc["snap_m"].isna() | (loc["snap_m"] > 1000.0), "no RiverATLAS reach within 1 km",
                                      np.where(loc["region"].isna(), "no LORO region", ""))
        # DO mixed-sensor sites (metadata only). NWIS gives each statistic its own ts_id, so the sensor of a series is
        # its loc_web_ds in the DV series catalog; a site is mixed if, on any day, its DO statistics map to more than
        # one loc_web_ds (review W6). The first build compared raw ts_ids and flagged every multi-statistic site.
        tb_train = split["time_blocks"]["train"]
        catp = paths.RAW / "usgs_dv" / "dv_series_catalog.parquet"
        cat = G.guarded_read_parquet(catp, columns=["site_no", "parm_cd", "ts_id", "loc_web_ds"])
        cat = cat[cat["parm_cd"].astype(str) == "00300"]
        sensor = dict(zip(cat["ts_id"].astype(str), cat["loc_web_ds"].fillna("").astype(str).str.strip()))
        mixed = []
        for s in loc.loc[loc["kind"] != "grab", "site"]:
            f = paths.PROCESSED / "sonde_daily" / "sites" / f"{s.replace('USGS-', '')}.parquet"
            if not f.exists():
                continue
            G.assert_allowed_path(f)
            names = pq.read_schema(f).names
            cols = [c for c in ("do_mgl_mean_ts", "do_mgl_min_ts", "do_mgl_max_ts") if c in names]
            if len(cols) < 2:
                continue
            # the split's train block only, inside the scan (review F7: the first builds read series ids on every
            # date, val block and the pre-train-block spin-up years included)
            ts = pd.read_parquet(f, columns=cols, filters=[("date", ">=", pd.Timestamp(tb_train[0])),
                                                            ("date", "<=", pd.Timestamp(tb_train[1]))])
            ts = ts.dropna(how="any").drop_duplicates()
            if not len(ts):
                continue
            lab = ts.apply(lambda col: col.map(lambda t: sensor.get(str(int(t)) if pd.notna(t) else "", "?")))
            if (lab.nunique(axis=1) > 1).any():
                mixed.append(s)
        loc["do_mixed_sensor"] = loc["site"].isin(mixed)
        # grab duplicates across organisations (equality of date and value only; within 100 m)
        gi = loc.index[(loc["kind"] == "grab") & loc["keep"]]
        inst = G.guarded_read_parquet(paths.PROCESSED / "hydromet_sota_v2" / "grab_inst.parquet",
                                      columns=["station_key", "date", "var", "value"])
        inst = inst[inst["station_key"].isin(set(loc.loc[gi, "site"]))]
        inst = inst[inst.duplicated(["date", "var", "value"], keep=False)]     # only rows that can be duplicates
        pos = loc.loc[gi, ["site", "lat", "lon"]].set_index("site")
        dups = []
        for (d, var, val), g in inst.groupby(["date", "var", "value"], sort=False):
            if len(g) < 2:
                continue
            keys = sorted(g["station_key"].unique())
            for i, a in enumerate(keys):
                for b in keys[i + 1:]:
                    if _hav_m(pos.at[a, "lat"], pos.at[a, "lon"], pos.at[b, "lat"], pos.at[b, "lon"]) <= 100.0:
                        dups.append({"kept": a, "dropped": b, "date": d, "var": var})
        dup = pd.DataFrame(dups, columns=["kept", "dropped", "date", "var"])
        statics = ra.reindex(loc.loc[loc["keep"], "rkey"])[static_cols].copy()
        statics.insert(0, "elev_m", ra.reindex(loc.loc[loc["keep"], "rkey"])["ele_mt_cav"].to_numpy())
        statics.index = loc.loc[loc["keep"], "site"].to_numpy()
        statics.index.name = "site"
        out.mkdir(parents=True, exist_ok=True)
        loc.to_parquet(out / "locations.parquet", index=False)
        statics.reset_index().to_parquet(out / "statics_riveratlas.parquet", index=False)
        dup.to_parquet(out / "grab_duplicates.parquet", index=False)
        k = loc[loc["keep"]]
        counts = {
            "pool_locations": int(len(loc)), "kept": int(len(k)),
            "kept_by_kind": k["kind"].value_counts().to_dict(),
            "dropped_by_reason": loc.loc[~loc["keep"], "drop_reason"].value_counts().to_dict(),
            "kept_final_sonde_by_region": k[k["kind"] == "final_sonde"]["region"].value_counts().to_dict(),
            "kept_by_region": k["region"].value_counts().to_dict(),
            "do_mixed_sensor_sites": int(loc["do_mixed_sensor"].sum()),
            "grab_duplicate_pairs": int(len(dup)),
            "grab_stations_with_dropped_rows": int(dup["dropped"].nunique()) if len(dup) else 0,
            "static_cells_missing": int(statics.isna().sum().sum()),
            "minutes": round((time.time() - t0) / 60, 2)}
        pins = {n: _sha(out / n) for n in ("locations.parquet", "statics_riveratlas.parquet", "grab_duplicates.parquet")}
        pins.update({"v2_pins_json": _sha(paths.REPO_ROOT / "configs/hydromet_sota/v2/pins.json"),
                     "riveratlas_us_sites": _sha(paths.PROCESSED / "hydromet_sota" / "riveratlas_us_sites.parquet"),
                     "round3_config": _sha(paths.REPO_ROOT / "configs/hydromet_sota/r3/round3_config.json"),
                     "track_r_folds_body": folds["sha256"]})
        (out / "CONTENT_PINS.json").write_text(json.dumps(pins, indent=1))
        write_manifest("hydromet_r3_pool", files=[out / n for n in ("locations.parquet", "statics_riveratlas.parquet",
                                                                    "grab_duplicates.parquet", "CONTENT_PINS.json")],
                       sources=["pinned arch-v2 pool (configs/hydromet_sota/v2/pins.json)",
                                "RiverATLAS v1.0 US subset (processed/hydromet_sota/riveratlas_us_sites.parquet)"],
                       description="M6 round-3 US common pool: kept locations, LORO regions, RiverATLAS statics, "
                                   "DO mixed-sensor flags and grab duplicate pairs.",
                       license="USGS/WQP public domain; RiverATLAS CC BY 4.0", synthetic=False, stats=counts)
        run.metric("kept", counts["kept"])
        print(json.dumps(counts, indent=1, default=str))
        print(json.dumps(pins, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
