#!/usr/bin/env python3
# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Lock of the M2 Test-L block: a frozen row-id list and its sha256 (round 3; RESERVATIONS_ROUND3.md; lead ruling
part 2, E4).

**Keys only.** The script reads only key and metadata columns (ids, site, coordinates, date, sensor, QC flag, region,
source) and the per-target same-day *count* columns ``*_n_same_day``. No label value is read, and the label value
columns are never loaded. Frozen split-v3 roles are assigned in memory; the shared lake-assignment cache is read and
never written.

**Test-L** = AquaCorr-Global Landsat (L5/L7/L8/L9) matchup rows that are all of the following:
- passed QC;
- US CONUS;
- in-lake and not buffer-excluded;
- at **test-role** water bodies of orbit split v3;
- dated ≤ 2023-12-31.

Rows are excluded (keys only) when:
1. **same day as an S2 matchup:** the site-date also has an AquaCorr Sentinel-2 row of the same site_id, or the row
   lies within 100 m of a WQP S2 matchup site-date (``s2_wqp_matchups{,_hist,_2026}``). No label is counted in two
   tracks;
2. **NLA 2022 (M5-X X-L):** the row is dated in 2022 and lies within 100 m of an NLA 2022 site, or its site_id names
   NARS / NLA;
3. **GLORIA:** the row comes from GLORIA (the pretraining corpus);
4. **reserved M1 sonde site:** the row lies within 100 m of one of the 729 sites in ``sonde_newsites_list.json``.

Outputs:
- the id list ``docs/preregistration/orbit_testL_ids_20261207.txt`` (sorted ``matchup_id``, one per line);
- the lock record ``docs/preregistration/orbit_testL_lock_20261207.json``, which holds the definition, the exclusion
  counts, the per-target counts (rows, water bodies, role blocks) and the sha256 of every input and output;
- one registry row (``orbit_round3/testL_lock``), written from this file inside ``TrainingRun``.

    python -B scripts/data/orbitv3_testL_lock.py [--no-register]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "4"
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from sentinel.core import paths  # noqa: E402
from sentinel.core.runlog import TrainingRun  # noqa: E402
from sentinel.data.sources import hydrolakes as H  # noqa: E402
from sentinel.models.orbit import split as SP  # noqa: E402

TAG = "20261207"
PRE = paths.REPO_ROOT / "docs" / "preregistration"
IDS_OUT = PRE / f"orbit_testL_ids_{TAG}.txt"
LOCK_OUT = PRE / f"orbit_testL_lock_{TAG}.json"
AQUACORR = paths.PROCESSED / "aquacorr_global" / "aquacorr_matchups.parquet"
WQP_SETS = ("s2_wqp_matchups", "s2_wqp_matchups_hist", "s2_wqp_matchups_2026")
NLA22 = paths.RAW / "nars" / "nla22" / "nla22_siteinfo.csv"
SONDE = PRE / "sonde_newsites_list.json"
LANDSAT = ("L5", "L7", "L8", "L9")
S2 = ("S2A", "S2B")
END = pd.Timestamp("2023-12-31")
RADIUS_M = 100.0
KEY_COLS = ["matchup_id", "site_id", "lat", "lon", "date_insitu", "sensor", "passed_qc", "region", "source",
            "chla_n_same_day", "sdd_n_same_day", "tss_n_same_day", "turbidity_n_same_day"]
log = lambda *a: print(*a, flush=True)  # noqa: E731


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        while b := fh.read(1 << 20):
            h.update(b)
    return h.hexdigest()


def xyz(lat, lon) -> np.ndarray:
    la, lo = np.radians(np.asarray(lat, float)), np.radians(np.asarray(lon, float))
    return np.c_[np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)] * 6_371_008.8


def near_any(lat, lon, ref_lat, ref_lon, r=RADIUS_M) -> np.ndarray:
    from scipy.spatial import cKDTree

    if not len(ref_lat):
        return np.zeros(len(lat), bool)
    d, _ = cKDTree(xyz(ref_lat, ref_lon)).query(xyz(lat, lon), k=1)
    return d <= r


def near_same_date(lat, lon, dates, ref_lat, ref_lon, ref_dates, r=RADIUS_M) -> np.ndarray:
    """True where a reference point lies within r on the same date (per-date KD-trees)."""
    from scipy.spatial import cKDTree

    out = np.zeros(len(lat), bool)
    ref = pd.DataFrame({"lat": ref_lat, "lon": ref_lon, "d": ref_dates})
    q = pd.DataFrame({"lat": lat, "lon": lon, "d": dates, "i": np.arange(len(lat))})
    for d, g in q.groupby("d"):
        h = ref[ref.d == d]
        if not len(h):
            continue
        dist, _ = cKDTree(xyz(h.lat, h.lon)).query(xyz(g.lat, g.lon), k=1)
        out[g.i.to_numpy()[dist <= r]] = True
    return out


def lakes_readonly(lon, lat):
    """SP.assign_lakes without writing the shared cache (as scripts/data/orbitv2_testS_keycounts.py)."""
    keys = SP.point_key(lon, lat)
    cp = SP._lake_cache_path()
    cache = pd.read_parquet(cp) if cp.exists() else pd.DataFrame(columns=["point_key"])
    uk, first = np.unique(keys, return_index=True)
    todo = np.setdiff1d(uk, cache["point_key"].to_numpy())
    if todo.size:
        sel = first[np.searchsorted(uk, todo)]
        lakes = SP._load_lakes()
        log(f"[lock] HydroLAKES assignment for {todo.size} points (in memory only)")
        a = H.assign_points(lon[sel], lat[sel], lakes, max_dist_m=SP.LAKE_MAX_DIST_M)
        b = H.assign_points(lon[sel], lat[sel], lakes, max_dist_m=SP.BUFFER_M)
        a["near_hylak_id"] = b["hylak_id"].to_numpy()
        a["near_dist_m"] = b["lake_dist_m"].to_numpy()
        a["near_pour_lon"] = b["lake_pour_lon"].to_numpy()
        a["near_pour_lat"] = b["lake_pour_lat"].to_numpy()
        a.insert(0, "point_key", todo)
        cache = pd.concat([cache, a], ignore_index=True) if len(cache) else a
    return cache.set_index("point_key").loc[keys].reset_index()


def counts(g: pd.DataFrame) -> dict:
    out = {"any": {"n_rows": int(len(g)), "n_waterbodies": int(g.waterbody.nunique()),
                   "n_role_blocks": int(g.block.nunique())}}
    for t, c in (("chla", "chla_n_same_day"), ("secchi", "sdd_n_same_day"), ("tss", "tss_n_same_day"),
                 ("turbidity", "turbidity_n_same_day")):
        h = g[g[c] > 0]
        out[t] = {"n_rows": int(len(h)), "n_waterbodies": int(h.waterbody.nunique()),
                  "n_role_blocks": int(h.block.nunique())}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-register", action="store_true")
    a = ap.parse_args()
    if IDS_OUT.exists() or LOCK_OUT.exists():
        raise SystemExit(f"refusing to overwrite an existing lock: {IDS_OUT.name} / {LOCK_OUT.name}")
    cfg = {"definition": "AquaCorr Landsat L5/L7/L8/L9, passed_qc, US_conus, in-lake, not buffer-excluded, test role "
                         "(orbit split v3), date_insitu <= 2023-12-31",
           "exclusions": ["same site-date as an AquaCorr S2 row (site_id) or within 100 m of a WQP S2 matchup "
                          "site-date", "NLA 2022 (2022 rows within 100 m of an NLA 2022 site, or site_id naming "
                          "NARS/NLA)", "GLORIA-sourced rows", "within 100 m of a reserved M1 sonde site"],
           "keys_only": True, "radius_m": RADIUS_M}
    with TrainingRun("M2-orbit", "orbit_round3/testL_lock", config=cfg, data=["aquacorr_global", "orbit_split_v3"],
                     plan_ref="docs/plans/round3/M2_round3_plan.md §7.1; RESERVATIONS_ROUND3.md (E4)") as run:
        inputs = {"aquacorr_matchups": sha_file(AQUACORR), "orbit_split_v3": SP.split_sha256(),
                  "nla22_siteinfo": sha_file(NLA22), "sonde_newsites_list": sha_file(SONDE)}
        for s in WQP_SETS:
            f = paths.PROCESSED / s / "matchups.parquet"
            if f.is_file():
                inputs[f"{s}/matchups"] = sha_file(f)
        x = pd.read_parquet(AQUACORR, columns=KEY_COLS)
        x["date"] = pd.to_datetime(x.date_insitu).dt.normalize()
        x["dkey"] = x.date.dt.strftime("%Y-%m-%d")
        x = x[np.isfinite(x.lat) & np.isfinite(x.lon)].reset_index(drop=True)
        sites = x.drop_duplicates("site_id")[["site_id", "lat", "lon"]].reset_index(drop=True)
        lon, lat = sites.lon.to_numpy(float), sites.lat.to_numpy(float)
        sp = SP.assign(lon, lat, np.full(len(sites), np.datetime64("2020-01-01")), lakes=lakes_readonly(lon, lat),
                       log=log)
        sites = pd.concat([sites[["site_id"]], sp[["waterbody", "in_lake", "block", "role", "buffer_excluded"]]],
                          axis=1)
        x = x.merge(sites, on="site_id", how="inner")
        cand = x[x.sensor.isin(LANDSAT) & (x.passed_qc == True) & x.region.astype(str).str.startswith("US_conus")  # noqa: E712
                 & (x.in_lake == True) & (~x.buffer_excluded.astype(bool)) & (x.role == "test")  # noqa: E712
                 & (x.date <= END)].reset_index(drop=True)
        excl = {}
        s2sd = set(x.loc[x.sensor.isin(S2), "site_id"].astype(str) + "|" + x.loc[x.sensor.isin(S2), "dkey"])
        e1a = (cand.site_id.astype(str) + "|" + cand.dkey).isin(s2sd).to_numpy()
        wq = []
        for s in WQP_SETS:
            f = paths.PROCESSED / s / "matchups.parquet"
            if f.is_file():
                m = pd.read_parquet(f, columns=["point_key", "date"]).drop_duplicates()
                ll = m.point_key.str.split("_", n=1, expand=True).astype(float)
                wq.append(pd.DataFrame({"lat": ll[0], "lon": ll[1],
                                        "d": pd.to_datetime(m.date).dt.strftime("%Y-%m-%d")}))
        wq = pd.concat(wq, ignore_index=True).drop_duplicates()
        e1b = near_same_date(cand.lat.to_numpy(float), cand.lon.to_numpy(float), cand.dkey.to_numpy(),
                             wq.lat.to_numpy(float), wq.lon.to_numpy(float), wq.d.to_numpy())
        nla = pd.read_csv(NLA22, usecols=["SITE_ID", "LAT_DD83", "LON_DD83"]).dropna()
        in22 = (cand.date.dt.year == 2022).to_numpy()
        e2 = in22 & (near_any(cand.lat, cand.lon, nla.LAT_DD83.to_numpy(float), nla.LON_DD83.to_numpy(float))
                     | cand.site_id.astype(str).str.contains("NARS|NLA", case=False, regex=True).to_numpy())
        e3 = cand.source.astype(str).str.contains("GLORIA", case=False).to_numpy()
        so = json.loads(SONDE.read_text())["sites"]
        e4 = near_any(cand.lat, cand.lon, np.array([s["lat"] for s in so], float),
                      np.array([s["lon"] for s in so], float))
        for name, m in (("s2_same_site_date_aquacorr", e1a), ("s2_wqp_matchup_within_100m_same_date", e1b),
                        ("nla2022", e2), ("gloria", e3), ("reserved_m1_sonde_site_100m", e4)):
            excl[name] = int(m.sum())
        drop = e1a | e1b | e2 | e3 | e4
        excl["any"] = int(drop.sum())
        keep = cand[~drop].reset_index(drop=True)
        ids = sorted(keep.matchup_id.astype(str).unique())
        IDS_OUT.write_text("\n".join(ids) + "\n")
        ids_sha = sha_file(IDS_OUT)
        grp = {"L8/9": keep.sensor.isin(["L8", "L9"]), "L5/7": keep.sensor.isin(["L5", "L7"])}
        rec = {"created": pd.Timestamp.now().isoformat(timespec="seconds"), "block": "M2 Test-L",
               "definition": cfg["definition"], "exclusion_rules": cfg["exclusions"], "keys_only": True,
               "label_values_read": False, "candidates_before_exclusions": int(len(cand)),
               "excluded_rows": excl, "n_ids": len(ids), "ids_file": str(IDS_OUT.relative_to(paths.REPO_ROOT)),
               "ids_sha256": ids_sha, "inputs_sha256": inputs, "counts": counts(keep),
               "counts_by_sensor_group": {k: counts(keep[v]) for k, v in grp.items()},
               "years": {int(k): int(v) for k, v in keep.date.dt.year.value_counts().sort_index().items()},
               "reservation": "docs/plans/round3/RESERVATIONS_ROUND3.md (lead ruling part 2 E4)"}
        LOCK_OUT.write_text(json.dumps(rec, indent=1) + "\n")
        rec_sha = sha_file(LOCK_OUT)
        log(json.dumps({"n_ids": len(ids), "ids_sha256": ids_sha, "lock_sha256": rec_sha, "excluded": excl,
                        "counts": rec["counts"]}, indent=1))
        run.metric("n_rows_locked", len(ids))
        if not a.no_register:
            from sentinel.core.registry import log_result

            log_result(workstream="M2-orbit", experiment="orbit_round3/testL_lock", model="testL_lock",
                       metric="n_rows_locked", value=float(len(ids)), split="testL (keys only)", n=len(ids),
                       notes="M2 Test-L lock: frozen matchup_id list and sha256, written before any fit on the "
                             "round-3 universe. Keys only; no label value read. Reservation: RESERVATIONS_ROUND3.md "
                             "(lead ruling part 2 E4).",
                       extra={"ids_file": rec["ids_file"], "ids_sha256": ids_sha,
                              "lock_file": str(LOCK_OUT.relative_to(paths.REPO_ROOT)), "lock_sha256": rec_sha,
                              "excluded_rows": excl, "counts": rec["counts"], "inputs_sha256": inputs})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
