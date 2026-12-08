# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Data version dev_v6a (orbit_round3_amendment.md §4 and §2.3 item 3; lead rulings O3 and O9).

dev_v6a = the dev_v5m rows, unchanged (build d7bab2a30ee1), plus three additions.

1. **View A on dev rows (§4.1 item 1).** Each dev_v5m row gets the ACOLITE window statistics of one eligible
   AquaCorr S2 acquisition. Candidates are taken in this order:
   1. the row's own AquaCorr matchup (aquacorr-store dev rows, ``row_src_id``);
   2. the same site and date: same platform first, then the lower ``matchup_id``;
   3. the nearest acquisition within 100 m on the same date, with ties to the lower ``matchup_id``.

   Keys decide the join. Only spectra are read.
2. **AquaCorr rows (§4.1 item 2).** QC-passed, US CONUS, not buffer-excluded, L5/L7/L8/L9/S2A/S2B. Two groups
   qualify:
   - train role in the fit time block (≤ 2021). These split into fit and inner rows by the v1 rule,
     ``orbit.features.fit_and_inner(.., "base")``.
   - val role dated ≤ 2023 (the selection analogues).
3. **The history index H (§2.3 item 3).**
   - **Members:** eligible acquisitions of the target's frozen-rule water body with the same role, |Δt| ≥ 3 d.
   - **Kept:** the 16 nearest in |Δt| (ties: earlier date, then lower ``matchup_id``), then up to 16 more in
     ascending sha256("<water body>|<YYYY-MM-DD>|20261207"), with ties to the lower ``matchup_id``.

**Exclusions (§4.2, §4.4), from keys only, before any value is read.** An acquisition leaves dev_v6a — as a row, a
history member and a view-A source — when any of these holds:
- it is protected: test role in any year, or any role dated ≥ 2024;
- it is a Test-L id;
- it comes from GLORIA;
- it lies within 100 m of a reserved M1 sonde site;
- it may share a Test-S scene (R-6; §4.4);
- **[conservative addition, reported to the lead]** it lies within 100 m, on the same date, of a test-role point.
  Test-role points are Test-S chip points, test-role AquaCorr rows and test-role WQP station-dates. This is a
  keys-only guard against cross-role pseudo-replicates (amendment §5 item 4), and it keeps Test-S and Test-L
  unchanged by round 3.

An acquisition within 100 m and on the same date as a dev_v5m row is not a row: the dev_v5m row and its label are kept.
It stays a history member and a view-A source, because neither uses a label.

**Test-S scene rule (R-6; §4.4).** Test-S scene keys are formed as ``orbit_v2.testcells.scene_key`` forms them,
``<tile>|<YYYYMMDD>``, with the tile taken from the item id and also from the ``mgrs_tile`` column (union). They come
from every ok chip of both chip stores at a Test-S point: test role, not buffer-excluded, dated 2015-06-23..2023-12-31,
lake or non-lake. This set contains the Test-S rows' keys.
- An S2 acquisition is excluded when its own scene key (AquaCorr ``mgrs_tile``, date) is a Test-S key.
- A Landsat acquisition has no S2 product tile. It is excluded when it lies within 160 km of a Test-S chip point on
  that point's date. Two points inside one 109.8 km MGRS tile are at most 155.3 km apart, so this set contains
  every Landsat acquisition whose (date, MGRS tile containing the site) is a Test-S key.

**Labels (§4.3; build mode only; read for eligible rows only):**
- **WQP site-dates.** A row is a WQP site-date when its station (``AQSAT_`` prefix removed) has, on that date, a WQP
  record of a target characteristic, or when its source names AquaMatch. Harmonised tables and both sidecars count
  for this test. The labels of such a row come only from load_wqp_v2 semantics, in this order:
  1. harmonised tables only;
  2. same-day duplicate stations merged by ``wqp_v2.dedupe_same_day_stations``;
  3. the surface rule of ``matchups.wqp_surface_samples`` with depth_m;
  4. the v1 unit factors;
  5. the median per site, date and target.

  A target without a v2 surface result is missing; the AquaCorr value is never used.
- **Other rows.** The AquaCorr value is kept only when all of these hold:
  - ``*_n_same_day`` > 0;
  - srcflag bit 8 (outlier) = 0;
  - for chl-a, srcflag bits 0–1 ≠ 2 (in vivo / sensor; protocol §2.1);
  - the unit is the protocol unit;
  - the value is in the protocol §2.1 range.
- **Turbidity** follows protocol §2.1 v0.3, as dev_v5m does: the NTU family plus AquaCorr's unit-unspecified values.
  FNU and mixed site-dates are excluded, never mixed in.
- **K4.** For every train-role (fit + inner) AquaCorr row, AquaCorr's own value is audited for unit and range
  (counts only). A target whose failure share exceeds 2 % is dropped from Atlas's training. The audit runs whatever
  the label source; the WQP-path failures are reported as well, descriptively.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd

from ...core import paths
from ...data import chips as C
from ...data import matchups as M
from ...data import wqp_v2 as W
from ...data.sources import hydrolakes as H
from ..orbit import data as D
from ..orbit import features as F1
from ..orbit import split as SP

VERSION = "dev_v6a"
REPO = paths.REPO_ROOT
AQUACORR = paths.PROCESSED / "aquacorr_global" / "aquacorr_matchups.parquet"
WQP_ROOT = paths.PROCESSED / "wqp_discrete"
TESTL_IDS = REPO / "docs" / "preregistration" / "orbit_testL_ids_20261207.txt"
SONDE = REPO / "docs" / "preregistration" / "sonde_newsites_list.json"
DEV_V5M = paths.RUNS_ROOT / "orbit" / "cache" / "dev_v5m"
OUT = paths.RUNS_ROOT / "orbit" / "cache" / VERSION
CHIP_STORES = ("aquacorr", "wqp")
SENSORS = ("L5", "L7", "L8", "L9", "S2A", "S2B")
S2 = ("S2A", "S2B")
SENSOR_GROUPS = {"S2": S2, "L8/9": ("L8", "L9"), "L5/7": ("L5", "L7")}
END = pd.Timestamp("2023-12-31")
ARCHIVE_MIN = pd.Timestamp("2015-06-23")            # orbit_v2.looks.ARCHIVE_DATE_MIN
DUP_M = 100.0
SCENE_RADIUS_M = 160_000.0
TILE_RE = r"(?:_T|_)(\d{2}[C-X][A-Z]{2})(?:_|$)"     # orbit_v2.testcells.TILE_RE
H_NEAR, H_FAR, H_MIN_DT, H_SEED = 16, 16, 3, "20261207"
TARGETS = ("chla", "secchi", "tss", "turbidity")
AQ_COL = {"chla": "chla", "secchi": "sdd", "tss": "tss", "turbidity": "turbidity"}
AQ_UNITS = {"chla": ("ug/L",), "secchi": ("m",), "tss": ("mg/L",)}   # turbidity: D.turbidity_unit_class
OUTLIER_BIT, METHOD_MASK, IN_VIVO = 8, 0b11, 2
K4_MAX_FAIL = 0.02
N_SLOTS = 7
SIDE_RE = r"(?i)chlorophyll|secchi|turbid|suspended"
SIDECARS = ("_qc_rejects.parquet", "_unmapped.parquet")
WQP_RESULT_COLS = ("site_id", "lat", "lon", "activity_start_date", "characteristic", "unit", "value", "censored",
                   "detection_limit", "result_id", "depth_m", "activity_relative_depth", "status_class", "time_utc")
AQ_KEY_COLS = ["matchup_id", "site_id", "lat", "lon", "date_insitu", "date_satellite", "sensor", "passed_qc",
               "region", "source", "mgrs_tile"] + [f"{c}_n_same_day" for c in AQ_COL.values()]
DEV_KEY_COLS = ["row_id", "source", "row_src_id", "site_id", "lat", "lon", "date", "platform", "item_id",
                "sensing_time_utc", "waterbody", "in_lake", "block", "role", "tblock", "cell", "buffer_excluded",
                "protected"]


def log(*a):
    print(*a, flush=True)


# ----------------------------------------------------------------------------------------------- geometry helpers

def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        while b := fh.read(1 << 20):
            h.update(b)
    return h.hexdigest()


def _xyz(lat, lon) -> np.ndarray:
    la, lo = np.radians(np.asarray(lat, float)), np.radians(np.asarray(lon, float))
    return np.c_[np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)] * 6_371_008.8


def near_any(lat, lon, rlat, rlon, r_m: float) -> np.ndarray:
    """True where a reference point lies within r_m (chord distance, never more than the great-circle one)."""
    from scipy.spatial import cKDTree

    if not len(rlat) or not len(lat):
        return np.zeros(len(lat), bool)
    d, _ = cKDTree(_xyz(rlat, rlon)).query(_xyz(lat, lon), k=1, distance_upper_bound=r_m * 1.001)
    return d <= r_m


def near_same_date(lat, lon, dkey, rlat, rlon, rdkey, r_m: float) -> np.ndarray:
    """True where a reference point with the same date key lies within r_m (one KD-tree per date)."""
    from scipy.spatial import cKDTree

    lat, lon, dkey = np.asarray(lat, float), np.asarray(lon, float), np.asarray(dkey).astype(str)
    rlat, rlon, rdkey = np.asarray(rlat, float), np.asarray(rlon, float), np.asarray(rdkey).astype(str)
    out = np.zeros(len(lat), bool)
    if not len(lat) or not len(rlat):
        return out
    rg = pd.Series(np.arange(len(rdkey))).groupby(rdkey).indices
    for day, ii in pd.Series(np.arange(len(dkey))).groupby(dkey).indices.items():
        jj = rg.get(day)
        if jj is None:
            continue
        d, _ = cKDTree(_xyz(rlat[jj], rlon[jj])).query(_xyz(lat[ii], lon[ii]), k=1,
                                                       distance_upper_bound=r_m * 1.001)
        out[ii[d <= r_m]] = True
    return out


def lakes_readonly(lon, lat) -> pd.DataFrame:
    """SP.assign_lakes without writing the shared cache (as scripts/data/orbitv3_testL_lock.py)."""
    lon, lat = np.asarray(lon, float), np.asarray(lat, float)
    keys = SP.point_key(lon, lat)
    cp = SP._lake_cache_path()
    cache = pd.read_parquet(cp) if cp.exists() else pd.DataFrame(columns=["point_key"])
    uk, first = np.unique(keys, return_index=True)
    # unicode arrays: numpy 2.x compares object arrays in an O(n·m) loop in setdiff1d / isin
    todo = np.setdiff1d(uk.astype(str), cache["point_key"].to_numpy().astype(str))
    if todo.size:
        sel = first[np.searchsorted(uk, todo)]
        lakes = SP._load_lakes()
        log(f"[dev_v6a] HydroLAKES assignment for {todo.size} points (in memory only)")
        a = H.assign_points(lon[sel], lat[sel], lakes, max_dist_m=SP.LAKE_MAX_DIST_M)
        b = H.assign_points(lon[sel], lat[sel], lakes, max_dist_m=SP.BUFFER_M)
        a["near_hylak_id"], a["near_dist_m"] = b["hylak_id"].to_numpy(), b["lake_dist_m"].to_numpy()
        a["near_pour_lon"], a["near_pour_lat"] = b["lake_pour_lon"].to_numpy(), b["lake_pour_lat"].to_numpy()
        a.insert(0, "point_key", todo)
        cache = pd.concat([cache, a], ignore_index=True) if len(cache) else a
    return cache.set_index("point_key").loc[keys].reset_index()


def roles(lon, lat) -> pd.DataFrame:
    """Frozen split-v3 water body, block, role and buffer flag per point (date-free columns only)."""
    lon, lat = np.asarray(lon, float), np.asarray(lat, float)
    if not len(lon):
        return pd.DataFrame(columns=["waterbody", "in_lake", "block", "role", "buffer_excluded"])
    return SP.assign(lon, lat, np.full(len(lon), np.datetime64("2020-01-01")), lakes=lakes_readonly(lon, lat),
                     log=lambda *a: None)


def norm_site(s) -> np.ndarray:
    """AquaCorr site id -> WQP MonitoringLocationIdentifier form (AquaSat v1 prefixes ``AQSAT_``)."""
    return pd.Series(np.asarray(s, dtype=object)).astype(str).str.replace(r"^AQSAT_", "", regex=True).to_numpy()


def dkey_of(dates) -> np.ndarray:
    return pd.to_datetime(pd.Series(np.asarray(dates))).dt.strftime("%Y%m%d").to_numpy()


# ----------------------------------------------------------------------------------------------------- key tables

def aquacorr_keys(path: Path = AQUACORR) -> pd.DataFrame:
    """Key columns of every AquaCorr matchup with frozen-rule roles (per site_id, first coordinate, as the Test-L
    lock). No label, no spectrum."""
    x = pd.read_parquet(path, columns=AQ_KEY_COLS)
    x = x[np.isfinite(x.lat) & np.isfinite(x.lon)].reset_index(drop=True)
    x["date"] = pd.to_datetime(x.date_insitu).dt.normalize()
    if not (pd.to_datetime(x.date_satellite).dt.normalize() == x.date).all():
        raise RuntimeError("AquaCorr date_satellite differs from date_insitu: the date rules need revisiting")
    x["dkey"] = dkey_of(x.date)
    x["site_norm"] = norm_site(x.site_id)
    x["matchup_id"] = x.matchup_id.astype(np.int64)
    sites = x.drop_duplicates("site_id")[["site_id", "lat", "lon"]].reset_index(drop=True)
    sp = roles(sites.lon.to_numpy(float), sites.lat.to_numpy(float))
    sites = pd.concat([sites[["site_id"]], sp[["waterbody", "in_lake", "block", "role", "buffer_excluded"]]], axis=1)
    x = x.merge(sites, on="site_id", how="inner")
    x["tblock"] = SP.time_block(x.date.to_numpy())
    x["cell"] = x.role.astype(str) + "x" + x.tblock.astype(str)
    x["protected"] = (x.role.astype(str) == "test").to_numpy() | np.isin(x.tblock, ["test", "test_b"])
    x["buffer_excluded"] = x.buffer_excluded.astype(bool)
    x["in_lake"] = x.in_lake.astype(bool)
    return x


def dev_keys(path: Path = DEV_V5M / "table.parquet") -> pd.DataFrame:
    d = pd.read_parquet(path, columns=DEV_KEY_COLS)
    if d.protected.astype(bool).any():
        raise RuntimeError("dev_v5m holds protected rows")
    d["date"] = pd.to_datetime(d.date).dt.normalize()
    d["dkey"] = dkey_of(d.date)
    d["site_norm"] = norm_site(d.site_id)
    return d


def test_s_points(idx: pd.DataFrame, pts_roles: pd.DataFrame) -> pd.DataFrame:
    """Chip-index rows at Test-S points (orbit_v2.looks.test_s_cell: test role, not buffer-excluded, sensing date
    2015-06-23..2023-12-31, lake or non-lake). ``pts_roles``: lat, lon, role, buffer_excluded per point."""
    ix = idx.copy()
    ix["date"] = pd.to_datetime(ix.sensing_time_utc, utc=True, format="ISO8601", errors="coerce") \
        .dt.tz_localize(None).dt.normalize()
    ix = ix[ix.date.notna() & (ix.date >= ARCHIVE_MIN) & (ix.date <= END)]
    ts = pts_roles[(pts_roles.role.astype(str) == "test") & ~pts_roles.buffer_excluded.astype(bool)]
    return ix.merge(ts[["lat", "lon"]].drop_duplicates(), on=["lat", "lon"], how="inner")


test_s_points.__test__ = False


def scene_keys_of(ix: pd.DataFrame) -> set:
    """``<tile>|<YYYYMMDD>`` from the item id (testcells rule) and from the mgrs_tile column (union)."""
    day = ix.date.dt.strftime("%Y%m%d")
    a = ix.item_id.astype(str).str.extract(TILE_RE)[0]
    b = ix.mgrs_tile.astype("string")
    ka = (a + "|" + day)[a.notna()]
    kb = (b + "|" + day)[b.notna()]
    return set(ka.astype(str)) | set(kb.astype(str))


def testS_keys() -> tuple[set, pd.DataFrame, dict]:
    parts = []
    for store in CHIP_STORES:
        ix = C.read_index_parts(paths.PROCESSED / "s2_chips" / store).drop_duplicates("request_key", keep="last")
        ix = ix[ix.status.astype(str) == "ok"]
        parts.append(ix[["item_id", "mgrs_tile", "sensing_time_utc", "lat", "lon"]])
    ix = pd.concat(parts, ignore_index=True)
    n_no_time = int(pd.to_datetime(ix.sensing_time_utc, utc=True, format="ISO8601", errors="coerce").isna().sum())
    pts = ix.drop_duplicates(["lat", "lon"])[["lat", "lon"]].reset_index(drop=True)
    sp = roles(pts.lon.to_numpy(float), pts.lat.to_numpy(float))
    pts = pd.concat([pts, sp[["role", "buffer_excluded"]].reset_index(drop=True)], axis=1)
    ts = test_s_points(ix, pts)
    keys = scene_keys_of(ts)
    tpts = pd.DataFrame({"lat": ts.lat.to_numpy(float), "lon": ts.lon.to_numpy(float),
                         "dkey": ts.date.dt.strftime("%Y%m%d").to_numpy()}).drop_duplicates().reset_index(drop=True)
    tile_item = ts.item_id.astype(str).str.extract(TILE_RE)[0]
    return keys, tpts, {"chips_ok": int(len(ix)), "chips_without_sensing_time": n_no_time,
                        "testS_chips": int(len(ts)), "testS_points": int(ts[["lat", "lon"]].drop_duplicates().shape[0]),
                        "testS_scene_keys": len(keys),
                        "testS_item_tile_ne_mgrs_tile": int((tile_item.notna() & ts.mgrs_tile.notna()
                                                             & (tile_item != ts.mgrs_tile)).sum())}


def wqp_target_partitions(root: Path = WQP_ROOT) -> list[str]:
    """Harmonised partitions holding a target characteristic name (matchups.WQP_TARGETS)."""
    import pyarrow.parquet as pq

    names = {n for t in TARGETS for n in M.WQP_TARGETS[t]}
    out = []
    for v in W.available_variables(root):
        ch = pq.read_table(root / f"variable={v}" / "data.parquet", columns=["characteristic"]).column(0)
        if set(ch.unique().to_pylist()) & names:
            out.append(v)
    return out


def wqp_site_date_keys(sites, root: Path = WQP_ROOT, partitions: list[str] | None = None) -> pd.DataFrame:
    """(site_id, dkey, src) of every WQP record of a target characteristic at the given stations, any date.
    Harmonised target partitions count, and so do the two sidecars (rows of those variables, or rows whose
    characteristic matches chlorophyll|secchi|turbid|suspended). Keys only: no value column is read."""
    import pyarrow.parquet as pq

    sites = sorted({str(s) for s in sites})
    if not sites:
        return pd.DataFrame(columns=["site_id", "src", "dkey"])
    names = {n for t in TARGETS for n in M.WQP_TARGETS[t]}
    parts = []
    vars_ = partitions if partitions is not None else wqp_target_partitions(root)
    for v in vars_:
        t = pq.read_table(root / f"variable={v}" / "data.parquet", columns=["site_id", "activity_start_date",
                                                                           "characteristic"],
                          filters=[("site_id", "in", sites)]).to_pandas()
        t = t[t.characteristic.isin(names)]
        parts.append(pd.DataFrame({"site_id": t.site_id.astype(str), "date": t.activity_start_date, "src": v}))
    for side in SIDECARS:
        f = root / side
        if not f.is_file():
            continue
        t = pq.read_table(f, columns=["site_id", "activity_start_date", "characteristic", "variable"],
                          filters=[("site_id", "in", sites)]).to_pandas()
        m = t.variable.astype(str).isin(vars_) | t.characteristic.astype(str).str.contains(SIDE_RE, regex=True)
        t = t[m]
        parts.append(pd.DataFrame({"site_id": t.site_id.astype(str), "date": t.activity_start_date, "src": side}))
    k = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["site_id", "date", "src"])
    k["dkey"] = pd.to_datetime(k.date, errors="coerce").dt.strftime("%Y%m%d")
    return k.dropna(subset=["dkey"]).drop(columns=["date"]).drop_duplicates().reset_index(drop=True)


def wqp_stations(root: Path = WQP_ROOT) -> pd.DataFrame:
    st = pd.read_parquet(root / "_stations.parquet", columns=["site_id", "lat", "lon"])
    st = st[np.isfinite(st.lat) & np.isfinite(st.lon)].drop_duplicates("site_id").reset_index(drop=True)
    st["site_id"] = st.site_id.astype(str)
    return st


# -------------------------------------------------------------------------------------------------- selection

def select(x: pd.DataFrame, dev: pd.DataFrame, ts_keys: set, ts_pts: pd.DataFrame, test_ref: pd.DataFrame,
           wqp_sd: set, testl: set, sonde: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Flags per AquaCorr acquisition (keys only).

    Inputs:
    - ``test_ref``: lat, lon, dkey of the test-role WQP station-dates (≤ 2023);
    - ``wqp_sd``: the 'site|YYYYMMDD' WQP site-dates;
    - ``sonde``: lat, lon of the reserved M1 sonde sites.

    Adds these columns:
    - ``pool``: usable as a row, a member or a view-A source;
    - ``dup_dev``;
    - ``rowcell``: fit, inner, sel or "";
    - ``is_row``;
    - ``wqp_site_date``."""
    x = x.copy()
    lat, lon, dk = x.lat.to_numpy(float), x.lon.to_numpy(float), x.dkey.to_numpy()
    s2 = x.sensor.isin(S2).to_numpy()
    base = (x.sensor.isin(SENSORS) & (x.passed_qc == True)  # noqa: E712
            & x.region.astype(str).str.startswith("US_conus") & ~x.buffer_excluded).to_numpy()
    m = {"protected": x.protected.to_numpy(bool),
         "testL_id": x.matchup_id.astype(str).isin(testl).to_numpy(),
         "gloria": x.source.astype(str).str.contains("GLORIA", case=False).to_numpy(),
         "reserved_sonde_100m": near_any(lat, lon, sonde.lat.to_numpy(float), sonde.lon.to_numpy(float), DUP_M)}
    key = (x.mgrs_tile.astype("string") + "|" + x.dkey).fillna("").to_numpy().astype(str)
    m["testS_scene_key_s2"] = s2 & np.isin(key, list(ts_keys))
    m["testS_scene_160km_landsat"] = ~s2 & near_same_date(lat, lon, dk, ts_pts.lat, ts_pts.lon, ts_pts.dkey,
                                                          SCENE_RADIUS_M)
    tr = x[(x.role.astype(str) == "test") & (x.date <= END)]
    refs = [f[["lat", "lon", "dkey"]].astype({"lat": float, "lon": float, "dkey": str})
            for f in (ts_pts, tr, test_ref) if len(f)]
    ref = pd.concat(refs, ignore_index=True) if refs else pd.DataFrame({"lat": [], "lon": [], "dkey": []})
    xr = near_same_date(lat, lon, dk, ref.lat, ref.lon, ref.dkey, DUP_M)
    m["cross_role_test_100m_same_date"] = xr & ~m["protected"]
    excl = np.zeros(len(x), bool)
    for v in m.values():
        excl |= v
    x["pool"] = base & ~excl
    x["dup_dev"] = near_same_date(lat, lon, dk, dev.lat, dev.lon, dev.dkey, DUP_M)
    role, tb = x.role.astype(str).to_numpy(), x.tblock.astype(str).to_numpy()
    cand = x.pool.to_numpy() & ~x.dup_dev.to_numpy() & (((role == "train") & (tb == "train"))
                                                         | ((role == "val") & np.isin(tb, ["train", "val"])))
    fit, inner = F1.fit_and_inner(x, "base")
    x["rowcell"] = np.where(cand & fit, "fit", np.where(cand & inner, "inner",
                                                        np.where(cand & (role == "val"), "sel", "")))
    x["is_row"] = x.rowcell != ""
    x["wqp_site_date"] = (pd.Series(x.site_norm.astype(str) + "|" + x.dkey).isin(wqp_sd).to_numpy()
                          | x.source.astype(str).str.contains("AquaMatch").to_numpy())
    c = {"n_aquacorr_keyed": int(len(x)), "base_qc_us_sensor_nonbuffer": int(base.sum())}
    for k, v in m.items():
        c[f"excluded_{k}"] = int((base & v).sum())
    c["excluded_any"] = int((base & excl).sum())
    c["pool_acquisitions"] = int(x.pool.sum())
    c["pool_same_date_100m_of_dev_v5m_row"] = int((x.pool & x.dup_dev).sum())
    c["pool_trainrole_valyears_members_only"] = int((x.pool & (role == "train") & (tb == "val")).sum())
    rows = x[x.is_row]
    for g, sens in SENSOR_GROUPS.items():
        for cell in ("fit", "inner", "sel"):
            r = rows[rows.sensor.isin(sens) & (rows.rowcell == cell)]
            c[f"rows_{cell}_{g}"] = int(len(r))
            for t, col in AQ_COL.items():
                c[f"rows_{cell}_{g}_{t}_n_same_day"] = int((r[f"{col}_n_same_day"] > 0).sum())
    for cell in ("fit", "inner", "sel"):
        r = rows[rows.rowcell == cell]
        c[f"rows_{cell}_waterbodies"] = int(r.waterbody.nunique())
        c[f"rows_{cell}_role_blocks"] = int(r.block.nunique())
        c[f"rows_{cell}_wqp_site_date"] = int(r.wqp_site_date.sum())
    return x, c


# ---------------------------------------------------------------------------------------------- view A, history

def view_a_join(dev: pd.DataFrame, cand: pd.DataFrame) -> pd.DataFrame:
    """dev: row_id, source, row_src_id, site_norm, lat, lon, dkey, platform. cand: eligible S2 acquisitions
    (matchup_id, site_norm, lat, lon, dkey, sensor). Returns row_id, matchup_id, join, dist_m."""
    from scipy.spatial import cKDTree

    c = cand[["matchup_id", "site_norm", "lat", "lon", "dkey", "sensor"]].copy()
    c["matchup_id"] = c.matchup_id.astype(np.int64)
    own = dev[dev.source.astype(str) == "aquacorr"]
    oid = pd.to_numeric(own.row_src_id, errors="coerce")
    m1 = pd.DataFrame({"row_id": own.row_id.to_numpy(), "matchup_id": oid.to_numpy()}).dropna()
    m1["matchup_id"] = m1.matchup_id.astype(np.int64)
    m1 = m1[m1.matchup_id.isin(c.matchup_id)].assign(join="own_matchup", dist_m=0.0)
    rest = dev[~dev.row_id.isin(m1.row_id)]
    e = rest[["row_id", "site_norm", "dkey", "platform"]].merge(c[["matchup_id", "site_norm", "dkey", "sensor"]],
                                                                on=["site_norm", "dkey"])
    e["other_platform"] = e.platform.astype(str).to_numpy() != e.sensor.astype(str).to_numpy()
    e = e.sort_values(["row_id", "other_platform", "matchup_id"]).drop_duplicates("row_id")
    m2 = e[["row_id", "matchup_id"]].assign(join="site_date", dist_m=np.nan)
    rest = rest[~rest.row_id.isin(m2.row_id)].reset_index(drop=True)
    out = []
    cg = pd.Series(np.arange(len(c))).groupby(c.dkey.to_numpy()).indices
    rlat, rlon, rid = rest.lat.to_numpy(float), rest.lon.to_numpy(float), rest.row_id.to_numpy()
    clat, clon, cid = c.lat.to_numpy(float), c.lon.to_numpy(float), c.matchup_id.to_numpy()
    for day, ii in pd.Series(np.arange(len(rest))).groupby(rest.dkey.to_numpy()).indices.items():
        jj = cg.get(day)
        if jj is None:
            continue
        cx = _xyz(clat[jj], clon[jj])
        q = _xyz(rlat[ii], rlon[ii])
        for k, h in enumerate(cKDTree(cx).query_ball_point(q, r=DUP_M)):
            if not h:
                continue
            h = np.asarray(h)
            d = np.linalg.norm(cx[h] - q[k], axis=1)
            mids = cid[jj][h]
            b = np.lexsort((mids, np.round(d, 3)))[0]
            out.append((rid[ii[k]], int(mids[b]), float(d[b])))
    m3 = pd.DataFrame(out, columns=["row_id", "matchup_id", "dist_m"]).assign(join="within_100m")
    va = pd.concat([m1, m2, m3], ignore_index=True)
    va["matchup_id"] = va.matchup_id.astype(np.int64)
    return va[["row_id", "matchup_id", "join", "dist_m"]]


def _day(dates) -> np.ndarray:
    return pd.to_datetime(pd.Series(np.asarray(dates))).to_numpy("datetime64[D]").astype(np.int64)


def _empty_history() -> pd.DataFrame:
    return pd.DataFrame({"t": np.zeros(0, np.int32), "member": np.zeros(0, np.int64), "slot": np.zeros(0, np.int8),
                         "dt_days": np.zeros(0, np.int16)})


def history_index(targets: pd.DataFrame, members: pd.DataFrame) -> pd.DataFrame:
    """targets: t, waterbody, role, date, own (matchup_id or -1); members: matchup_id, waterbody, role, date.
    Returns t, member, slot, dt_days (member date − target date), at most H_NEAR + H_FAR members per target.

    Per (water body, role) group, the members are sorted once by (day, id). The nearest candidates are found by
    binary search: the H_NEAR closest on each side outside ±(H_MIN_DT − 1) days, with the whole boundary day on the
    early side. The hash order is scanned only over its first H_NEAR + H_FAR + n_close entries, where n_close is the
    number of members within ±(H_MIN_DT − 1) days. Exact; ``tests/test_orbit_v3_devv6a.py`` compares it with brute
    force."""
    if not len(targets) or not len(members):
        return _empty_history()
    tday, town, tt = _day(targets.date), targets.own.to_numpy(np.int64), targets.t.to_numpy(np.int64)
    mday, mid = _day(members.date), members.matchup_id.to_numpy(np.int64)
    mdate = pd.to_datetime(members.date).dt.strftime("%Y-%m-%d").to_numpy()
    mg = members.groupby([members.waterbody.astype(str), members.role.astype(str)], sort=False).indices
    o_t, o_m, o_s, o_d = [], [], [], []
    for key, ti in targets.groupby([targets.waterbody.astype(str), targets.role.astype(str)], sort=False).indices.items():
        mi = mg.get(key)
        if mi is None:
            continue
        md, mm = mday[mi], mid[mi]
        o = np.lexsort((mm, md))
        sd = md[o]
        hx = np.array([hashlib.sha256(f"{key[0]}|{s}|{H_SEED}".encode()).hexdigest() for s in mdate[mi]])
        far_order = np.lexsort((mm, np.unique(hx, return_inverse=True)[1]))     # hash order, then lower id
        for i in ti:
            td = tday[i]
            l1 = int(np.searchsorted(sd, td - H_MIN_DT, side="right"))
            r0 = int(np.searchsorted(sd, td + H_MIN_DT, side="left"))
            left = o[int(np.searchsorted(sd, sd[max(l1 - H_NEAR, 0)], side="left")):l1] if l1 > 0 else o[:0]
            cand = np.concatenate([left, o[r0:r0 + H_NEAR]])
            cand = cand[mm[cand] != town[i]]
            if not cand.size:
                continue
            dt = md[cand] - td
            near = cand[np.lexsort((mm[cand], md[cand], np.abs(dt)))][:H_NEAR]
            head = far_order[:H_NEAR + H_FAR + (r0 - l1)]
            okh = (np.abs(md[head] - td) >= H_MIN_DT) & ~np.isin(head, near) & (mm[head] != town[i])
            far = head[okh][:H_FAR]
            sel = np.concatenate([near, far])
            o_t.append(np.full(sel.size, tt[i], np.int64))
            o_m.append(mm[sel])
            o_s.append(np.arange(sel.size))
            o_d.append(md[sel] - td)
    if not o_t:
        return _empty_history()
    return pd.DataFrame({"t": np.concatenate(o_t).astype(np.int32), "member": np.concatenate(o_m),
                         "slot": np.concatenate(o_s).astype(np.int8), "dt_days": np.concatenate(o_d).astype(np.int16)})


def history_brute(targets: pd.DataFrame, members: pd.DataFrame) -> pd.DataFrame:
    """Reference implementation of :func:`history_index` (tests only)."""
    rows = []
    for r in targets.itertuples():
        m = members[(members.waterbody.astype(str) == str(r.waterbody)) & (members.role.astype(str) == str(r.role))]
        if not len(m):
            continue
        md = _day(m.date)
        td = _day([r.date])[0]
        dt = md - td
        mm = m.matchup_id.to_numpy(np.int64)
        ok = (np.abs(dt) >= H_MIN_DT) & (mm != r.own)
        idx = np.flatnonzero(ok)
        near = sorted(idx, key=lambda j: (abs(dt[j]), md[j], mm[j]))[:H_NEAR]
        ds = pd.to_datetime(m.date).dt.strftime("%Y-%m-%d").to_numpy()
        rest = [j for j in idx if j not in set(near)]
        far = sorted(rest, key=lambda j: (hashlib.sha256(f"{r.waterbody}|{ds[j]}|{H_SEED}".encode()).hexdigest(),
                                          mm[j]))[:H_FAR]
        for s, j in enumerate(list(near) + list(far)):
            rows.append((r.t, mm[j], s, dt[j]))
    return pd.DataFrame(rows, columns=["t", "member", "slot", "dt_days"])


# ------------------------------------------------------------------------------------------------- keys pass

def keys_pass() -> dict:
    """Every decision of §4 from keys: flags, view-A join, history index, WQP stations. No label, no spectrum."""
    import json

    dev = dev_keys()
    x = aquacorr_keys()
    log(f"[dev_v6a] keys: {len(x)} AquaCorr matchups, {len(dev)} dev_v5m rows")
    ts_keys, ts_pts, tsc = testS_keys()
    log(f"[dev_v6a] Test-S: {tsc}")
    testl = set(TESTL_IDS.read_text().split())
    sonde = pd.DataFrame(json.loads(SONDE.read_text())["sites"])[["lat", "lon"]]
    us = x[x.region.astype(str).str.startswith("US_conus")].drop_duplicates("site_id")
    st = wqp_stations()
    near = st[near_any(st.lat, st.lon, us.lat, us.lon, DUP_M) | st.site_id.isin(set(us.site_norm))]
    near = near.reset_index(drop=True)
    sr = roles(near.lon.to_numpy(float), near.lat.to_numpy(float))
    near = pd.concat([near, sr[["role", "buffer_excluded", "block"]].reset_index(drop=True)], axis=1)
    log(f"[dev_v6a] {len(near)} WQP stations within 100 m of (or named as) a US AquaCorr site")
    parts = wqp_target_partitions()
    sd = wqp_site_date_keys(set(near.site_id) | set(us.site_norm), partitions=parts)
    stl = near.set_index("site_id")[["lat", "lon", "role"]]
    tsd = sd[sd.site_id.isin(stl.index[stl.role.astype(str) == "test"])]
    tsd = tsd[tsd.dkey <= END.strftime("%Y%m%d")]
    test_ref = pd.DataFrame({"lat": stl.loc[tsd.site_id, "lat"].to_numpy(float),
                             "lon": stl.loc[tsd.site_id, "lon"].to_numpy(float), "dkey": tsd.dkey.to_numpy()})
    wqp_sd = set(sd.site_id + "|" + sd.dkey)
    x, c = select(x, dev, ts_keys, ts_pts, test_ref, wqp_sd, testl, sonde)
    c.update(tsc)
    c["wqp_target_partitions"] = parts
    c["wqp_stations_near_aquacorr_sites"] = int(len(near))
    c["wqp_stations_near_test_role"] = int((near.role.astype(str) == "test").sum())
    c["wqp_test_role_station_dates"] = int(len(test_ref))
    pool = x[x.pool]
    va = view_a_join(dev, pool[pool.sensor.isin(S2)])
    lab_st = wqp_label_stations(x, near)
    c["wqp_label_stations"] = int(len(lab_st))
    log(f"[dev_v6a] O10 counts over the WQP results of {len(lab_st)} label stations (values compared, counts only)")
    c["o10_dev_v6a"] = o10_counts(lab_st, parts)
    c["dev_rows"] = int(len(dev))
    c["dev_rows_with_view_a"] = int(va.row_id.nunique())
    c["view_a_by_join"] = {k: int(v) for k, v in va["join"].value_counts().items()}
    for cell in ("trainxtrain", "trainxval", "valxtrain", "valxval"):
        d = dev[dev.cell.astype(str) == cell]
        c[f"dev_{cell}_with_view_a"] = f"{int(d.row_id.isin(va.row_id).sum())}/{len(d)}"
    rows = x[x.is_row]
    own_dev = pd.to_numeric(dev.row_src_id.where(dev.source.astype(str) == "aquacorr"), errors="coerce")
    tg = pd.concat([
        pd.DataFrame({"kind": "dev", "key": dev.row_id.astype(str).to_numpy(),
                      "waterbody": dev.waterbody.astype(str).to_numpy(), "role": dev.role.astype(str).to_numpy(),
                      "date": dev.date.to_numpy(), "own": own_dev.fillna(-1).astype(np.int64).to_numpy()}),
        pd.DataFrame({"kind": "aq", "key": rows.matchup_id.astype(str).to_numpy(),
                      "waterbody": rows.waterbody.astype(str).to_numpy(), "role": rows.role.astype(str).to_numpy(),
                      "date": rows.date.to_numpy(), "own": rows.matchup_id.to_numpy(np.int64)})], ignore_index=True)
    tg["t"] = np.arange(len(tg), dtype=np.int64)
    log(f"[dev_v6a] history index: {len(tg)} targets, {len(pool)} candidate members")
    hist = history_index(tg, pool[["matchup_id", "waterbody", "role", "date"]])
    nh = np.bincount(hist.t.to_numpy(), minlength=len(tg))
    for kind in ("dev", "aq"):
        k = (tg.kind == kind).to_numpy()
        c[f"history_{kind}_targets"] = int(k.sum())
        c[f"history_{kind}_targets_with_members"] = int((nh[k] > 0).sum())
        c[f"history_{kind}_targets_with_32"] = int((nh[k] >= H_NEAR + H_FAR).sum())
        c[f"history_{kind}_median_members"] = float(np.median(nh[k])) if k.any() else 0.0
    c["history_links"] = int(len(hist))
    c["history_members_distinct"] = int(hist.member.nunique())
    return {"counts": c, "x": x, "dev": dev, "view_a": va, "targets": tg, "history": hist, "ts_keys": ts_keys,
            "testl": testl, "wqp_near": near}


def wqp_label_stations(x: pd.DataFrame, near: pd.DataFrame) -> pd.DataFrame:
    """Stations whose WQP results dev_v6a reads for labels: the stations of its WQP-site-date rows, plus every
    non-test-role station within 100 m of them (the same-day duplicate-station partners of wqp_v2). Test-role
    stations are never read (their values are protected)."""
    nn = near[near.role.astype(str) != "test"]
    own = set(x.loc[x.is_row & x.wqp_site_date, "site_norm"].astype(str))
    ownpts = nn[nn.site_id.isin(own)]
    keep = nn.site_id.isin(own) | near_any(nn.lat, nn.lon, ownpts.lat, ownpts.lon, DUP_M)
    return nn[keep].reset_index(drop=True)


def o10_counts(stations: pd.DataFrame, partitions, root: Path = WQP_ROOT) -> dict:
    """Lead ruling O10 (orbit_round3_lead_rulings_02.md): for the consumer dev_v6a, the same-date sample pairs at
    different stations within 100 m with the same variable, characteristic and unit.
    - **identical:** merged by ``load_wqp_v2`` (one is dropped);
    - **differing:** kept, because they are two measurements; also counted where they straddle two resampling
      units (role blocks of the cluster bootstrap).

    A sample is one station, one date, one (variable, characteristic, unit) (as wqp_v2). Values are compared for
    equality only, on non-test-role stations dated ≤ 2023 (``read_wqp_results``). Counts only: no value leaves."""
    from scipy.spatial import cKDTree

    res, _ = read_wqp_results(stations.site_id, root, partitions)
    if res.empty:
        return {"n_results": 0}
    res["date"] = pd.to_datetime(res.activity_start_date, errors="coerce").dt.strftime("%Y-%m-%d")
    cens = res["censored"].fillna(False).astype(bool) if "censored" in res else pd.Series(False, index=res.index)
    dl = pd.to_numeric(res.get("detection_limit"), errors="coerce") if "detection_limit" in res else \
        pd.Series(np.nan, index=res.index)
    val = pd.to_numeric(res["value"], errors="coerce")
    res["item"] = [f"{W._canon(v)}|{int(c)}|{W._canon(d)}" for v, c, d in zip(val, cens, dl)]
    key = list(W.SAMPLE_KEY)
    for k in key:
        res[k] = res[k].astype(str)
    res = res.sort_values(key + ["item"], kind="stable")
    smp = res.groupby(key, sort=False).item.agg(";".join).rename("sig").reset_index()
    st = stations.drop_duplicates("site_id").set_index("site_id")
    st = st[st.index.isin(set(smp.site_id))]
    tree = cKDTree(_xyz(st.lat.to_numpy(float), st.lon.to_numpy(float)))
    pairs = tree.query_pairs(r=DUP_M, output_type="ndarray")
    ids = st.index.to_numpy().astype(str)
    a, b = ids[pairs[:, 0]], ids[pairs[:, 1]]
    sp = pd.DataFrame({"site_a": np.where(a < b, a, b), "site_b": np.where(a < b, b, a)}).drop_duplicates()
    k = [c for c in key if c != "site_id"]
    A = sp.merge(smp.rename(columns={"site_id": "site_a"}), on="site_a")
    AB = A.merge(smp.rename(columns={"site_id": "site_b"}), on=["site_b", *k], suffixes=("_a", "_b"))
    blk = st["block"].astype(str)
    AB["straddle"] = blk.loc[AB.site_a].to_numpy() != blk.loc[AB.site_b].to_numpy()
    AB["identical"] = AB.sig_a.to_numpy() == AB.sig_b.to_numpy()
    tg = AB.characteristic.map(M.NAME_TO_TARGET).fillna("other")
    diff = ~AB.identical
    by = {t: {"pairs": int((tg == t).sum()), "identical_merged": int(((tg == t) & AB.identical).sum()),
              "differing_kept": int(((tg == t) & diff).sum()),
              "differing_straddling_two_role_blocks": int(((tg == t) & diff & AB.straddle).sum())}
          for t in sorted(set(tg))}
    return {"consumer": "dev_v6a (AquaCorr rows with WQP site-dates)", "n_results": int(len(res)),
            "n_samples": int(len(smp)), "n_station_pairs_100m": int(len(sp)),
            "sample_pairs_same_date_100m": int(len(AB)), "identical_merged": int(AB.identical.sum()),
            "differing_kept": int(diff.sum()), "differing_straddling_two_role_blocks": int((diff & AB.straddle).sum()),
            "by_target": by, "resampling_unit": "role block (orbit split v3)",
            "rule": "O10: identical samples merged by load_wqp_v2; differing samples are two measurements, kept"}


# ------------------------------------------------------------------------------------------- build (values)

def band_slots(t: pd.DataFrame, nms: list[int]) -> dict[str, list[int]]:
    """Per sensor, the nominal wavelengths whose ``rrs_<nm>_median`` is present in ≥ 50 % of its rows."""
    out = {}
    for s, g in t.groupby("sensor"):
        nn = g[[f"rrs_{nm}_median" for nm in nms]].notna().mean()
        out[str(s)] = [nm for nm in nms if nn[f"rrs_{nm}_median"] >= 0.5]
    bad = {s: len(b) for s, b in out.items() if not 4 <= len(b) <= N_SLOTS}
    if bad:
        raise RuntimeError(f"unexpected AquaCorr band count per sensor: {bad}")
    return out


def pack_spectra(t: pd.DataFrame, bands: dict[str, list[int]]) -> pd.DataFrame:
    """One row per acquisition: geometry plus slot arrays nm_k, med_k, std_k, cv_k (k < N_SLOTS; NaN = no band)."""
    out = pd.DataFrame({"matchup_id": t.matchup_id.astype(np.int64).to_numpy(),
                        "sensor": t.sensor.astype(str).to_numpy(),
                        "date": pd.to_datetime(t.date_satellite).to_numpy(),
                        "sza": t.sza.to_numpy(np.float32), "vza": t.vza.to_numpy(np.float32),
                        "raa": t.raa.to_numpy(np.float32),
                        "window_valid_pixels": t.window_valid_pixels.to_numpy(np.float32)})
    n = len(t)
    sens = t.sensor.astype(str).to_numpy()
    for k in range(N_SLOTS):
        arrs = {f"{p}_{k}": np.full(n, np.nan, np.float32) for p in ("nm", "med", "std", "cv")}
        for s, bl in bands.items():
            if k >= len(bl):
                continue
            m = sens == s
            nm = bl[k]
            arrs[f"nm_{k}"][m] = nm
            arrs[f"med_{k}"][m] = t.loc[m, f"rrs_{nm}_median"].to_numpy(np.float32)
            arrs[f"std_{k}"][m] = t.loc[m, f"rrs_{nm}_std"].to_numpy(np.float32)
            arrs[f"cv_{k}"][m] = t.loc[m, f"rrs_{nm}_cv"].to_numpy(np.float32)
        for name, a in arrs.items():
            out[name] = a
    return out


def read_spectra(ids, path: Path = AQUACORR) -> tuple[pd.DataFrame, dict]:
    import pyarrow.parquet as pq

    names = pq.ParquetFile(path).schema_arrow.names
    nms = sorted({int(m.group(1)) for n in names for m in [re.match(r"rrs_(\d+)_median$", n)] if m})
    cols = ["matchup_id", "sensor", "date_satellite", "sza", "vza", "raa", "window_valid_pixels"] + \
        [f"rrs_{nm}_{s}" for nm in nms for s in ("median", "std", "cv")]
    t = pq.read_table(path, columns=cols, filters=[("matchup_id", "in", sorted(int(i) for i in ids))]).to_pandas()
    bands = band_slots(t, nms)
    return pack_spectra(t, bands), bands


def aquacorr_label_rules(t: pd.DataFrame) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    """AquaCorr-valued labels (§4.3 'other rows'). Returns (labels, audit counts, per-row K4 flags)."""
    out = pd.DataFrame({"matchup_id": t.matchup_id.astype(np.int64).to_numpy()})
    flags = pd.DataFrame({"matchup_id": out.matchup_id.to_numpy()})
    audit = {}
    for tgt, c in AQ_COL.items():
        v = pd.to_numeric(t[f"{c}_value"], errors="coerce").to_numpy(float)
        has = (pd.to_numeric(t[f"{c}_n_same_day"], errors="coerce").fillna(0).to_numpy() > 0) & np.isfinite(v)
        flag = pd.to_numeric(t[f"{c}_srcflag"], errors="coerce").fillna(0).astype(np.int64).to_numpy()
        outlier = ((flag >> OUTLIER_BIT) & 1) == 1
        in_vivo = ((flag & METHOD_MASK) == IN_VIVO) if tgt == "chla" else np.zeros(len(t), bool)
        unit = t[f"{c}_unit"].astype(object).where(t[f"{c}_unit"].notna(), "").astype(str)
        if tgt == "turbidity":
            unit_ok = np.isin(D.turbidity_unit_class(unit), D.TURBIDITY_FIT_CLASSES)
        else:
            unit_ok = unit.isin(AQ_UNITS[tgt]).to_numpy()
        lo, hi = D.VALID[tgt]
        with np.errstate(invalid="ignore"):
            rng_ok = (v >= lo) & (v <= hi)
        keep = has & ~outlier & ~in_vivo & unit_ok & rng_ok
        out[tgt] = np.where(keep, v, np.nan)
        judged = has & ~outlier & ~in_vivo
        flags[f"{tgt}_judged"] = judged
        flags[f"{tgt}_fail"] = judged & ~(unit_ok & rng_ok)
        audit[tgt] = {"n_with_value": int(has.sum()), "n_outlier": int((has & outlier).sum()),
                      "n_in_vivo": int((has & in_vivo).sum()), "n_unit_fail": int((has & ~unit_ok).sum()),
                      "n_range_fail": int((has & unit_ok & ~rng_ok).sum()), "n_kept": int(keep.sum())}
    return out, audit, flags


def aquacorr_labels(ids, path: Path = AQUACORR):
    import pyarrow.parquet as pq

    cols = ["matchup_id"] + [f"{c}_{s}" for c in AQ_COL.values() for s in ("value", "n_same_day", "srcflag", "unit")]
    t = pq.read_table(path, columns=cols, filters=[("matchup_id", "in", sorted(int(i) for i in ids))]).to_pandas()
    return aquacorr_label_rules(t)


def k4(flags: pd.DataFrame, train_ids) -> dict:
    """K4 over train-role (fit + inner) rows: per target, AquaCorr-value unit/range failure share."""
    f = flags[flags.matchup_id.isin(np.asarray(train_ids, np.int64))]
    out = {}
    for t in TARGETS:
        n = int(f[f"{t}_judged"].sum())
        bad = int(f[f"{t}_fail"].sum())
        share = bad / n if n else 0.0
        out[t] = {"n_judged": n, "n_fail": bad, "share": share, "dropped": bool(share > K4_MAX_FAIL)}
    return out


def wqp_label_rules(res: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Harmonised WQP result rows (wqp_v2 columns, with depth_m) -> per (site_id, dkey) the four targets.

    Order: v2 same-day duplicate-station merge; surface rule (depth_m as result depth); unit factors; turbidity
    unit class; median per site, date and target; valid range. Returns (labels, report)."""
    res = res.copy()
    res["date"] = pd.to_datetime(res.activity_start_date, errors="coerce").dt.strftime("%Y-%m-%d")
    res, drep = W.dedupe_same_day_stations(res)
    for col in ("result_depth", "activity_depth", "activity_top_depth"):
        if col in res.columns and pd.to_numeric(res[col], errors="coerce").notna().any():
            raise RuntimeError(f"unexpected WQX depth field {col} in harmonised rows")
    plain = res.drop(columns=["depth_m"])
    surf = M.wqp_surface_samples(plain.assign(result_depth=pd.to_numeric(res["depth_m"], errors="coerce"),
                                              result_depth_unit="m"), None)
    surf = surf[surf.target.isin(TARGETS) & surf.value.notna()].copy()
    surf["dkey"] = pd.to_datetime(surf.date).dt.strftime("%Y%m%d")
    fac = np.array([D.WQP_UNIT_FACTORS.get(t, {}).get(u, np.nan) for t, u in zip(surf.target, surf.unit)], float)
    surf["v"] = surf.value.to_numpy(float) * fac
    k = ["site_id", "dkey", "target"]
    n_judged = int(surf.groupby(k).ngroups) if len(surf) else 0
    ok = surf[np.isfinite(surf.v)]
    tb = ok[ok.target == "turbidity"]
    tu = tb.groupby(["site_id", "dkey"]).unit.agg(lambda u: "|".join(sorted(set(map(str, u)))))
    cls = pd.Series(D.turbidity_unit_class(tu), index=tu.index) if len(tu) else pd.Series(dtype=object)
    good = set(cls[np.isin(cls.to_numpy(), D.TURBIDITY_FIT_CLASSES)].index)
    keep_tb = [ix in good for ix in zip(tb.site_id, tb.dkey)]
    ok = pd.concat([ok[ok.target != "turbidity"], tb[np.asarray(keep_tb, bool)]], ignore_index=True)
    lab = ok.groupby(k).v.median().rename("v").reset_index()
    lo = lab.target.map({t: D.VALID[t][0] for t in TARGETS}).to_numpy(float)
    hi = lab.target.map({t: D.VALID[t][1] for t in TARGETS}).to_numpy(float)
    inr = (lab.v.to_numpy() >= lo) & (lab.v.to_numpy() <= hi)
    lab = lab[inr]
    wide = lab.pivot_table(index=["site_id", "dkey"], columns="target", values="v", aggfunc="first").reset_index()
    wide.columns.name = None
    for t in TARGETS:
        if t not in wide.columns:
            wide[t] = np.nan
    rep = {"dedupe": drep, "n_surface_samples": int(len(surf)),
           "n_unit_factor_unknown": int((~np.isfinite(fac)).sum()),
           "turbidity_site_date_classes": {str(a): int(b) for a, b in cls.value_counts().items()},
           "n_site_date_target_judged": n_judged, "n_site_date_target_out_of_range": int((~inr).sum()),
           "n_labels": int(len(lab))}
    return wide[["site_id", "dkey", *TARGETS]], rep


def read_wqp_results(stations, root: Path = WQP_ROOT, partitions: list[str] | None = None) -> tuple[pd.DataFrame, list]:
    """Harmonised target-characteristic rows of the given stations dated ≤ 2023-12-31. The date filter is applied
    at read time, so no value dated 2024 or later is loaded. Sidecars are never read."""
    import pyarrow.parquet as pq

    names = sorted({n for t in TARGETS for n in M.WQP_TARGETS[t]})
    sts = sorted({str(s) for s in stations})
    parts, used = [], []
    for v in (partitions if partitions is not None else wqp_target_partitions(root)):
        f = root / f"variable={v}" / "data.parquet"
        sch = pq.ParquetFile(f).schema_arrow
        cols = [c for c in WQP_RESULT_COLS if c in sch.names]
        typ = str(sch.field("activity_start_date").type)
        end = (_dt.date(2023, 12, 31) if typ.startswith("date") else
               _dt.datetime(2023, 12, 31, 23, 59, 59) if typ.startswith("timestamp") else END.strftime("%Y-%m-%d"))
        df = pq.read_table(f, columns=cols, filters=[("site_id", "in", sts), ("characteristic", "in", names),
                                                     ("activity_start_date", "<=", end)]).to_pandas()
        df.insert(0, "variable", v)
        parts.append(df)
        used.append(f)
    res = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["variable", *WQP_RESULT_COLS])
    return res, used


# ----------------------------------------------------------------------------------------------------- audit

def audit_ids(artifacts: dict, x: pd.DataFrame, testl: set, ts_keys: set) -> dict:
    """§4.5 item 3: no protected id, no Test-L id and no Test-S scene key in any artefact; every id inside the pool.

    ``artifacts`` maps a name to the AquaCorr matchup ids it holds; ``x`` is the flagged key table. Raises on any
    hit."""
    xi = x.set_index("matchup_id")
    rep = {}
    for name, ids in artifacts.items():
        ids = np.unique(np.asarray(ids, np.int64))
        unknown = ~np.isin(ids, xi.index.to_numpy())
        if unknown.any():
            raise RuntimeError(f"audit: {name} holds {int(unknown.sum())} ids absent from AquaCorr")
        sub = xi.loc[ids]
        key = (sub.mgrs_tile.astype("string") + "|" + sub.dkey).fillna("").to_numpy().astype(str)
        rep[name] = {"n_ids": int(len(ids)), "protected": int(sub.protected.sum()),
                     "testL": int(np.isin(ids.astype(str), list(testl)).sum()),
                     "testS_scene_key": int((sub.sensor.isin(S2).to_numpy() & np.isin(key, list(ts_keys))).sum()),
                     "outside_pool": int((~sub.pool.to_numpy(bool)).sum())}
        if any(v for k, v in rep[name].items() if k != "n_ids"):
            raise RuntimeError(f"audit: {name}: {rep[name]}")
    return rep
