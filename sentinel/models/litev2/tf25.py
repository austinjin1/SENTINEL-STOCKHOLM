# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Block TF25 (project Round 3, Dec 2026): NAIP 2024–25 imagery × WQP samples dated 2024 or later, at water bodies
that contributed no Lite training or development row.

Governing text: ``docs/plans/round3/LEAD_RULINGS_ROUND3_20261207_part2.md`` F2, ``RESERVATIONS_ROUND3.md`` (WQP rows
dated 2024-01-01 or later), and ``docs/preregistration/lite_round3_amendment.md`` (entry 23).

**Imagery and keys only.** This module never loads a value column of any WQP table: only
:data:`WQP_META_COLS` (identifiers, coordinates, site type, HUC8, state, sample date) are read, from the harmonised
QC-passed partitions ``wqp_discrete/variable=<v>/data.parquet``. It never calls ``matchups.load_wqp`` (review W6).
Label presence and values are joined later, through M2's ``load_wqp_v2``, and values only inside M7's sealed look.

Strata (from frozen roles; no new randomisation). Water bodies come from the frozen
``lite.data.water_body_groups`` run over every Lite site, every P2 lock site and every TF25 candidate site:

- ``test_tf25`` (primary): no national-2b chip and no P2 site of any evaluation, development or training role.
  Water bodies whose only Lite chips are role ``excluded`` count as unseen.
- ``dev_tf25`` (descriptive): holds val / val_n / val_p2 rows and no training row.
- ``known_tf25`` (descriptive): holds a national-2b ``train`` or ``train_p2`` row.
- ``spent4_tf25`` (descriptive): holds 4-state ``test`` / ``test_time`` rows only (F2b).
- dropped: Test-N, ``test_time_n`` or ``test_p2`` water bodies (F2c), and every water body holding a site whose M2
  orbit-v3 role is test (F2a, conservative reading: lake or not).
"""

from __future__ import annotations

import hashlib
import json
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from ...core import paths
from ...data.reserved import _bare, assert_no_reserved, is_reserved
from . import p2 as P2

# --------------------------------------------------------------------------- parameters (pinned in entry 23)
DATE_MIN, DATE_MAX = "2024-01-01", "2026-11-30"
NAIP_YEARS = (2024, 2025)
WINDOW_D = {"secchi": 7, "turbidity": 1, "turb_ntru": 1, "turb_fnu": 1, "tss": 1, "ssc": 1, "chla": 1}
TARGET_VARS = {"secchi": ("secchi",), "turbidity": ("turbidity_ntu",), "turb_ntru": ("turbidity_ntru",),
               "turb_fnu": ("turbidity_fnu",), "tss": ("tss",), "ssc": ("ssc",),
               "chla": ("chla", "chla_corrected", "chla_uncorrected")}
WQP_META_COLS = list(P2.WQP_META_COLS)          # site_id, state, huc8, lat, lon, site_type, activity_start_date
CLASSES = P2.CLASSES                            # river_stream, canal, lake_reservoir, estuary_coastal
CONUS_STATES = ("al az ar ca co ct de fl ga id il in ia ks ky la me md ma mi mn ms mo mt ne nv nh nj nm ny nc nd "
                "oh ok or pa ri sc sd tn tx ut vt va wa wv wi wy").split()
TARGET_GSD, CHIP = 0.6, 256                     # finer GSD is 2x2 block-averaged to 0.6 m before writing
WB_PARAMS = dict(P2.WB_PARAMS)                  # radius 2 km, same name within 40 km (+ HUC8 flowing, HydroLAKES)
BUFFER_KM = 2.0
# A2 / A3 / D1: floors and the planning-MDE rule per cell (target x stratum), pinned before any label is read.
FLOORS = {"min_chips": 200, "min_units": 60, "min_effective_units": 40}
MDE_FACTOR = 1.65   # (z one-sided Holm-6 2.39 + z power-0.80 0.84) / 1.96
MDE_REF = {          # registered paired CI half-width h and its effective water bodies (national-2 val ∪ val_n)
    "secchi": {"h": 3.98, "n_eff": 92.0, "row": "c1a2d428364e"},
    "turbidity": {"h": 28.0, "n_eff": 29.86, "row": "ec634f9c94d3"},
    "tss": {"h": 14.9, "n_eff": 29.39, "row": "8def7333702d"},
}
COMMITTED_EFFECT = {"secchi": 3.5, "turbidity": 8.0, "tss": 8.0}   # F3(f), MdSA points
STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1/search"


def out_dir() -> Path:
    return paths.ensure(paths.processed("naip_matchups") / "lite_tf25")


def chip_store() -> Path:
    return paths.processed("naip_chips") / "lite_tf25"


LOCK_FILE = paths.REPO_ROOT / "docs" / "preregistration" / "lite_tf25_lock.json"


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha256_frame(df: pd.DataFrame) -> str:
    return hashlib.sha256(pd.util.hash_pandas_object(df.reset_index(drop=True), index=False).values.tobytes()
                          ).hexdigest()


def mde_icc1(target: str, units: float) -> float:
    """Planning MDE at icc 1.0 (A2): one observation per unit, h scaled by sqrt(n_eff_ref / units)."""
    r = MDE_REF[target]
    return float("inf") if units <= 0 else MDE_FACTOR * r["h"] * float(np.sqrt(r["n_eff"] / units))


def effective(groups: pd.Series) -> float:
    c = groups.value_counts()
    return float(c.sum() ** 2 / (c ** 2).sum()) if len(c) else 0.0


# --------------------------------------------------------------------------- WQP keys (no value column)
def wqp_keys(log=print) -> tuple[pd.DataFrame, dict]:
    """One row per (site, sample date, target) in the window, from the harmonised partitions; metadata only."""
    import pyarrow.dataset as ds

    from ...data.matchups import site_class

    lo = pd.Timestamp(DATE_MIN) - pd.Timedelta(days=max(WINDOW_D.values()) + 1)
    hi = pd.Timestamp(DATE_MAX)
    parts, shas = [], {}
    for t, vs in TARGET_VARS.items():
        for v in vs:
            f = paths.processed("wqp_discrete") / f"variable={v}" / "data.parquet"
            shas[v] = sha256_file(f)
            tab = ds.dataset(f, format="parquet").to_table(
                columns=WQP_META_COLS,
                filter=(ds.field("activity_start_date") >= lo) & (ds.field("activity_start_date") <= hi))
            d = tab.to_pandas()
            d["target"] = t
            parts.append(d)
            log(f"WQP keys {v}: {len(d)} rows")
    k = pd.concat(parts, ignore_index=True)
    k["date"] = pd.to_datetime(k["activity_start_date"], errors="coerce").dt.normalize()
    k = k.dropna(subset=["date", "lat", "lon"])
    k = k[(k["date"] >= pd.Timestamp(DATE_MIN)) & (k["date"] <= hi)]
    k["site_class"] = site_class(k["site_type"]).to_numpy()
    k = k[k["site_class"].isin(CLASSES) & P2._in_conus(k["lat"], k["lon"])
          & ~k["state"].fillna("").astype(str).str.upper().isin(P2.NON_CONUS_STATES)]
    k = k.drop_duplicates(["site_id", "date", "target"])[["site_id", "state", "huc8", "lat", "lon", "site_class",
                                                            "date", "target"]].reset_index(drop=True)
    return k, {"wqp_partition_sha256": shas, "key_rows": int(len(k)), "key_sites": int(k["site_id"].nunique())}


def site_exclusions(k: pd.DataFrame, counts: dict) -> pd.DataFrame:
    """Reserved 729 sonde sites; M1 sonde_split test sites; M6 Track-N test stations (same rules as P2 §8.2)."""
    k = k[~k["site_id"].map(is_reserved)]
    counts["key_sites_after_reserved_729"] = int(k["site_id"].nunique())
    m1 = {_bare(a): b for a, b in json.loads(
        (paths.REPO_ROOT / "docs/preregistration/sonde_split.json").read_text())["site_role"].items()}
    k = k[[not (s.startswith("USGS-") and m1.get(_bare(s)) == "test") for s in k["site_id"]]]
    counts["key_sites_after_m1_test"] = int(k["site_id"].nunique())
    m6 = json.loads((paths.REPO_ROOT / "docs/preregistration/hydromet_track_n_stations.json").read_text())["role_of"]
    m6_test = {a.split(":", 1)[-1] for a, b in m6.items() if b == "test"}
    k = k[~k["site_id"].isin(m6_test)]
    counts["key_sites_after_m6_track_n_test"] = int(k["site_id"].nunique())
    return k


# --------------------------------------------------------------------------- NAIP catalogue (metadata only)
def _post(body: dict, retries: int = 6) -> dict:
    req = urllib.request.Request(STAC_URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    last = None
    for k in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.load(r)
        except Exception as e:  # noqa: BLE001 — transient HTTP errors: back off
            last = e
            time.sleep(min(60, 3 * 2 ** k))
    raise RuntimeError(f"STAC search failed: {last!r}")


def light_catalogue(log=print) -> pd.DataFrame:
    """Every NAIP item of NAIP_YEARS on Planetary Computer: id, state, year, acquisition date, GSD, bbox."""
    f = out_dir() / "catalogue_light.parquet"
    if f.exists():
        return pd.read_parquet(f)
    rows = []
    for yr in NAIP_YEARS:
        for st in CONUS_STATES:
            body = {"collections": ["naip"], "limit": 1000, "filter-lang": "cql2-json",
                    "filter": {"op": "and", "args": [{"op": "=", "args": [{"property": "naip:year"}, str(yr)]},
                                                      {"op": "=", "args": [{"property": "naip:state"}, st]}]},
                    "fields": {"include": ["id", "bbox", "properties.datetime", "properties.gsd"],
                               "exclude": ["assets", "links", "geometry"]}}
            n = 0
            while True:
                d = _post(body)
                for it in d.get("features", []):
                    p = it.get("properties", {})
                    b = it["bbox"]
                    rows.append((it["id"], st, yr, p["datetime"][:10], p.get("gsd"), b[0], b[1], b[2], b[3]))
                    n += 1
                nxt = [x for x in d.get("links", []) if x.get("rel") == "next"]
                if not nxt or not d.get("features"):
                    break
                body = nxt[0]["body"]
            if n:
                log(f"NAIP {yr} {st}: {n} items")
    cat = pd.DataFrame(rows, columns=["item_id", "state", "year", "date", "gsd", "xmin", "ymin", "xmax", "ymax"])
    cat = cat.drop_duplicates("item_id").sort_values("item_id").reset_index(drop=True)
    cat.to_parquet(f, index=False)
    return cat


def bbox_pairs(k: pd.DataFrame, cat: pd.DataFrame) -> pd.DataFrame:
    """(site, item) pairs where the site lies in the item bbox and some sample of a target is within that target's
    window of the acquisition date. Keys only."""
    G = 0.05
    grid: dict[tuple[int, int], list[int]] = {}
    X0, Y0, X1, Y1 = (cat[c].to_numpy(float) for c in ("xmin", "ymin", "xmax", "ymax"))
    for i in range(len(cat)):
        for gx in range(int(np.floor(X0[i] / G)), int(np.floor(X1[i] / G)) + 1):
            for gy in range(int(np.floor(Y0[i] / G)), int(np.floor(Y1[i] / G)) + 1):
                grid.setdefault((gx, gy), []).append(i)
    cdate = pd.to_datetime(cat["date"]).to_numpy("datetime64[D]").astype(np.int64)
    sites = k.drop_duplicates("site_id")[["site_id", "lat", "lon"]]
    inside: dict[str, list[int]] = {}
    for s, la, lo in zip(sites["site_id"], sites["lat"].to_numpy(float), sites["lon"].to_numpy(float)):
        c = grid.get((int(np.floor(lo / G)), int(np.floor(la / G))), [])
        hit = [i for i in c if X0[i] <= lo <= X1[i] and Y0[i] <= la <= Y1[i]]
        if hit:
            inside[s] = hit
    kk = k[k["site_id"].isin(inside)]
    sd = kk["date"].to_numpy("datetime64[D]").astype(np.int64)
    out = []
    for (s, t, d) in zip(kk["site_id"].to_numpy(), kk["target"].to_numpy(), sd):
        w = WINDOW_D[t]
        for i in inside[s]:
            dt = int(d - cdate[i])
            if abs(dt) <= w:
                out.append((s, cat["item_id"].iat[i], t, dt))
    return pd.DataFrame(out, columns=["site_id", "item_id", "target", "dt_days"])


def full_items(item_ids, log=print) -> dict[str, dict]:
    """Full STAC items (assets, geometry) by id, cached as JSON lines."""
    from ...data.sources import stac as S

    f = out_dir() / "items.jsonl"
    items: dict[str, dict] = {}
    if f.exists():
        for line in f.read_text().splitlines():
            it = json.loads(line)
            items[it["id"]] = it
    todo = sorted(set(item_ids) - set(items))
    with open(f, "a") as fh:
        for j in range(0, len(todo), 100):
            for it in S.stac_search(S.MPC, collections=[S.NAIP_MPC], ids=todo[j:j + 100], limit=100):
                if it["id"] not in items:
                    items[it["id"]] = it
                    fh.write(json.dumps(it, separators=(",", ":")) + "\n")
            if (j // 100) % 10 == 0:
                log(f"full NAIP items {min(j + 100, len(todo))}/{len(todo)}")
    return items


# --------------------------------------------------------------------------- strata (frozen roles only)
def lite_site_roles() -> dict[str, set]:
    """site_id -> set of national-2b chip roles (keys and roles only)."""
    lab = pd.read_parquet(paths.processed("lite_labels") / "labels_national2b.parquet",
                          columns=["naip_chip_id", "site_id"])
    role = json.loads((paths.REPO_ROOT / "docs/preregistration/lite_split_national2b.json").read_text())["chip_role"]
    lab["role"] = lab["naip_chip_id"].astype(str).map(role)
    return lab.groupby("site_id")["role"].agg(lambda s: set(s.dropna())).to_dict()


def p2_sites() -> pd.DataFrame:
    rec = P2.load_lock()
    return pd.DataFrame([{"site_id": s["site_id"], "lat": s["lat"], "lon": s["lon"], "name": "",
                          "site_class": s["site_class"], "huc8": s["huc8"], "p2_role": w["role"]}
                         for w in rec["water_bodies"] for s in w["sites"]])


def stratum_of(roles: set) -> str:
    if roles & {"train", "train_p2"}:
        return "known_tf25"
    if roles & {"val", "val_n", "val_p2"}:
        return "dev_tf25"
    if roles & {"test_n", "test_time_n", "test_p2"}:
        return "dropped_reserved"
    if roles & {"test", "test_time"}:
        return "spent4_tf25"
    return "test_tf25"


def orbit_test_role(lat, lon) -> np.ndarray:
    """M2 orbit-v3 role == test for the point (lake or not), M2's own rule; no M2 cache is written."""
    from ..orbit import split as OS

    lk = OS.assign_lakes(np.asarray(lon, float), np.asarray(lat, float), use_cache=False, log=lambda *_: None)
    a = OS.assign(np.asarray(lon, float), np.asarray(lat, float), np.full(len(lk), "2024-06-01"), lakes=lk,
                  log=lambda *_: None)
    return a["role"].to_numpy() == "test"


def build_plan(log=print) -> tuple[pd.DataFrame, dict, dict]:
    """Pairs (site, NAIP item) with targets in window, water body and stratum; counts; items. Keys only."""
    from ...data import naip as N
    from ...eval.splits import nearest_distance_km
    from ..lite import data as D

    counts: dict = {"built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    k, kc = wqp_keys(log)
    counts.update(kc)
    k = site_exclusions(k, counts)
    cat = light_catalogue(log)
    counts["naip_items_by_year"] = cat.groupby("year").size().to_dict()
    counts["naip_states_by_year"] = {int(y): sorted(g["state"].unique()) for y, g in cat.groupby("year")}
    counts["naip_gsd_by_year"] = {int(y): g["gsd"].round(2).value_counts().to_dict() for y, g in cat.groupby("year")}
    bp = bbox_pairs(k, cat)
    counts["bbox_pairs"] = int(len(bp))
    items = full_items(sorted(bp["item_id"].unique()), log)
    icat = pd.DataFrame([{"item_id": i, "date": it["properties"]["datetime"][:10],
                          "year": int(it["properties"].get("naip:year", 0)), "gsd": it["properties"].get("gsd"),
                          "geometry": json.dumps(it["geometry"])} for i, it in items.items()])
    s = k.drop_duplicates("site_id")[["site_id", "lat", "lon", "state", "huc8", "site_class"]].copy()
    s = s[s["site_id"].isin(set(bp["site_id"]))].reset_index(drop=True)
    s["point_key"] = s["site_id"]
    si = N.sites_in_items(s, icat)                          # exact footprint; one item per site and date
    ok = set(zip(si["point_key"], si["item_id"]))
    bp = bp[[(a, b) in ok for a, b in zip(bp["site_id"], bp["item_id"])]]
    counts["footprint_pairs"] = int(len(bp))
    # --- water bodies over every Lite site, every P2 lock site and every TF25 site
    lite = P2.lite_sites()
    p2s = p2_sites()
    tsite = s[s["site_id"].isin(set(bp["site_id"]))].copy()
    names = pd.read_parquet(paths.processed("wqp_discrete") / "_stations.parquet", columns=["site_id", "name"])
    tsite["name"] = tsite["site_id"].map(names.drop_duplicates("site_id").set_index("site_id")["name"]).fillna("")
    cols = ["site_id", "lat", "lon", "name", "site_class", "huc8"]
    allsites = pd.concat([lite[cols].assign(src="lite"), p2s[cols].assign(src="p2"),
                          tsite[cols].assign(src="tf25")], ignore_index=True)
    allsites["name"] = allsites["name"].fillna("")
    allsites = allsites.drop_duplicates("site_id").reset_index(drop=True)
    hylak = D.hydrolakes_ids(allsites, use_cache=False)
    wb = D.water_body_groups(allsites, WB_PARAMS["radius_km"], WB_PARAMS["name_km"], hylak)
    allsites["wb"] = allsites["site_id"].map(wb)
    lroles = lite_site_roles()
    p2role = dict(zip(p2s["site_id"], p2s["p2_role"]))
    allsites["roles"] = [set(lroles.get(a, set())) | ({p2role[a]} if a in p2role else set())
                         | ({"lite_unmapped"} if (src == "lite" and a not in lroles) else set())
                         for a, src in zip(allsites["site_id"], allsites["src"])]
    wb_roles = allsites.groupby("wb")["roles"].agg(lambda r: set().union(*r))
    # unmapped Lite sites are treated as seen (conservative): they make the water body "known"
    strata = {w: ("known_tf25" if "lite_unmapped" in r else stratum_of(r)) for w, r in wb_roles.items()}
    tsite["wb"] = tsite["site_id"].map(wb)
    tsite["hylak_id"] = tsite["site_id"].map(hylak).astype("Int64")
    tsite["stratum"] = tsite["wb"].map(strata)
    # --- M2: drop every water body holding a TF25 site whose orbit-v3 role is test (F2a)
    m2 = orbit_test_role(tsite["lat"], tsite["lon"])
    m2_wb = set(tsite.loc[m2, "wb"])
    counts["tf25_sites_m2_test_role"] = int(m2.sum())
    counts["tf25_water_bodies_dropped_m2"] = len(m2_wb)
    tsite.loc[tsite["wb"].isin(m2_wb), "stratum"] = "dropped_m2"
    # --- buffer: a primary site within BUFFER_KM of any training site is not primary
    trn = allsites[[bool(r & {"train", "train_p2"}) for r in allsites["roles"]]]
    prim = tsite["stratum"] == "test_tf25"
    if prim.any() and len(trn):
        d = nearest_distance_km(tsite.loc[prim, "lat"], tsite.loc[prim, "lon"], trn["lat"], trn["lon"])
        near = tsite.loc[prim].index[np.asarray(d) <= BUFFER_KM]
        tsite.loc[near, "stratum"] = "dropped_buffer"
        counts["primary_sites_dropped_buffer"] = int(len(near))
    pairs = bp.merge(tsite[["site_id", "lat", "lon", "state", "huc8", "site_class", "wb", "hylak_id", "stratum"]],
                     on="site_id", how="left")
    pairs = pairs.merge(icat[["item_id", "date", "year", "gsd"]].rename(columns={"date": "naip_date",
                                                                                 "year": "naip_year"}),
                        on="item_id", how="left")
    assert_no_reserved(pairs["site_id"].tolist(), "lite TF25 pairs")
    assert not pairs["stratum"].isna().any()
    counts["pairs_by_stratum_target"] = (pairs.groupby(["stratum", "target"]).size().unstack(fill_value=0)
                                         .to_dict(orient="index"))
    return pairs.reset_index(drop=True), counts, items


def cell_counts(pairs: pd.DataFrame, stratum: str = "test_tf25") -> dict:
    """Per target: chips (site, item), sites, units (water bodies), effective units, planning MDE at icc 1.0."""
    out = {}
    p = pairs[pairs["stratum"] == stratum]
    for t, g in p.groupby("target"):
        chips = g.drop_duplicates(["site_id", "item_id"])
        rec = {"chips": int(len(chips)), "sites": int(g["site_id"].nunique()), "units": int(g["wb"].nunique()),
               "effective_units_rowweighted": round(effective(chips["wb"]), 2)}
        if t in MDE_REF:
            rec["mde_icc1"] = round(mde_icc1(t, rec["units"]), 3)
            rec["committed_effect"] = COMMITTED_EFFECT[t]
            rec["confirmatory_by_counts"] = bool(rec["chips"] >= FLOORS["min_chips"]
                                                 and rec["units"] >= FLOORS["min_units"]
                                                 and rec["effective_units_rowweighted"] >= FLOORS["min_effective_units"]
                                                 and rec["mde_icc1"] <= COMMITTED_EFFECT[t])
        out[t] = rec
    return out


# --------------------------------------------------------------------------- chips (imagery only)
def block_mean_2x2(a: np.ndarray) -> np.ndarray:
    """(4, 2H, 2W) uint8 -> (4, H, W); a block with any all-zero (outside-image) sub-pixel becomes 0."""
    c, h2, w2 = a.shape
    h, w = h2 // 2, w2 // 2
    valid = (a > 0).any(axis=0).reshape(h, 2, w, 2).all(axis=(1, 3))
    m = a.reshape(c, h, 2, w, 2).astype(np.float32).mean(axis=(2, 4))
    out = np.rint(m).clip(0, 255).astype(np.uint8)
    out[:, ~valid] = 0
    return out


def extract(req: pd.DataFrame, items: dict[str, dict], workers: int = 4, log=print) -> dict:
    """``req``: request_key, item_id, lon, lat (+ passthrough). Chips are 256x256 at 0.6 m (native 0.6 m, or 2x2
    block mean of native 0.3 m), the site at pixel (128, 128); per-DOQQ scene statistics as the national build."""
    import threading
    from collections import defaultdict
    from concurrent.futures import ThreadPoolExecutor, as_completed

    from ...data import chips as C
    from ...data import naip as N
    from ...data.sources import stac as S

    sem = {**N.NAIP_SEMANTICS, "grid": "0.6 m: native 0.6 m, or the 2x2 block mean of native 0.3 m (a block with "
                                       "an outside-image sub-pixel is 0); 256x256; point at pixel (128, 128)"}
    w = C.ChipWriter(chip_store(), layers=N.NAIP_LAYERS, dtype="uint8", semantics=sem)
    stats_path = out_dir() / "naip_scene_stats.parquet"
    stats = pd.read_parquet(stats_path) if stats_path.exists() else pd.DataFrame()
    have = set(stats["naip_item_id"]) if len(stats) else set()
    lock = threading.Lock()
    counts: dict = defaultdict(int)
    todo = req[~req["request_key"].map(w.is_done) & req["item_id"].isin(items.keys())]
    groups = list(todo.groupby("item_id"))
    log(f"TF25 extraction: {len(todo)} requests in {len(groups)} DOQQs")
    new_stats: list[dict] = []

    def task(iid: str, g: pd.DataFrame):
        item = items[iid]
        gsd = float(item["properties"].get("gsd") or 0.6)
        f = 2 if gsd < 0.45 else 1
        meta_cols = [c for c in g.columns if c != "request_key"]
        try:
            if iid not in have:
                st = S.naip_scene_stats(item)
                with lock:
                    new_stats.append(st)
                    have.add(iid)
            pts = list(zip(g["lon"].astype(float), g["lat"].astype(float)))
            arrs, grids, info = S.read_naip_chips(item, pts, CHIP * f)
            for (k, (_, r)), a, gr in zip(zip(g["request_key"], g.iterrows()), arrs, grids):
                if f == 2:
                    a = block_mean_2x2(a)
                row = {**{c: r[c] for c in meta_cols}, "naip_item_id": iid,
                       "naip_date": S.naip_acquisition_date(item), "gsd_m": TARGET_GSD if f == 2 else info["gsd"],
                       "gsd_native_m": info["gsd"], "chip_crs": gr.crs, "chip_left": gr.bounds[0],
                       "chip_top": gr.bounds[3], **N.naip_chip_features(a)}
                if (a[:, CHIP // 2, CHIP // 2] == 0).all():
                    w.add(k, None, row, status="outside_image")
                    counts["outside_image"] += 1
                else:
                    w.add(k, a, row, status="ok")
                    counts["ok"] += 1
        except Exception as e:  # noqa: BLE001
            for k in g["request_key"]:
                w.add(k, None, {"naip_item_id": iid}, status=f"error:{type(e).__name__}:{str(e)[:120]}")
            counts["error"] += len(g)

    def flush_stats():
        nonlocal stats
        with lock:
            if new_stats:
                stats = pd.concat([stats, pd.DataFrame(new_stats)], ignore_index=True) if len(stats) \
                    else pd.DataFrame(new_stats)
                new_stats.clear()
                C.normalise_columns(stats).to_parquet(stats_path, index=False)

    t0 = time.time()
    with ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(task, iid, g) for iid, g in groups]
        for n, fu in enumerate(as_completed(futs), 1):
            fu.result()
            if n % 50 == 0:
                log(f"TF25 DOQQs {n}/{len(groups)} ({n / (time.time() - t0) * 3600:.0f}/h) {dict(counts)}")
                flush_stats()
    w.flush()
    flush_stats()
    return dict(counts)


def eligibility_table() -> pd.DataFrame:
    """Label-free water eligibility of every extracted chip (P2 rule: >= 50 m2 dark-NIR water within 30 m)."""
    from ...data import chips as C
    from .p2_index import water_eligibility

    idx = C.consolidate(chip_store())
    idx = idx[idx["status"] == "ok"].reset_index(drop=True)
    store = C.ChipStore(chip_store())
    el = []
    for j in range(0, len(idx), 512):
        g = idx.iloc[j:j + 512]
        arr = np.stack([store.load(c) for c in g["chip_id"]])
        el.append(water_eligibility(arr, g["gsd_m"].to_numpy(float)))
    store.close()
    return pd.concat([idx[["request_key", "chip_id"]].reset_index(drop=True),
                      pd.concat(el, ignore_index=True)], axis=1)
