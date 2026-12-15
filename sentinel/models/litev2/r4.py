# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""SENTINEL-Lite round 4 (development only): the FRESH-S block, its dev analogue VAL-PM7, and the guards.

FRESH-S (``docs/plans/round4/M7_round4_plan.md`` §5, as fixed by lead ruling 01 of 2026-12-15, row
``af45a39b4184``) is the set of lake/reservoir Secchi chips of the national-2b label table in water bodies whose
*every* chip has role ``excluded`` in ``lite_split_national2b.json``, minus the exclusions listed in
``build_lite_r4_fresh_lock.py``. It is defined and locked from KEY and PRESENCE columns only: no ``y_*``, ``cens_*``
or ``lim_*`` column is ever read by this module.

Lock versions: ``lite_r4_fresh_lock.json`` (row ``deb936ea7590``) and ``lite_r4_fresh_lock_02.json`` (row
``fa0e3d415404``) are SUPERSEDED by ``lite_r4_fresh_lock_03.json`` (lead ruling 02, row ``94859ee60225``).

Guards:
- :func:`assert_disjoint` refuses any development table holding a FRESH-S chip, site or water body, or a site that
  overlaps FRESH-S by the project's W8 rule (same site id, <= 2 km, or the same lake).
- :func:`label_source_overlap` applies the same W8 rule between a set of sites and every LABEL SOURCE that any
  round-4 arm, teacher, anchor or comparator uses (:func:`label_source_points`). FRESH-S must have none.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ...core import paths
from ...eval.splits import nearest_distance_km, spatial_blocks

KEY_COLS = ["naip_chip_id", "site_id", "lat", "lon", "state", "site_class", "naip_item_id", "naip_date",
            "naip_year", "sample_date", "n_secchi", "national2b_wb", "hylak_id", "source2"]
FORBIDDEN_PREFIXES = ("y_", "cens_", "lim_")

PREREG = paths.REPO_ROOT / "docs" / "preregistration"
LOCK_FILE = PREREG / "lite_r4_fresh_lock_03.json"
SUPERSEDED_LOCKS = {"lite_r4_fresh_lock.json": "deb936ea7590", "lite_r4_fresh_lock_02.json": "fa0e3d415404"}
SPLIT_FILE = PREREG / "lite_split_national2b.json"
SPLIT_FILES = ["lite_split.json", "lite_split_national.json", "lite_split_national2.json",
               "lite_split_national2b.json"]
BLOCK_KEYS = {"lite_split.json": "block_role", "lite_split_national.json": "block_role_new",
              "lite_split_national2.json": "block_role_unseen", "lite_split_national2b.json": "block_role_unseen_2b"}
BLOCK_KM = 25.0
BUFFER_KM = 2.0
# Every teacher whose outputs reach a round-4 arm, anchor or comparator (KD warm-start checkpoints, S8, the S8-nested
# anchor, P3b's KD head) was trained on the rows listed in one of these files (W8 record of each teacher).
TEACHER_SEEN = ["teacher_litesafe_national/seen_points.parquet", "teacher_litesafe/seen_points.parquet"]


class R4Error(RuntimeError):
    pass


def out_dir() -> Path:
    d = paths.processed("naip_matchups") / "lite_r4_fresh"
    d.mkdir(parents=True, exist_ok=True)
    return d


def keys_path() -> Path:
    return out_dir() / "keys_locked_03.parquet"


def dev_keys_path() -> Path:
    return out_dir() / "dev_valpm7_03.parquet"


def labels_path() -> Path:
    return paths.processed("lite_labels") / "labels_national2b.parquet"


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha256_ids(ids) -> str:
    return hashlib.sha256("|".join(sorted(map(str, ids))).encode()).hexdigest()


def read_keys() -> pd.DataFrame:
    """Key and presence columns of the national-2b label table; refuses any value column."""
    import pyarrow.parquet as pq

    bad = [c for c in KEY_COLS if c.startswith(FORBIDDEN_PREFIXES)]
    if bad:
        raise R4Error(f"value columns requested: {bad}")
    return pq.read_table(labels_path(), columns=KEY_COLS).to_pandas()


def chip_roles() -> dict:
    return json.loads(SPLIT_FILE.read_text())["chip_role"]


def with_roles(keys: pd.DataFrame, roles: dict) -> pd.DataFrame:
    k = keys.copy()
    k["role"] = k["naip_chip_id"].astype(str).map(roles)
    if k["role"].isna().any():
        raise R4Error("a national-2b chip without a role")
    return k


def is_lake(df: pd.DataFrame) -> pd.Series:
    return df["site_class"].astype(str).str.contains("lake", case=False)


def fresh_secchi_lake(keys: pd.DataFrame, roles: dict) -> pd.DataFrame:
    """Lake/reservoir chips with a Secchi result in water bodies whose every chip is ``excluded``."""
    k = with_roles(keys, roles)
    all_excl = k.groupby("national2b_wb")["role"].agg(lambda s: set(s) == {"excluded"})
    fresh = set(all_excl[all_excl].index)
    return k[k["national2b_wb"].isin(fresh) & (k["n_secchi"] > 0) & is_lake(k)].copy()


def valpm7_secchi_lake(keys: pd.DataFrame, roles: dict) -> pd.DataFrame:
    """VAL-PM7 (lead ruling 01, B3a): pm7 ``excluded`` lake-Secchi chips in water bodies whose non-excluded chips
    are all ``val`` / ``val_n`` (development water bodies; reading their labels spends nothing). Lead ruling 02 (i):
    only ``source2 == pm7_new`` chips (the FRESH-S label regime, 2-7 d)."""
    k = with_roles(keys, roles)
    non_ex = k[k["role"] != "excluded"].groupby("national2b_wb")["role"].agg(set)
    val_only = set(non_ex[non_ex.map(lambda s: s <= {"val", "val_n"})].index)
    return k[k["national2b_wb"].isin(val_only) & (k["role"] == "excluded") & (k["n_secchi"] > 0) & is_lake(k)
             & (k["source2"].astype(str) == "pm7_new")].copy()


def drop_wb(df: pd.DataFrame, mask, reason: str, counts: dict) -> pd.DataFrame:
    bad = set(df.loc[np.asarray(mask, bool), "national2b_wb"])
    out = df[~df["national2b_wb"].isin(bad)]
    counts[reason] = {"water_bodies_dropped": len(bad), **cell(out)}
    return out


def drop_chips(df: pd.DataFrame, mask, reason: str, counts: dict) -> pd.DataFrame:
    m = np.asarray(mask, bool)
    out = df[~m]
    counts[reason] = {"chips_dropped": int(m.sum()), **cell(out)}
    return out


def effective(groups: pd.Series) -> float:
    c = groups.value_counts()
    return float(c.sum() ** 2 / (c ** 2).sum()) if len(c) else 0.0


def cell(df: pd.DataFrame) -> dict:
    from .tf25 import mde_icc1

    u = int(df["national2b_wb"].nunique())
    return {"chips": int(len(df)), "sites": int(df["site_id"].nunique()), "units": u,
            "effective": round(effective(df["national2b_wb"]), 3), "mde_icc1": round(mde_icc1("secchi", u), 4),
            "mde_icc1_natural_effective": round(mde_icc1("secchi", effective(df["national2b_wb"])), 4)}


def wb_blocks(df: pd.DataFrame) -> pd.Series:
    wb = df.groupby("national2b_wb").agg(lat=("lat", "mean"), lon=("lon", "mean"))
    return pd.Series(spatial_blocks(wb["lat"].to_numpy(), wb["lon"].to_numpy(), BLOCK_KM), index=wb.index)


def block_roles() -> dict[str, dict]:
    """{split file: {25-km block: role}} of every frozen Lite split (4-state, national-1, -2, -2b)."""
    return {f: json.loads((PREREG / f).read_text()).get(BLOCK_KEYS[f], {}) for f in SPLIT_FILES}


def within_km(df: pd.DataFrame, lat, lon, km: float) -> np.ndarray:
    if len(lat) == 0:
        return np.zeros(len(df), bool)
    d = nearest_distance_km(df["lat"].to_numpy(float), df["lon"].to_numpy(float),
                            np.asarray(lat, float), np.asarray(lon, float))
    return np.asarray(d) <= km


# ------------------------------------------------------------------------------------------------ label sources
def label_source_points(roles_used=("train", "val", "val_n", "test", "test_n", "test_time", "test_time_n"),
                        *, teachers: bool = True, p2: bool = True) -> pd.DataFrame:
    """Every point whose LABEL reaches a round-4 arm, teacher, anchor or comparator (columns source, site_id, lat,
    lon, hylak_id, orbit_wb). Keys only.
    - national-2b sites of the given roles (the Lite label table; the S6/S8 anchors and every GBM fit on ``train``);
    - every P2 lock site (``train_p2`` labels enter the v2 training rows);
    - the training rows of every Lite-safe teacher (``TEACHER_SEEN``), whose outputs reach KD warm starts, S8, the
      S8-nested anchor and P3b's KD head.
    Clay v1.5 and the ImageNet DenseNet were pretrained without water-quality labels and add no label source."""
    from ..lite.distill import _orbit_lake

    parts = []
    k = with_roles(read_keys(), chip_roles())
    s = k[k["role"].isin(roles_used)].drop_duplicates("site_id")
    parts.append(pd.DataFrame({"source": "national2b:" + s["role"].astype(str), "site_id": s["site_id"].astype(str),
                               "lat": s["lat"], "lon": s["lon"], "hylak_id": s["hylak_id"]}))
    if p2:
        from . import p2 as P2

        rec = P2.load_lock()
        parts.append(pd.DataFrame([{"source": "p2_lock", "site_id": str(x["site_id"]), "lat": x["lat"],
                                    "lon": x["lon"], "hylak_id": np.nan}
                                   for w in rec["water_bodies"] for x in w["sites"]]))
    out = pd.concat(parts, ignore_index=True)
    out["orbit_wb"] = _orbit_lake(out["lon"].to_numpy(float), out["lat"].to_numpy(float))
    if teachers:
        for rel in TEACHER_SEEN:
            t = pd.read_parquet(paths.run_dir("lite", Path(rel).parent.name) / Path(rel).name,
                                columns=["site_id", "lat", "lon", "orbit_wb"])
            t = t.assign(source="teacher:" + Path(rel).parent.name, hylak_id=np.nan,
                         site_id=t["site_id"].fillna("").astype(str))
            out = pd.concat([out, t[out.columns]], ignore_index=True)
    return out.dropna(subset=["lat", "lon"]).reset_index(drop=True)


def label_source_overlap(sites: pd.DataFrame, sources: pd.DataFrame) -> pd.DataFrame:
    """Per site (``site_id, lat, lon, hylak_id``): the W8 overlap flags against ``sources`` (same site id; <= 2 km;
    same lake by the Orbit 500-m rule or the Lite HydroLAKES id) and the sources hit."""
    from ..lite.distill import flag_overlap

    s = sites[["site_id", "lat", "lon", "hylak_id"]].drop_duplicates("site_id").copy()
    s["site_id"] = s["site_id"].astype(str)
    f = flag_overlap(s, sources[["site_id", "lat", "lon", "orbit_wb"]].copy(), radius_km=BUFFER_KM)
    return f


# ------------------------------------------------------------------------------------------------ the guards
def load_lock() -> dict:
    if not LOCK_FILE.is_file():
        raise R4Error(f"{LOCK_FILE} missing: no round-4 fit may run before the FRESH-S lock (plan §7 step 1)")
    rec = json.loads(LOCK_FILE.read_text())
    keys = pd.read_parquet(keys_path())
    if sha256_ids(keys["naip_chip_id"]) != rec["chip_ids_sha256"] or sha256_file(keys_path()) != rec["keys_sha256"]:
        raise R4Error("FRESH-S keys file does not match its lock")
    return {"rec": rec, "keys": keys}


def load_dev_analogue() -> pd.DataFrame:
    rec = load_lock()["rec"]
    d = pd.read_parquet(dev_keys_path())
    if sha256_file(dev_keys_path()) != rec["dev_analogue"]["keys_sha256"]:
        raise R4Error("VAL-PM7 keys file does not match the lock")
    return d


def assert_disjoint(rows: pd.DataFrame, what: str) -> int:
    """Refuse a development table that holds any FRESH-S chip, site or water body, or a site that overlaps a FRESH-S
    site by the W8 rule (same site id, <= 2 km, same HydroLAKES lake). Returns the number of rows checked."""
    lk = load_lock()["keys"]
    ids = set(lk["naip_chip_id"].astype(str))
    if "naip_chip_id" in rows and rows["naip_chip_id"].astype(str).isin(ids).any():
        raise R4Error(f"{what}: holds FRESH-S chips")
    if "site_id" in rows and rows["site_id"].astype(str).isin(set(lk["site_id"].astype(str))).any():
        raise R4Error(f"{what}: holds FRESH-S sites")
    if "national2b_wb" in rows and rows["national2b_wb"].isin(set(lk["national2b_wb"])).any():
        raise R4Error(f"{what}: holds FRESH-S water bodies")
    if "hylak_id" in rows:
        hy = set(pd.to_numeric(lk["hylak_id"], errors="coerce").dropna().astype("int64"))
        if pd.to_numeric(rows["hylak_id"], errors="coerce").dropna().astype("int64").isin(hy).any():
            raise R4Error(f"{what}: shares a HydroLAKES lake with FRESH-S")
    if {"lat", "lon"} <= set(rows.columns) and len(rows):
        s = lk.drop_duplicates("site_id")
        near = within_km(rows.drop_duplicates(["lat", "lon"]), s["lat"], s["lon"], BUFFER_KM)
        if near.any():
            raise R4Error(f"{what}: {int(near.sum())} sites within {BUFFER_KM} km of a FRESH-S site")
    return int(len(rows))


def assert_sources_clean(sources: pd.DataFrame | None = None, train_sources: pd.DataFrame | None = None) -> dict:
    """FRESH-S must not overlap (W8 rule) any label source of any arm, teacher, anchor or comparator; VAL-PM7 must
    not overlap any TRAINING label source (national-2b ``train``, P2 lock, the Lite-safe teachers) (ruling 02 v)."""
    lk = load_lock()["keys"]
    f = label_source_overlap(lk, label_source_points() if sources is None else sources)
    n = int(f["overlap"].sum())
    if n:
        raise R4Error(f"{n} FRESH-S sites overlap a label source (W8 rule)")
    dv = load_dev_analogue()
    g = label_source_overlap(dv, label_source_points(("train",)) if train_sources is None else train_sources)
    m = int(g["overlap"].sum())
    if m:
        raise R4Error(f"{m} VAL-PM7 sites overlap a training label source (W8 rule)")
    return {"sites": int(len(f)), "overlap": n, "valpm7_sites": int(len(g)), "valpm7_overlap": m}
