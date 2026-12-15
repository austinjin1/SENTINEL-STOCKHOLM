# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Protected-row loader of the single look ``M2L/test`` (orbit_round3_amendment.md §6.1, §6.2, §6.4; lead rulings
O39, O41 Q3/Q4/Q9/Q10, O42 items 2 and 4, O43).

Two calls, made by ``scripts/eval/orbitv3_test_l.py``:

* :func:`prepare` (step 1, BEFORE the claim; keys only, no label or band value):
  - the §6.1 lock and the O39 draw are verified by RE-DERIVING them with the draw script's own ``locked_keys`` and
    ``draw`` (imported by file path, not copied): the lock files at their stamped sha256, the AquaCorr table at the
    lock's input sha256, the split, the per-target counts equal to the lock record, the draw csv byte-identical to a
    re-run and at its pinned sha256 (d40a6f80…), the record at 682c3d9d…, the pin row 01a9ceafe8f3 and the lock row
    a30682101bb1 naming those hashes;
  - V-3 (O42 item 4): a locked row with a null date is refused;
  - the keys-only history index of the test-role water bodies (O41 Q3, Q4) is read from its pinned files
    (``freeze["history_index"]``, written once by ``scripts/data/orbitv3_testL_history_index.py``) and RE-DERIVED here
    with :func:`build_index` (strictest reading of Q4); both must be equal. The index carries the member ids, slots and
    Δt, the ``wqp_site_date`` flag of every locked row and the Q9 partner stations.
* :func:`load` (step 3, INSIDE the open claim): the first statement is ``looks_l.require_open_claim``; then the gate
  ``looks_l.check_rows`` (freeze + go row + open claim). Values are read for the locked ids, their history members and
  the Q9 stations only, with the filter applied at the reader:
  - spectra (locked rows and members) by ``devv6a.pack_spectra`` with dev_v6a's PINNED slot map (``info.json``
    ``band_slots``), never re-derived from the protected rows;
  - labels by dev_v6a's rules (§6.2 = §4.3): ``devv6a.aquacorr_label_rules`` for AquaCorr values;
    ``devv6a.read_wqp_results`` + ``devv6a.wqp_label_rules`` (``wqp_v2.dedupe_same_day_stations`` inside) over the Q9
    stations for WQP site-dates; the WQP label if the row is a WQP site-date, else the AquaCorr label (as the dev_v6a
    builder merges them);
  - V-3: WQP results without a parseable date are dropped before any merge, and counted;
  - O41 Q10: the locked and drawn rows without a label, per target and role block (counted, never replaced);
  - O42 item 2: per target, the locked rows whose label the same-day station merge touches (:func:`o42_touched`).
  The rows are returned as an appendix to the dev_v6a tables (:func:`extend_v6`: ``t`` contiguous after the dev
  targets, ids disjoint) so that ``atlas_data.assemble`` builds one table, as O41 specifies.

**History members (O41 Q3)** — dev_v6a's member rules (``devv6a.select`` pool, ``devv6a.history_index``) with role test
in place of train or val, :func:`member_mask`:
- AquaCorr acquisitions, ``passed_qc``, US CONUS, not buffer-excluded, sensors L5 / L7 / L8 / L9 / S2A / S2B, role test,
  dated ≤ 2023-12-31 (dev_v6a's ``protected`` rule, role swapped: test role in, years ≥ 2024 out);
- out: GLORIA-sourced; within 100 m of a reserved M1 sonde site; an S2 acquisition whose scene key is a Test-S key; a
  Landsat acquisition within 160 km of a Test-S chip point on that point's date (dev_v6a's rules, unchanged);
- in: the locked Test-L rows themselves (dev_v6a's rows are members of each other's histories), the non-locked
  test-role Landsat acquisitions and the test-lake S2 acquisitions (E4) that pass the rules above;
- departures from dev_v6a's code (listed): dev_v6a's ``testL_id`` and ``protected`` exclusions are the ones swapped by
  Q3; its cross-role guard (``cross_role_test_100m_same_date``) excludes only non-protected acquisitions and therefore
  never applies to a test-role member, so it is not evaluated; its ``dup_dev`` flag only decides rows, not members.
- selection: ``devv6a.history_index`` unchanged (16 nearest in |Δt| ≥ 3 d, then 16 by the seeded hash).
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from ...core import paths
from ...data import matchups as M
from ...data import wqp_v2 as W
from ..orbit import split as SP
from ..orbit.testlook import _sha_file
from ..sonde.guard import ProtectedDataError
from . import devv6a as V
from . import looks_l as LL

DRAW_SCRIPT = paths.REPO_ROOT / "scripts" / "data" / "orbitv3_testL_draw.py"
LOCK_EXPERIMENT = "orbit_round3/testL_lock"
INDEX_PIN_EXPERIMENT = "orbit_round3/testL_history_index_pin"
INDEX_FILES = ("targets.parquet", "history.parquet", "members.parquet", "flags.parquet", "stations.parquet")
INDEX_RECORD = "record.json"
TARGETS = V.TARGETS
PRESENCE = {"chla": "chla_n_same_day", "secchi": "sdd_n_same_day", "tss": "tss_n_same_day",
            "turbidity": "turbidity_n_same_day"}
KEEP_KEYS = ("matchup_id", "site_id", "lat", "lon", "date_insitu", "sensor", "source", "waterbody", "in_lake",
             "block", "role", "buffer_excluded", *PRESENCE.values())
SPECTRA_COLS = ("matchup_id", "sensor", "date_satellite", "sza", "vza", "raa", "window_valid_pixels")
O42_CATEGORIES = ("changed", "added", "lost", "dropped_sample_label_unchanged")


class LoaderError(ProtectedDataError):
    """The Test-L rows cannot be prepared or loaded as locked and ruled: nothing is returned."""


def index_dir() -> Path:
    return paths.RUNS_ROOT / "orbit" / "v3" / "testL_history_index"


_MOD: dict = {}


def draw_module(path: Path = DRAW_SCRIPT):
    """The O39 draw script as a module (its main never runs); one instance per path."""
    path = Path(path)
    if path not in _MOD:
        spec = importlib.util.spec_from_file_location("orbitv3_testL_draw_for_testl_rows", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _MOD[path] = mod
    return _MOD[path]


def _registry(registry):
    if registry is not None:
        return registry
    from ...core.registry import read_registry

    return read_registry()


# ------------------------------------------------------------------------------------------------ lock and draw
def verify_draw(DS=None, registry=None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """(locked keys, drawn rows, record): the §6.1 lock and the O39 draw re-derived and compared with the pinned files
    and the registry rows. Keys only."""
    DS = DS if DS is not None else draw_module()
    keys, inputs = DS.locked_keys(DS.load_lock_module())         # lock files, AquaCorr input, split, counts
    if keys["date_insitu"].isna().any() or pd.to_datetime(keys["date_insitu"], errors="coerce").isna().any():
        raise LoaderError("V-3: a locked row has no parseable date; refused before the claim")
    drawn = DS.draw(keys)
    text = DS.csv_text(drawn)
    csv, rec = LL._abs(LL.DRAW["csv"]), LL._abs(LL.DRAW["record"])
    if (hashlib.sha256(text.encode()).hexdigest() != LL.DRAW["csv_sha256"] or not csv.is_file()
            or _sha_file(csv) != LL.DRAW["csv_sha256"] or csv.read_text() != text):
        raise LoaderError("the O39 draw re-run is not byte-identical to the pinned draw csv")
    if not rec.is_file() or _sha_file(rec) != LL.DRAW["record_sha256"]:
        raise LoaderError("the O39 draw record is not the pinned one")
    r = json.loads(rec.read_text())
    if r.get("csv_sha256") != LL.DRAW["csv_sha256"] or r.get("label_values_read") is not False:
        raise LoaderError("the O39 draw record does not name the csv or claims a label read")
    by = {str(x.get("id")): x for x in _registry(registry)}
    pin, lock = by.get(LL.DRAW["pin_row"]), by.get(LL.LOCK["registry_row"])
    px = (pin or {}).get("extra") or {}
    if (pin is None or pin.get("experiment") != LL.DRAW["pin_experiment"] or px.get("csv_sha256") != LL.DRAW["csv_sha256"]
            or px.get("record_sha256") != LL.DRAW["record_sha256"]):
        raise LoaderError(f"registry row {LL.DRAW['pin_row']} is not the O39 draw pin of these files")
    lx = (lock or {}).get("extra") or {}
    if lock is None or lock.get("experiment") != LOCK_EXPERIMENT or lx.get("ids_sha256") != LL.LOCK["ids_sha256"] \
            or lx.get("lock_sha256") != LL.LOCK["record_sha256"]:
        raise LoaderError(f"registry row {LL.LOCK['registry_row']} is not the Test-L lock row of these files")
    if len(keys) != LL.LOCK["n_ids"] or not set(drawn["matchup_id"]) <= set(keys["matchup_id"]):
        raise LoaderError("the draw holds an id outside the lock, or the lock is not 37,124 ids")
    if int(drawn.groupby(["target", "role_block"]).size().max()) > DS.K:
        raise LoaderError("a role block holds more than k drawn rows")
    return keys, drawn, {"draw_inputs": inputs, "n_drawn": {t: int((drawn.target == t).sum()) for t in DS.TARGETS}}


# ------------------------------------------------------------------------------------------------ history index
def member_mask(x: pd.DataFrame, ts_keys: set, ts_pts: pd.DataFrame, sonde: pd.DataFrame, role: str = "test"
                ) -> tuple[np.ndarray, dict]:
    """O41 Q3: dev_v6a's member pool (``devv6a.select``'s ``pool``) for ``role`` (see the module docstring). ``x``:
    ``devv6a.aquacorr_keys()``. Keys only."""
    s2 = x.sensor.isin(V.S2).to_numpy()
    base = (x.sensor.isin(V.SENSORS) & (x.passed_qc == True)  # noqa: E712
            & x.region.astype(str).str.startswith("US_conus") & ~x.buffer_excluded.astype(bool)).to_numpy()
    dated = x.date.notna().to_numpy() & (x.date <= V.END).to_numpy()
    cand = base & (x.role.astype(str) == role).to_numpy() & dated & ~np.isin(x.tblock.astype(str), ["test", "test_b"])
    sub = x[cand]
    lat, lon, dk = sub.lat.to_numpy(float), sub.lon.to_numpy(float), sub.dkey.to_numpy()
    s2s = s2[cand]
    key = (sub.mgrs_tile.astype("string") + "|" + sub.dkey).fillna("").to_numpy().astype(str)
    m = {"gloria": sub.source.astype(str).str.contains("GLORIA", case=False).to_numpy(),
         "reserved_sonde_100m": V.near_any(lat, lon, sonde.lat.to_numpy(float), sonde.lon.to_numpy(float), V.DUP_M),
         "testS_scene_key_s2": s2s & np.isin(key, np.asarray(sorted(ts_keys), dtype=str)),
         "testS_scene_160km_landsat": ~s2s & V.near_same_date(lat, lon, dk, ts_pts.lat, ts_pts.lon, ts_pts.dkey,
                                                              V.SCENE_RADIUS_M)}
    excl = np.zeros(len(sub), bool)
    for v in m.values():
        excl |= v
    out = np.zeros(len(x), bool)
    out[np.flatnonzero(cand)[~excl]] = True
    counts = {"role": role, "candidates": int(cand.sum()), **{f"excluded_{k}": int(v.sum()) for k, v in m.items()},
              "excluded_any": int(excl.sum()), "members_pool": int(out.sum()),
              "members_pool_landsat": int((out & ~s2).sum()), "members_pool_s2": int((out & s2).sum())}
    return out, counts


def partner_stations(stations: pd.DataFrame, us_sites: pd.DataFrame, own: set) -> tuple[pd.DataFrame, dict]:
    """O41 Q9: the WQP stations dev_v6a's label reader would read around the Test-L WQP site-date stations, with the
    role filter removed: the stations within 100 m of (or named as) a US AquaCorr site (dev_v6a's ``wqp_near``), kept
    if they are an own station or lie within 100 m of one (``devv6a.wqp_label_stations`` without ``role != test``)."""
    near = stations[V.near_any(stations.lat, stations.lon, us_sites.lat, us_sites.lon, V.DUP_M)
                    | stations.site_id.isin(set(us_sites.site_norm))].reset_index(drop=True)
    ownpts = near[near.site_id.isin(own)]
    keep = near.site_id.isin(own) | V.near_any(near.lat, near.lon, ownpts.lat, ownpts.lon, V.DUP_M)
    out = near[keep][["site_id", "lat", "lon"]].sort_values("site_id").reset_index(drop=True)
    return out, {"n_near": int(len(near)), "n_own": len(own), "n_own_in_station_table": int(len(ownpts)),
                 "n_partner_stations": int(len(out))}


def build_index(locked_ids, x: pd.DataFrame, ts_keys: set, ts_pts: pd.DataFrame, sonde: pd.DataFrame,
                stations: pd.DataFrame, wqp_sd: set) -> dict:
    """The keys-only Test-L index (O41 Q4): targets, history links, members, per-row flags and Q9 stations. ``x``:
    ``devv6a.aquacorr_keys()``; ``wqp_sd``: 'site|YYYYMMDD' keys of ``devv6a.wqp_site_date_keys`` for the locked
    rows' stations. No label and no band value is read."""
    ids = np.unique(np.asarray(list(locked_ids), np.int64))
    lk = x[x.matchup_id.isin(ids)].sort_values("matchup_id").reset_index(drop=True)
    if len(lk) != len(ids) or lk.matchup_id.duplicated().any():
        raise LoaderError(f"{len(lk)} AquaCorr key rows for {len(ids)} locked ids")
    bad = ((lk.role.astype(str) != "test") | ~lk.sensor.isin(V.SENSORS[:4]) | ~lk.in_lake.astype(bool)
           | lk.buffer_excluded.astype(bool) | lk.date.isna() | (lk.date > V.END))
    if bad.any():
        raise LoaderError(f"{int(bad.sum())} locked rows are not test-role in-lake Landsat rows dated <= 2023 (§6.1)")
    pool, pc = member_mask(x, ts_keys, ts_pts, sonde, "test")
    tg = pd.DataFrame({"t": np.arange(len(lk), dtype=np.int64), "matchup_id": lk.matchup_id.to_numpy(np.int64),
                       "kind": "aq", "key": lk.matchup_id.astype(str).to_numpy(),
                       "waterbody": lk.waterbody.astype(str).to_numpy(), "role": "test", "block": lk.block.astype(str),
                       "date": lk.date.to_numpy(), "own": lk.matchup_id.to_numpy(np.int64)})
    mem = x.loc[pool, ["matchup_id", "waterbody", "role", "date"]].reset_index(drop=True)
    hist = V.history_index(tg[["t", "waterbody", "role", "date", "own"]], mem)
    used = np.unique(hist.member.to_numpy(np.int64)) if len(hist) else np.zeros(0, np.int64)
    members = x.loc[x.matchup_id.isin(used), ["matchup_id", "sensor", "date", "role", "waterbody"]] \
        .sort_values("matchup_id").reset_index(drop=True)
    if (members.role.astype(str) != "test").any():
        raise LoaderError("a history member is not test-role")
    isw = (pd.Series(lk.site_norm.astype(str) + "|" + lk.dkey).isin(wqp_sd).to_numpy()
           | lk.source.astype(str).str.contains("AquaMatch").to_numpy())
    flags = pd.DataFrame({"matchup_id": lk.matchup_id.to_numpy(np.int64), "site_norm": lk.site_norm.astype(str),
                          "dkey": lk.dkey.astype(str), "wqp_site_date": isw})
    us = x[x.region.astype(str).str.startswith("US_conus")].drop_duplicates("site_id")
    st, sc = partner_stations(stations, us, set(flags.site_norm[isw]))
    nh = np.bincount(hist.t.to_numpy(), minlength=len(tg)) if len(hist) else np.zeros(len(tg), int)
    to_locked = hist.member.isin(set(ids)).to_numpy() if len(hist) else np.zeros(0, bool)      # review F-4 (P1 d)
    rec = {"keys_only": True, "label_values_read": False, "band_values_read": False,
           "rule": "O41 Q3 (dev_v6a member rules, role test), Q4 (keys-only index), Q9 (partner stations)",
           "n_targets": int(len(tg)), "n_targets_with_members": int((nh > 0).sum()),
           "n_targets_with_32": int((nh >= V.H_NEAR + V.H_FAR).sum()), "median_members": float(np.median(nh)),
           "history_links": int(len(hist)), "n_members": int(len(members)), "pool": pc,
           "n_wqp_site_date": int(isw.sum()), "stations": sc,
           "n_targets_with_locked_members": int(hist.t[to_locked].nunique()) if len(hist) else 0,
           "n_links_to_locked_members": int(to_locked.sum())}
    return {"targets": tg, "history": hist, "members": members, "flags": flags, "stations": st, "record": rec}


def build_index_from_disk(locked_ids, log=print) -> dict:
    """:func:`build_index` on the pinned inputs, as dev_v6a's keys pass reads them. Keys only."""
    x = V.aquacorr_keys()
    log(f"[testL index] {len(x)} AquaCorr key rows")
    ts_keys, ts_pts, tsc = V.testS_keys()
    sonde = pd.DataFrame(json.loads(V.SONDE.read_text())["sites"])[["lat", "lon"]]
    st = V.wqp_stations()
    lk = x[x.matchup_id.isin(np.asarray(list(locked_ids), np.int64))]
    parts = V.wqp_target_partitions()
    sd = V.wqp_site_date_keys(set(lk.site_norm.astype(str)), partitions=parts)
    out = build_index(locked_ids, x, ts_keys, ts_pts, sonde, st, set(sd.site_id + "|" + sd.dkey))
    out["record"].update(testS=tsc, wqp_target_partitions=parts)
    return out


def _frames_equal(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    try:
        pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True), check_dtype=False)
        return True
    except AssertionError:
        return False


def read_index(spec: dict, registry=None) -> dict:
    """The pinned index files (``freeze["history_index"]`` = {"dir": RUNS-relative, "files": {name: sha256},
    "record": path, "pin_row": id}) at their sha256, and the pin row naming them."""
    d = paths.RUNS_ROOT / spec["dir"]
    files = spec.get("files") or {}
    if set(files) != set(INDEX_FILES) | {INDEX_RECORD}:
        raise LoaderError(f"the history index pin must name exactly {INDEX_FILES + (INDEX_RECORD,)}")
    for name, sha in files.items():
        if not (d / name).is_file() or _sha_file(d / name) != sha:
            raise LoaderError(f"history index file {name} is missing or not at its pinned sha256")
    if LL._abs(spec["record"]).resolve() != (d / INDEX_RECORD).resolve():
        raise LoaderError("the freeze's history-index record is not the index directory's record.json")
    by = {str(r.get("id")): r for r in _registry(registry)}
    pin = by.get(str(spec.get("pin_row")))
    if pin is None or pin.get("experiment") != INDEX_PIN_EXPERIMENT or (pin.get("extra") or {}).get("files") != files:
        raise LoaderError(f"registry row {spec.get('pin_row')} is not the history-index pin of these files")
    rec = json.loads((d / INDEX_RECORD).read_text())
    if rec.get("keys_only") is not True or rec.get("label_values_read") is not False:
        raise LoaderError("the history index record does not state keys only, no label read")
    out = {n[:-8]: pd.read_parquet(d / n) for n in INDEX_FILES}
    out["record"] = rec
    return out


def prepare(freeze: dict | None = None, *, registry=None, DS=None, rederive: bool = True, index=None,
            rebuild=None, log=print) -> SimpleNamespace:
    """Step 1 of the look, before the claim: everything that needs no label or band value."""
    keys, drawn, drec = verify_draw(DS, registry)
    idx = index if index is not None else read_index(freeze["history_index"], registry)
    locked = set(keys.matchup_id.astype(np.int64))
    tg = idx["targets"]
    if set(tg.matchup_id.astype(np.int64)) != locked or len(tg) != len(locked):
        raise LoaderError("the history index targets are not exactly the locked ids")
    if not np.array_equal(tg.t.to_numpy(np.int64), np.arange(len(tg))):
        raise LoaderError("the history index targets are not numbered 0..n-1")
    if pd.to_datetime(tg.date, errors="coerce").isna().any():
        raise LoaderError("V-3: an index target has no date")
    if set(idx["flags"].matchup_id.astype(np.int64)) != locked:
        raise LoaderError("the wqp_site_date flags do not cover exactly the locked ids")
    if len(idx["history"]) and not set(idx["history"].member.astype(np.int64)) <= \
            set(idx["members"].matchup_id.astype(np.int64)):
        raise LoaderError("a history link names a member outside the members table")
    if rederive:                                                   # O41 Q4, strictest: the pin is re-derived
        fresh = (rebuild or build_index_from_disk)(sorted(locked), log=log)
        diff = [n for n in ("targets", "history", "members", "flags", "stations")
                if not _frames_equal(idx[n], fresh[n])]
        if diff:
            raise LoaderError(f"the pinned history index differs from its re-derivation in {diff}")
    log(f"[testl_rows] prepared: {len(locked)} locked ids, {len(drawn)} drawn rows, {len(idx['members'])} members; "
        "keys only, before the claim")
    return SimpleNamespace(keys=keys, drawn=drawn, index=idx, draw_record=drec, rederived=bool(rederive),
                           freeze_sha256=(freeze or {}).get("_sha256"))


# ------------------------------------------------------------------------------------------------ value readers
def read_acq(ids, bands: dict, path: Path = V.AQUACORR) -> pd.DataFrame:
    """``devv6a.pack_spectra`` of exactly ``ids`` with the PINNED slot map ``bands`` (dev_v6a ``band_slots``)."""
    import pyarrow.parquet as pq

    ids = np.unique(np.asarray(list(ids), np.int64))
    nms = sorted({int(n) for v in bands.values() for n in v})
    cols = list(SPECTRA_COLS) + [f"rrs_{nm}_{s}" for nm in nms for s in ("median", "std", "cv")]
    t = pq.read_table(path, columns=cols, filters=[("matchup_id", "in", ids.tolist())]).to_pandas()
    if len(t) != len(ids) or t.matchup_id.duplicated().any() or set(t.matchup_id.astype(np.int64)) != set(ids):
        raise LoaderError(f"the AquaCorr table returned {len(t)} spectra for {len(ids)} ids")
    if not set(t.sensor.astype(str)) <= set(bands):
        raise LoaderError(f"sensors {sorted(set(t.sensor.astype(str)) - set(bands))} have no pinned slot map")
    return V.pack_spectra(t.sort_values("matchup_id").reset_index(drop=True), bands)


def read_rubin_means_l(freeze: dict, ids, allowed, path: Path = V.AQUACORR) -> pd.DataFrame:
    """The Rubin D3 inputs (window MEANS, ``d3rf.columns('rubin')``) of the locked rows, from the AquaCorr table,
    inside the open claim only (O43: the protected path of the look; the D3 fits never opened this table)."""
    import pyarrow as pa
    import pyarrow.dataset as ds

    from . import d3rf as D3

    LL.require_open_claim(freeze)
    ids = np.asarray(list(ids), np.int64)
    if not set(ids) <= set(np.asarray(list(allowed), np.int64)):
        raise LoaderError("the Rubin reader is asked for an id outside the locked rows")
    cols = ["matchup_id", "sensor", *D3.columns("rubin")]
    df = ds.dataset(str(path), format="parquet").to_table(
        columns=cols, filter=ds.field("matchup_id").isin(pa.array(np.unique(ids), pa.int64()))).to_pandas()
    if len(df) != len(np.unique(ids)) or df.matchup_id.duplicated().any():
        raise LoaderError("the AquaCorr table returned other rows than the locked ids for the Rubin inputs")
    pos = pd.Series(np.arange(len(df)), index=df.matchup_id.to_numpy(np.int64))
    return df.iloc[pos.loc[ids].to_numpy()].reset_index(drop=True)


def drop_null_dates(res: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """V-3 (O42 item 4): WQP results without a parseable date never enter the merge."""
    if res.empty:
        return res, 0
    ok = pd.to_datetime(res["activity_start_date"], errors="coerce").notna().to_numpy()
    return res[ok].reset_index(drop=True), int((~ok).sum())


def o42_touched(res: pd.DataFrame, rows: pd.DataFrame, wl: pd.DataFrame | None = None) -> pd.DataFrame:
    """O42 item 2, per (row, target): how the same-day cross-station merge (``wqp_v2.dedupe_same_day_stations``, run
    inside ``devv6a.wqp_label_rules``) touches the label of each WQP-site-date row. ``rows``: matchup_id, site_norm,
    dkey, wqp_site_date. Categories (strictest reading; every one counts as touched):
    - ``changed`` (V-1): a label with and without the merge, different values;
    - ``added`` (V-1): a label only with the merge;
    - ``lost`` (V-2, or de-duplicated to another station's row): a label only without the merge;
    - ``dropped_sample_label_unchanged``: a same-target sample of the row's own station and date was dropped, the
      label is unchanged.
    The labels without the merge are ``wqp_label_rules`` on the same results with no coordinates (the merge needs
    two stations with coordinates; nothing else in the rules reads them)."""
    cols = ["matchup_id", "target", "category"]
    w = rows[rows.wqp_site_date.astype(bool)]
    if res.empty or w.empty:
        return pd.DataFrame(columns=cols)
    r = res.copy()
    r["date"] = pd.to_datetime(r.activity_start_date, errors="coerce").dt.strftime("%Y-%m-%d")
    r["_rid"] = np.arange(len(r))
    kept, _ = W.dedupe_same_day_stations(r)
    dr = r[~r["_rid"].isin(set(kept["_rid"]))]
    tg = dr.characteristic.map(M.NAME_TO_TARGET)
    dropped = set(dr.site_id.astype(str) + "|" + pd.to_datetime(dr.date).dt.strftime("%Y%m%d") + "|" + tg.astype(str))
    l1 = wl if wl is not None else V.wqp_label_rules(res)[0]
    l0, _ = V.wqp_label_rules(res.assign(lat=np.nan, lon=np.nan))
    key = w.site_norm.astype(str) + "|" + w.dkey.astype(str)
    i1 = l1.assign(k=l1.site_id.astype(str) + "|" + l1.dkey.astype(str)).drop_duplicates("k").set_index("k")
    i0 = l0.assign(k=l0.site_id.astype(str) + "|" + l0.dkey.astype(str)).drop_duplicates("k").set_index("k")
    out = []
    for t in TARGETS:
        v1 = key.map(i1[t]).to_numpy(float) if len(i1) else np.full(len(w), np.nan)
        v0 = key.map(i0[t]).to_numpy(float) if len(i0) else np.full(len(w), np.nan)
        f1, f0 = np.isfinite(v1), np.isfinite(v0)
        own = (key + "|" + t).isin(dropped).to_numpy()
        cat = np.where(f1 & f0 & (v1 != v0), "changed", np.where(f1 & ~f0, "added", np.where(
            ~f1 & f0, "lost", np.where(own, "dropped_sample_label_unchanged", ""))))
        m = cat != ""
        out.append(pd.DataFrame({"matchup_id": w.matchup_id.to_numpy(np.int64)[m], "target": t, "category": cat[m]}))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=cols)


def unlabelled_counts(rows: pd.DataFrame, drawn: pd.DataFrame) -> dict:
    """O41 Q10: per target, the eligible locked rows (the lock's presence flag) and the drawn rows that end without a
    label, the latter per role block. Counts only; nothing is replaced."""
    out = {}
    lab = rows.set_index("matchup_id")
    for t, col in PRESENCE.items():
        el = rows[rows[col].fillna(0).to_numpy() > 0]
        rec = {"eligible": int(len(el)), "eligible_labelled": int(np.isfinite(el[t].to_numpy(float)).sum()),
               "labelled_any": int(np.isfinite(rows[t].to_numpy(float)).sum())}
        d = drawn[drawn.target == t]
        if len(d):
            y = lab.loc[d.matchup_id.astype(np.int64).to_numpy(), t].to_numpy(float)
            miss = d[~np.isfinite(y)]
            rec.update(drawn=int(len(d)), drawn_labelled=int(np.isfinite(y).sum()),
                       drawn_unlabelled_per_block={str(b): int(n) for b, n in miss.groupby("role_block").size().items()})
        out[t] = rec
    return out


def label_rows(keys: pd.DataFrame, flags: pd.DataFrame, aq: pd.DataFrame, wl: pd.DataFrame) -> pd.DataFrame:
    """The dev_v6a builder's merge on the locked rows: the WQP label where the row is a WQP site-date, else the
    AquaCorr label (``scripts/data/orbitv3_build_dev_v6a.py``)."""
    k = keys[list(KEEP_KEYS)].copy()
    k["matchup_id"] = k.matchup_id.astype(np.int64)
    k = k.merge(flags[["matchup_id", "site_norm", "dkey", "wqp_site_date"]], on="matchup_id", how="left",
                validate="one_to_one")
    if k.wqp_site_date.isna().any():
        raise LoaderError("a locked row has no wqp_site_date flag")
    k["date"] = pd.to_datetime(k.date_insitu).dt.normalize()
    k = k.merge(aq.rename(columns={t: f"aq_{t}" for t in TARGETS}), on="matchup_id", how="left", validate="one_to_one")
    k = k.merge(wl.rename(columns={"site_id": "site_norm"}), on=["site_norm", "dkey"], how="left", validate="many_to_one")
    isw = k.wqp_site_date.astype(bool).to_numpy()
    for t in TARGETS:
        k[t] = np.where(isw, k[t].to_numpy(float), k[f"aq_{t}"].to_numpy(float))
        k = k.drop(columns=[f"aq_{t}"])
    k["label_source"] = np.where(isw, "wqp_v2", "aquacorr")
    return k


def load(freeze: dict, prepared: SimpleNamespace, *, bands: dict | None = None, aquacorr: Path = V.AQUACORR,
         wqp_root: Path = V.WQP_ROOT, partitions=None, log=print) -> tuple[dict, dict]:
    """(appendix, record): the locked rows with their labels and the spectra of rows and members, read inside the
    open ``M2L/test`` claim of ``freeze`` only. ``appendix`` feeds :func:`extend_v6`."""
    LL.require_open_claim(freeze)            # nothing at all is read without the open claim of this freeze
    if prepared.freeze_sha256 is None or prepared.freeze_sha256 != freeze.get("_sha256"):
        raise LoaderError("the keys were prepared under no freeze or another freeze")
    keys, idx = prepared.keys, prepared.index
    gate = LL.check_rows(np.ones(len(keys), bool), allow_test=True, what="Test-L rows")
    if gate.get("n_protected") != len(keys) or gate.get("freeze_sha256") != freeze.get("_sha256"):
        raise LoaderError("the gate did not authorise exactly the locked Test-L rows of this freeze")
    bands = bands if bands is not None else json.loads((V.OUT / "info.json").read_text())["band_slots"]
    ids = keys.matchup_id.astype(np.int64).to_numpy()
    acq = read_acq(np.union1d(ids, idx["members"].matchup_id.to_numpy(np.int64)), bands, aquacorr)
    aq, aq_audit, _flags = V.aquacorr_labels(ids, aquacorr)
    parts = partitions if partitions is not None else idx["record"].get("wqp_target_partitions")
    res, used = V.read_wqp_results(idx["stations"].site_id, wqp_root, parts)
    res, n_null = drop_null_dates(res)
    wl, wrep = V.wqp_label_rules(res)
    rows = label_rows(keys, idx["flags"], aq, wl)
    touched = o42_touched(res, rows, wl)
    tg = idx["targets"]
    rows["tblock"] = SP.time_block(rows.date.to_numpy())
    rows["cell"] = rows.role.astype(str) + "x" + rows.tblock.astype(str)
    rows["protected"] = True
    hit = touched.groupby(["target", "category"]).size()
    rec = {"n_rows": int(len(rows)), "n_acq": int(len(acq)), "n_members": int(len(idx["members"])),
           "label_source": {k: int(v) for k, v in rows.label_source.value_counts().items()},
           "n_with_label": {t: int(np.isfinite(rows[t].to_numpy(float)).sum()) for t in TARGETS},
           "aquacorr_audit": aq_audit, "wqp_v2": wrep, "wqp_files_read": [str(f) for f in used],
           "wqp_stations_read": int(len(idx["stations"])), "v3_null_date_results_dropped": n_null,
           "q10_unlabelled": unlabelled_counts(rows, prepared.drawn),
           "o42_touched": {t: {c: int(hit.get((t, c), 0)) for c in O42_CATEGORIES} for t in TARGETS},
           "label_values_read_inside_claim": True, "gate": gate}
    app = {"rows": rows, "acq": acq,
           "targets": tg[["t", "kind", "key", "waterbody", "role", "date", "own"]].copy(),
           "history": idx["history"].copy(), "touched": touched}
    log(f"[testl_rows] loaded {len(rows)} locked rows inside the claim (counts only)")
    return app, rec


def extend_v6(v6: dict, app: dict) -> dict:
    """dev_v6a's tables with the Test-L appendix (O41): the appendix targets numbered after the dev targets (t
    contiguous), its history re-indexed with them, and every appended id disjoint from dev_v6a's rows and store."""
    tg = v6["targets"]
    n = len(tg)
    if not np.array_equal(np.sort(tg.t.to_numpy(np.int64)), np.arange(n)):
        raise LoaderError("dev_v6a targets are not numbered 0..n-1")
    at = app["targets"]
    if not np.array_equal(at.t.to_numpy(np.int64), np.arange(len(at))):
        raise LoaderError("appendix targets are not numbered 0..m-1")
    if np.isin(app["rows"].matchup_id.to_numpy(np.int64), v6["rows"].matchup_id.to_numpy(np.int64)).any():
        raise LoaderError("an appended row id is a dev_v6a row id")
    if np.isin(app["acq"].matchup_id.to_numpy(np.int64), v6["acq"].matchup_id.to_numpy(np.int64)).any():
        raise LoaderError("an appended acquisition is in dev_v6a's store")
    if (at.kind.astype(str) == "dev").any() or at.key.isin(set(tg.key[tg.kind.astype(str) == "aq"].astype(str))).any():
        raise LoaderError("an appended target collides with a dev_v6a target")
    out = dict(v6)
    out["rows"] = pd.concat([v6["rows"], app["rows"]], ignore_index=True)
    out["acq"] = pd.concat([v6["acq"], app["acq"]], ignore_index=True)
    out["targets"] = pd.concat([tg, at.assign(t=at.t.to_numpy(np.int64) + n)], ignore_index=True)
    h = app["history"].copy()
    h["t"] = (h.t.to_numpy(np.int64) + n).astype(v6["history"].t.dtype if len(v6["history"]) else np.int64)
    out["history"] = pd.concat([v6["history"], h], ignore_index=True)
    out["appendix_t"] = (n, n + len(at))
    return out
