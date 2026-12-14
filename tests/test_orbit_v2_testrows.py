# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""sentinel/models/orbit_v2/testrows.py (the M2S/test protected-row loader) on synthetic data only.

The synthetic world is the one of tests/test_orbitv2_testS_lock.py (``make_env``: AquaCorr and WQP key tables, chip
indexes, a lake look-up, dev_v5m, GLORIA and an M7 list, all under a temporary data root), extended here with label
values, a WQP side table, ``wqp_discrete`` result tables and stations, chip shards and a context-store pin. The real
lock script then builds a synthetic lock from it (into a temporary folder), and the loader is run against that lock.
No real table, label, lock, registry row or file under docs/, the real data root or the real runs root is read or
written; the claim marker lives under the temporary runs root, and no registry row is written."""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sentinel.core import paths
from sentinel.data import chips as C
from sentinel.models.orbit import data as D
from sentinel.models.orbit import wqp_surface as WS
from sentinel.models.orbit_v2 import context as CX
from sentinel.models.orbit_v2 import devm as DM
from sentinel.models.orbit_v2 import looks as LK
from sentinel.models.orbit_v2 import m7keys as M7
from sentinel.models.orbit_v2 import targets as T
from sentinel.models.orbit_v2 import testrows as TR
from sentinel.models.sonde.guard import ProtectedDataError

REPO = Path(__file__).resolve().parents[1]
REAL = {"runs": Path(paths.RUNS_ROOT).resolve(), "processed": Path(paths.PROCESSED).resolve(),
        "pre": REPO / "docs" / "preregistration"}
HIST = "s2_wqp_matchups_hist"
TAG = "20261209"
UNITS = {"chla": "ug/L", "secchi": "m", "tss": "mg/L", "turbidity": "NTU"}


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


LT = _load("lock_tests_for_testrows", "tests/test_orbitv2_testS_lock.py")      # its synthetic world
BT = _load("builder_tests_for_testrows", "tests/test_orbit_v2_builder.py")      # its R-8 truth table
B = TR.build_script()


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _real_state():
    return sorted((p.name, p.stat().st_mtime_ns) for p in REAL["pre"].glob("*"))


@pytest.fixture
def L(monkeypatch):
    """A fresh lock-script module (the world patches its lake look-up); it never registers or logs a run."""
    mod = _load("orbitv2_testS_lock_for_testrows_tests", "scripts/data/orbitv2_testS_lock.py")
    mod.log = lambda *a: None

    def no_registry(**k):
        raise AssertionError("a test tried to write a registry row")

    mod._log_result, mod.TrainingRun, mod.read_registry = no_registry, LT._Run, (lambda *a, **k: [])
    monkeypatch.setattr(LK, "_log_result", no_registry)
    before = _real_state()
    yield mod
    assert _real_state() == before, "a test changed docs/preregistration"


# ------------------------------------------------------------------------------------------------ synthetic world
def _chip(seed: int) -> np.ndarray:
    r = np.random.default_rng(seed)
    layers = list(C.S2_STORE_LAYERS)
    yy, xx = np.mgrid[:64, :64]
    water = (yy - 32) ** 2 + (xx - 32) ** 2 <= 10 ** 2
    chip = np.full((len(layers), 64, 64), 100, np.int16)
    for i, name in enumerate(layers):
        if name == "SCL":
            chip[i] = np.where(water, 6, 4)
        elif name in D.BANDS:
            chip[i] = np.where(water, 200 + 10 * i, 900 + 20 * i) + r.integers(0, 30, (64, 64))
    return chip


def _img_cols(df: pd.DataFrame, seed: int, chip_suffix: str = "") -> pd.DataFrame:
    """Image metadata a chip index / matchup table carries (existing columns are kept)."""
    n = len(df)
    r = np.random.default_rng(seed)
    add = {"sun_zenith": 30 + r.uniform(0, 20, n), "sun_azimuth": 150 + r.uniform(0, 20, n),
           "view_zenith": r.uniform(0, 10, n), "view_azimuth": 100 + r.uniform(0, 60, n),
           "aot_c3": r.uniform(0.05, 0.3, n), "aot_c7": r.uniform(0.05, 0.3, n), "processing_baseline": "05.10",
           "stac_source": "x", "jrc_occ_point": 90.0, "jrc_dist_land_m": 200.0, "jrc_chip_water_frac": 0.3,
           f"scl_c7_n_water{chip_suffix}": 40.0, "scene_cloud_cover": 3.0, "jrc_water_ok": True,
           f"scl_c3_n_water{chip_suffix}": 9.0, "offset_suspect": "", "qc_refl_p01_min": 0.0,
           "qc_water_b11_median": 0.01, "scl_chip_cloud_medium": 0.0, "scl_chip_cloud_high": 0.0,
           "scl_chip_thin_cirrus": 0.0,
           **{f"{c}{chip_suffix}": 0.0 for c in ("scl_c3_cloud_medium", "scl_c3_cloud_high", "scl_c3_thin_cirrus",
                                                 "scl_c3_cloud_shadow")}}
    for j, b in enumerate(D.BANDS):
        add[f"rw3_{b}"] = 0.02 + 0.001 * j + r.uniform(0, 0.005, n)
        add[f"rw7_{b}"] = 0.02 + 0.001 * j + r.uniform(0, 0.005, n)
    add["rw3_B02"], add["rw3_B11"] = 0.04, 0.01
    for c, v in add.items():
        if c not in df.columns:
            df[c] = v
    return df


def _wqp_point(e, smp, mt, wix, name, date, lat, lon, pk, samples):
    """One more WQP point-date of the 2015-2023 set: samples (target, unit, value, characteristic), one same-day
    chip-ok matchup and its chip."""
    rk, cid = f"{name}|req0", f"wqpchip_{name}_0"
    for tgt, unit, val, ch in samples:
        key = f"WQP-A1|{pd.Timestamp(date):%Y-%m-%d}|{tgt}|{ch}|{unit}"
        smp.append({"site_id": "WQP-A1", "date": pd.Timestamp(date), "target": tgt, "characteristic": ch,
                    "unit": unit, "value": val, "value_min": val, "value_max": val, "n_results": 1, "n_censored": 0,
                    "detection_limit": np.nan, "censored": False, "lat": lat, "lon": lon, "point_key": pk,
                    "sample_key": key, "jrc_water_ok": True})
        mt.append({"sample_key": key, "point_key": pk, "date": pd.Timestamp(date), "target": tgt,
                   "item_id": LT._item(date, "S2B"), "request_key": rk, "win_same_day": True, "chip_ok": True,
                   "jrc_water_ok": True, "offset_suspect": "", "rw3_B02": 0.04, "rw3_B11": 0.01, "scl_c3_n_water": 0.0,
                   "scl_c3_cloud_medium": 1.0, "scl_c3_n_water_chip": 9.0, "scl_c3_cloud_medium_chip": 0.0,
                   "scl_c3_cloud_high_chip": 0.0, "scl_c3_thin_cirrus_chip": 0.0, "scl_c3_cloud_shadow_chip": 0.0})
    wix.append({"request_key": rk, "status": "ok", "chip_id": cid, "shard": "w0.npz", "item_id": LT._item(date, "S2B"),
                "platform": "S2B", "sensing_time_utc": pd.Timestamp(date).strftime("%Y-%m-%dT16:30:00Z"), "lat": lat,
                "lon": lon, "point_key": pk})


def _results_table(rows, target) -> pd.DataFrame:
    import pyarrow as pa

    spec = T.SPECS[target]
    cols = {"site_id": pa.string(), "activity_start_date": pa.date32(), "depth_m": pa.float64(),
            "activity_relative_depth": pa.string(), "status_class": pa.string(), "fraction_class": pa.string(),
            "censored": pa.bool_(), "censor_type": pa.string(), "characteristic": pa.string(), "unit": pa.string(),
            "value": pa.float64(), "detection_limit": pa.float64()}
    recs = [{"site_id": s, "activity_start_date": pd.Timestamp(d).date(), "depth_m": 0.5, "activity_relative_depth": "",
             "status_class": "accepted", "fraction_class": "total", "censored": cens,
             "censor_type": "<" if cens else "",
             "characteristic": "c", "unit": spec.unit, "value": v, "detection_limit": dl}
            for s, d, v, cens, dl in rows]
    return pa.Table.from_pylist(recs, schema=pa.schema(cols))


def make_world(tmp_path, monkeypatch, L):
    import pyarrow.parquet as pq

    for k, v in REAL.items():
        assert not str(Path(tmp_path).resolve()).startswith(str(v)), k
    e = LT.make_env(tmp_path, monkeypatch, L)
    proc, runs = e.proc, paths.RUNS_ROOT
    monkeypatch.setattr(T, "lakes_readonly", lambda lon, lat, log=print: e.lakes(lon, lat))
    # ---- AquaCorr: label columns with distinct values, one more locked row next to a C-1-excluded WQP point-date
    req_f = proc / "aquacorr_global" / "s2_chip_requests.parquet"
    req = pd.read_parquet(req_f)
    by_rid = {LT.row_id("aquacorr", m, f"aqchip_{m}"): int(m) for m in req.matchup_id}
    e.mid = {k: by_rid[r] for k, r in e.rid.items()}
    smp_f, mt_f = proc / HIST / "samples.parquet", proc / HIST / "matchups.parquet"
    smp0, mt0 = pd.read_parquet(smp_f), pd.read_parquet(mt_f)
    c1s = smp0[(smp0.site_id == "WQP-Z9")].iloc[0]
    tc = smp0[smp0.date == pd.Timestamp("2020-06-01")].iloc[0]            # the two_chips point (lake L101)
    aq_at = {n: req.loc[req.matchup_id == e.mid[n]].iloc[0] for n in ("in", "y2022", "c1_ii")}
    new = req[req.matchup_id == e.mid["in"]].copy()
    new["matchup_id"], new["site_id"], new["chip_request_key"] = 2000, "AQSAT_S2000", "aqreq_2000"
    new["lat"], new["lon"], new["date_insitu"] = c1s.lat, c1s.lon, pd.Timestamp("2020-07-01").date()
    req = pd.concat([req, new], ignore_index=True)
    m = req.matchup_id
    req["chla_value"] = 10.0 + (m % 5)
    req["tss_value"] = 2.0 + (m % 3)
    req["sdd_value"], req["turbidity_value"], req["chla_recommended"] = 1.5, 3.0, True
    req["tss_outlier"], req["sdd_outlier"], req["turbidity_outlier"] = False, False, False
    req.loc[m == e.mid["merge_rep"] - 1, "chla_value"] = 30.0               # the merged member: median of two
    for c in ("chla_value", "tss_value", "sdd_value", "turbidity_value"):
        req.loc[m == e.mid["lo"], c] = np.nan                               # no label at all
    req.loc[m == e.mid["in"], "chla_method_class"] = "in_vivo_sensor"       # chl-a of a probe: not a label
    req.loc[m == e.mid["hi"], "chla_value"] = 5000.0                        # outside the valid range
    req.to_parquet(req_f, index=False)
    plan_f = proc / "aquacorr_global" / "s2_chip_plan.parquet"
    plan = pd.read_parquet(plan_f)
    plan = pd.concat([plan, pd.DataFrame({"chip_request_key": ["aqreq_2000"], "item_id": [LT._item("2020-07-01")],
                                          "source": ["x"], "match_kind": ["designated"]})], ignore_index=True)
    plan.to_parquet(plan_f, index=False)
    ai = proc / "s2_chips" / "aquacorr" / "index"
    p1 = pd.read_parquet(ai / "part-00001.parquet")
    nr = p1[p1.request_key == f"aqreq_{e.mid['in']}"].copy()
    nr["request_key"], nr["chip_id"], nr["lat"], nr["lon"] = "aqreq_2000", "aqchip_2000", c1s.lat, c1s.lon
    nr["item_id"], nr["sensing_time_utc"] = LT._item("2020-07-01"), "2020-07-01T17:00:00.000Z"
    p1 = _img_cols(pd.concat([p1, nr], ignore_index=True), 1)
    p1.to_parquet(ai / "part-00001.parquet", index=False)
    p0 = _img_cols(pd.read_parquet(ai / "part-00000.parquet"), 2)
    p0.to_parquet(ai / "part-00000.parquet", index=False)
    # ---- WQP: units, providers; more point-dates of the 2015-2023 set
    smp0["unit"] = smp0["target"].map(UNITS)
    smp0["sample_key"] = WS.sample_key(smp0)
    smp, mt = smp0.to_dict("records"), mt0.to_dict("records")
    wi = proc / "s2_chips" / "wqp" / "index"
    wix = pd.read_parquet(wi / "part-00000.parquet").to_dict("records")
    pk = tc.point_key
    for name, date, samples in (
            ("ntu", "2021-03-01", [("turbidity", "NTU", 4.0, "c"), ("chla", "ug/L", 12.0, "c")]),
            ("fnu", "2021-03-02", [("turbidity", "FNU", 5.0, "c")]),
            ("mixed", "2021-03-03", [("turbidity", "NTU", 4.0, "c"), ("turbidity", "FNU", 6.0, "c2")]),
            ("added", "2021-03-04", [("doc", "mg/L", 9.0, "c")]),
            ("added_none", "2021-03-05", [("doc", "mg/L", 9.0, "c")])):
        _wqp_point(e, smp, mt, wix, name, date, tc.lat, tc.lon, pk, samples)
    a_y, a_in = aq_at["y2022"], aq_at["in"]
    _wqp_point(e, smp, mt, wix, "unlab_nb", "2022-07-01", a_y.lat, a_y.lon, f"{a_y.lat:.6f}_{a_y.lon:.6f}",
               [("chla", "ug/L", 8.0, "c")])
    _wqp_point(e, smp, mt, wix, "gaveway", "2019-08-01", a_in.lat, a_in.lon, f"{a_in.lat:.6f}_{a_in.lon:.6f}",
               [("doc", "mg/L", 9.0, "c")])
    a_c = aq_at["c1_ii"]          # next to a C-1-excluded AquaCorr row (never read): presumed to be a base row
    _wqp_point(e, smp, mt, wix, "gw_presumed", "2019-10-01", a_c.lat, a_c.lon, f"{a_c.lat:.6f}_{a_c.lon:.6f}",
               [("doc", "mg/L", 9.0, "c")])
    # a sample of a locked point on a 2024 date (a protected headline date): no matchup, so no row; the reader's date
    # predicate must keep it in the file (F-2)
    smp.append({**{k: v for k, v in smp[-1].items()}, "site_id": "WQP-A1", "date": pd.Timestamp("2024-06-01"),
                "target": "chla", "characteristic": "c", "unit": "ug/L", "value": 99.0, "lat": tc.lat, "lon": tc.lon,
                "point_key": pk, "sample_key": "WQP-A1|2024-06-01|chla|c|ug/L"})
    for d in sorted(p for p in proc.glob("s2_wqp_matchups*") if p.is_dir()):
        s = pd.DataFrame(smp) if d.name == HIST else pd.read_parquet(d / "samples.parquet")
        if d.name != HIST:
            s["unit"] = s["target"].map(UNITS)
            s["sample_key"] = WS.sample_key(s)
        s["provider"], s["site_class"], s["organization"] = "STORET", "lake", "org"
        s.to_parquet(d / "samples.parquet", index=False)
        mm = pd.DataFrame(mt) if d.name == HIST else pd.read_parquet(d / "matchups.parquet")
        _img_cols(mm, 3, chip_suffix="_chip").to_parquet(d / "matchups.parquet", index=False)
    _img_cols(pd.DataFrame(wix), 4).to_parquet(wi / "part-00000.parquet", index=False)
    # ---- chip shards (every chip of both indexes)
    for store, shard in (("aquacorr", "s0.npz"), ("wqp", "w0.npz")):
        ids = sorted(set(C.read_index_parts(proc / "s2_chips" / store)["chip_id"].astype(str)))
        (proc / "s2_chips" / store / "shards").mkdir(parents=True, exist_ok=True)
        np.savez(proc / "s2_chips" / store / "shards" / shard,
                 **{c: _chip(int(hashlib.sha256(c.encode()).hexdigest()[:6], 16)) for c in ids})
    # ---- WQP side table: every base-target sample; the unlab_nb chl-a sample has no surface result
    allsmp = pd.concat([pd.read_parquet(d / "samples.parquet") for d in proc.glob("s2_wqp_matchups*")],
                       ignore_index=True)
    bs = allsmp[allsmp.target.isin(D.TARGETS)].drop_duplicates("sample_key")
    surface = ~((bs.date == pd.Timestamp("2022-07-01")) & (bs.target == "chla"))
    side = pd.DataFrame({"sample_key": bs.sample_key, "target": bs.target, "date": bs.date, "n_results_all": 1,
                         "n_results_qc": 1, "value": bs.value.where(surface), "value_min": bs.value.where(surface),
                         "value_max": bs.value.where(surface), "n_results": surface.astype(int), "n_censored": 0,
                         "censored": False, "detection_limit": np.nan,
                         "sample_depth_m": np.where(surface & (bs.target != "secchi"), 0.5, np.nan),
                         "depth_rule": np.where(surface, "surface", "no_surface_result"), "surface": surface,
                         "drop_reason": np.where(surface, "", "no_surface_result")})
    sd = proc / WS.SIDE_NAME
    sd.mkdir()
    side.to_parquet(sd / WS.SIDE_FILE, index=False)
    (sd / WS.META_FILE).write_text(json.dumps({"rule": WS.RULE, "sidecars_left_out": list(WS.SIDECARS),
                                               "side_table_sha256": _sha(sd / WS.SIDE_FILE), "input_files": {}}))
    # ---- wqp_discrete: stations and new-target results (one row on a date of no Test-S row)
    wd = proc / "wqp_discrete"
    wd.mkdir()
    pd.DataFrame({"site_id": ["WQP-A1", "WQP-Z9", "ST-AQ"], "lat": [tc.lat, c1s.lat, a_in.lat],
                  "lon": [tc.lon, c1s.lon, a_in.lon], "lat_std": np.nan, "lon_std": np.nan,
                  "name": "x"}).to_parquet(wd / "_stations.parquet", index=False)
    res = {"tp": [("WQP-A1", "2020-06-01", 0.05, False, np.nan), ("WQP-A1", "2020-06-01", 0.07, False, np.nan),
                  ("ST-AQ", "2019-08-01", 0.03, False, np.nan), ("WQP-A1", "2018-01-01", 0.9, False, np.nan)],
           "doc": [("WQP-A1", "2021-03-04", 5.0, False, np.nan), ("WQP-A1", "2021-03-01", np.nan, True, 0.5),
                   ("WQP-A1", "2019-08-01", 6.0, False, np.nan)]}
    for t in T.SPECS:
        f = T.source_file(t)
        f.parent.mkdir(parents=True)
        pq.write_table(_results_table(res.get(t, []), t), f)
    # ---- the context-store pin of dev_v5m: non-protected chips by id, the others withheld
    cand = DM.store_candidates(log=lambda *a: None, index=D._index)
    chips, prec = CX.build_pin({st: D._index(st) for st in CX.STORES}, set(cand.chip_id[cand.protected]),
                               created="synthetic", log=lambda *a: None)
    CX.write_pin(DM.pin_dir(), chips, prec)
    # ---- the M7 list at its pinned place; the synthetic v1 FREEZE pins of the changed tables
    m7 = runs / LK.DATA_PIN_SPECS["m7_keys_list"][0][5:] / LK.DATA_PIN_SPECS["m7_keys_list"][1][0]
    m7.parent.mkdir(parents=True)
    m7.write_bytes(Path(M7.LIST_PATH).read_bytes())
    monkeypatch.setattr(M7, "LIST_PATH", m7)
    e.m7sha = _sha(m7)
    frz = e.tmp / "FREEZE_orbit.json"
    frz.write_text(json.dumps({"data_pins": {n: LK.pin(*LK.DATA_PIN_SPECS[n]) for n in ("aquacorr_tables",
                                                                                         "wqp_matchups")}}))
    e.pins["freeze"] = (frz, _sha(frz))
    # ---- the synthetic lock, built by the lock script itself
    out, rec = LT.run_main(L, e)
    lockf = out / f"orbit_testS_lock_{TAG}.json"
    ids = {"lake": out / f"orbit_testS_ids_{TAG}.txt", "nonlake": out / f"orbit_testS_nonlake_ids_{TAG}.txt"}
    e.lock, e.lockf, e.ids_files = rec, lockf, ids
    e.spec = TR.LockSpec(lock_file=lockf, ids_files=ids, lock_sha256=_sha(lockf),
                         ids_sha256={k: _sha(p) for k, p in ids.items()}, lock_row="lockrow", stamp_row="stamprow",
                         script=TR.STAMPED.script, side_table_sha256=_sha(sd / WS.SIDE_FILE))
    e.registry = registry_rows(e.spec, rec)
    e.wid.update({n: LT.row_id("wqp", f"{pk}|{d}", f"wqpchip_{n}_0") for n, d in (
        ("ntu", "2021-03-01"), ("fnu", "2021-03-02"), ("mixed", "2021-03-03"), ("added", "2021-03-04"),
        ("added_none", "2021-03-05"))})
    e.wid["unlab_nb"] = LT.row_id("wqp", f"{a_y.lat:.6f}_{a_y.lon:.6f}|2022-07-01", "wqpchip_unlab_nb_0")
    e.wid["gaveway"] = LT.row_id("wqp", f"{a_in.lat:.6f}_{a_in.lon:.6f}|2019-08-01", "wqpchip_gaveway_0")
    e.wid["gw_presumed"] = LT.row_id("wqp", f"{a_c.lat:.6f}_{a_c.lon:.6f}|2019-10-01", "wqpchip_gw_presumed_0")
    e.rid["presumed"] = LT.row_id("aquacorr", 2000, "aqchip_2000")
    e.freeze = {"_sha256": "f" * 64, "_path": str(e.tmp / "FREEZE_orbit_S.json"), "data_version": "synthetic"}
    monkeypatch.setattr(LK, "load_freeze", lambda *a, **k: dict(e.freeze))
    monkeypatch.setattr(LK, "registry_rows", lambda *a, **k: 0)
    monkeypatch.setattr(LK, "control_row", lambda *a, **k: False)
    return e


def registry_rows(spec, rec):
    return [{"id": spec.lock_row, "experiment": TR.LOCK_EXPERIMENT,
             "extra": {"lock_sha256": spec.lock_sha256, "ids_sha256": dict(spec.ids_sha256),
                       "candidate_ids_sha256": rec["candidate_ids_sha256"]}},
            {"id": spec.stamp_row, "experiment": "orbit/prereg_snapshot",
             "extra": {"written_by": "lead", "sha256": {f"docs/preregistration/{Path(spec.lock_file).name}":
                                                        spec.lock_sha256,
                                                        **{f"docs/preregistration/{Path(p).name}": spec.ids_sha256[k]
                                                           for k, p in spec.ids_files.items()}}}}]


class Src(TR.Sources):
    """The real readers on the synthetic data root, one worker; the M7 list of the synthetic world."""

    def __init__(self, e, **k):
        super().__init__(workers=1, spec=e.spec, **k)
        self.e, self.calls = e, []

    def __getattribute__(self, name):
        if not name.startswith("_") and name in TR.Sources.__dict__ and callable(TR.Sources.__dict__[name]):
            object.__getattribute__(self, "calls").append(name)
        return object.__getattribute__(self, name)

    def m7_list(self):
        TR.pinned(M7.LIST_PATH)
        return M7.load_list(M7.LIST_PATH, sha256=self.e.m7sha, n_rows=4)


def prep(e, L, **k):
    src = k.pop("sources", None) or Src(e)
    return TR.prepare(e.freeze, sources=src, spec=e.spec, registry=e.registry, lock_module=L, log=lambda *a: None,
                      **k)


def claim(e):
    assert str(Path(paths.RUNS_ROOT).resolve()).startswith(str(Path(e.tmp).resolve()))
    return LK.claim(TR.LOOK, e.freeze, register=False)


@pytest.fixture
def world(tmp_path, monkeypatch, L):
    return make_world(tmp_path, monkeypatch, L)


@pytest.fixture
def loaded(world, L):
    p = prep(world, L)
    claim(world)
    return world, p, TR.load(world.freeze, p, log=lambda *a: None)


# ------------------------------------------------------------------------------------------------ the gate
def test_refused_without_an_open_claim_before_anything_is_read(world, L, monkeypatch):
    src = Src(world)
    p = prep(world, L, sources=src)
    assert not set(src.calls) & {*TR.VALUE_READERS, "pixels", "row_features", "context_arrays",
                                 "context_candidates"}                      # prepare reads no value, no chip array
    src.calls.clear()
    for prepared in (p, None):
        with pytest.raises(ProtectedDataError, match="open M2S/test claim"):
            TR.load(world.freeze, prepared, sources=src, spec=world.spec, registry=world.registry, lock_module=L)
    assert src.calls == []                                                   # refused before any read at all
    claim(world)
    other = {**world.freeze, "_sha256": "e" * 64}                           # the claim of another freeze
    with pytest.raises(ProtectedDataError, match="open M2S/test claim"):
        TR.load(other, p, sources=src)
    assert src.calls == []


def test_the_v1_gate_runs_before_the_first_value_column(world, L, monkeypatch):
    src = Src(world)
    p = prep(world, L, sources=src)
    claim(world)
    src.calls.clear()
    order, real = [], LK.check_rows

    def gate(mask, **k):
        order.append(("gate", len(src.calls), k.get("allow_test")))
        return real(mask, **k)

    monkeypatch.setattr(LK, "check_rows", gate)
    TR.load(world.freeze, p, log=lambda *a: None)
    first = min(i for i, c in enumerate(src.calls) if c in TR.VALUE_READERS)
    assert order == [("gate", 0, True)] and first >= order[0][1]
    assert set(TR.VALUE_READERS) <= set(src.calls)
    # a gate that refuses (no freeze file, a sealed look) stops the loader before any value read
    src.calls.clear()
    monkeypatch.setattr(LK, "check_rows", lambda mask, **k: (_ for _ in ()).throw(ProtectedDataError("no freeze")))
    with pytest.raises(ProtectedDataError, match="no freeze"):
        TR.load(world.freeze, p)
    assert not set(src.calls) & set(TR.VALUE_READERS)


def test_protected_rows_only_inside_the_claim_and_never_after_sealing(world, L, monkeypatch):
    src = Src(world)
    p = prep(world, L, sources=src)
    assert not set(src.calls) & {"pixels", "row_features", "context_arrays", "context_candidates"}
    claim(world)
    TR.load(world.freeze, p, log=lambda *a: None)
    assert {"pixels", "row_features", "context_arrays", "context_candidates"} <= set(src.calls)
    LK._excl_write(LK.look_dir(TR.LOOK) / "PREDICTIONS_SAVED.json", {"sealed": True})     # access closes at sealing
    src.calls.clear()
    with pytest.raises(ProtectedDataError, match="open M2S/test claim"):
        TR.load(world.freeze, p)
    assert src.calls == []


# ------------------------------------------------------------------------------------------------ the lock
def test_exact_id_reproduction_against_the_lock(loaded):
    e, p, (df, pix, feats, ctx, rec) = loaded
    lake = set(e.ids_files["lake"].read_text().splitlines())
    nonlake = set(e.ids_files["nonlake"].read_text().splitlines())
    assert set(p.locked["row_id"]) == lake | nonlake and len(p.locked) == len(lake) + len(nonlake)
    assert {e.rid[k] for k in ("in", "hi", "merge_rep", "y2022", "presumed")} <= lake
    assert {e.wid[k] for k in ("ntu", "fnu", "mixed", "added", "unlab_nb", "gaveway", "gw_presumed")} <= lake
    assert not {e.rid[k] for k in ("c1_i", "c1_ii", "c1_rep", "o2_fit", "g_lab")} & (lake | nonlake)
    cell = LK.test_s_cell(df)
    for k, ids in (("lake", lake), ("nonlake", nonlake)):
        m = cell == TR.CELL_OF[k]
        assert set(df["row_id"][m]) <= ids and not set(df["row_id"][~m]) & ids
        assert rec["rows"][k]["n_rows"] + sum(rec["no_label"][k].values()) == len(ids)
    assert not df["row_id"].duplicated().any() and set(df["row_id"]) <= lake | nonlake
    # every row as the frozen rule builds it: the same row id, chip and split columns as the lock's key row
    key = p.locked.set_index("row_id")
    for c in ("chip_id", "row_src_id", "block", "role"):
        assert (df.set_index("row_id")[c] == key.loc[df["row_id"], c]).all(), c
    assert rec["c1"]["equals_lock"] and rec["c1"]["n_locked_rows_matching"] == 0
    assert rec["n_rows_waterbody_or_block_differs_from_the_locked_key_row"] == 0
    assert rec["c1"]["cells"]["lake"]["n_excluded"] == e.lock["excluded_rows"]["c1_m7"]["lake"]["n_rows"]
    assert rec["o2"]["recomputed"] is False and rec["lock"]["reproduced"]
    merged = df.set_index("row_id").loc[e.rid["merge_rep"]]
    assert merged["n_merged"] == 2 and merged["chla"] == pytest.approx((30.0 + 10.0 + e.mid["merge_rep"] % 5) / 2)
    assert np.isnan(df.set_index("row_id").loc[e.rid["in"], "chla"])                    # in-vivo chl-a
    assert np.isnan(df.set_index("row_id").loc[e.rid["hi"], "chla"])                    # valid range


def _rewrite(path, text):
    path = Path(path)
    path.chmod(0o644)
    path.write_text(text)


def test_refused_on_an_id_list_or_record_sha_mismatch(world, L):
    import dataclasses

    lines = world.ids_files["lake"].read_text().splitlines()
    _rewrite(world.ids_files["lake"], "".join(f"{i}\n" for i in lines[1:]))       # one locked id less
    with pytest.raises(TR.LoaderError, match="differ from the stamped sha256"):
        prep(world, L)
    _rewrite(world.ids_files["lake"], "".join(f"{i}\n" for i in lines))
    prep(world, L)                                                                  # restored: accepted
    bad_rows = registry_rows(world.spec, world.lock)
    bad_rows[1]["extra"]["written_by"] = "m2"
    with pytest.raises(TR.LoaderError, match="lead's stamp"):
        TR.prepare(world.freeze, sources=Src(world), spec=world.spec, registry=bad_rows, lock_module=L)
    bad_rows = registry_rows(world.spec, world.lock)
    bad_rows[0]["extra"]["ids_sha256"]["lake"] = "0" * 64
    with pytest.raises(TR.LoaderError, match="lock row"):
        TR.prepare(world.freeze, sources=Src(world), spec=world.spec, registry=bad_rows, lock_module=L)
    # a lock record whose candidate sha256 differs from the re-run (record re-stamped so the files match)
    rec = json.loads(world.lockf.read_text())
    rec["candidate_ids_sha256"]["lake"] = "0" * 64
    _rewrite(world.lockf, json.dumps(rec))
    spec = dataclasses.replace(world.spec, lock_sha256=_sha(world.lockf))
    rows = registry_rows(spec, rec)
    with pytest.raises(TR.LoaderError, match="candidate ids differ"):
        TR.prepare(world.freeze, sources=Src(world), spec=spec, registry=rows, lock_module=L)


def test_refused_when_the_inputs_changed_after_the_lock(world, L):
    smp_f = paths.PROCESSED / HIST / "matchups.parquet"
    mt = pd.read_parquet(smp_f)
    mt.loc[mt.request_key.str.startswith("ntu|"), "scl_c3_n_water_chip"] = 2.0     # the ntu chip now fails QC
    mt.to_parquet(smp_f, index=False)
    with pytest.raises(TR.LoaderError, match="stages differ"):
        prep(world, L)


def test_an_unlocked_test_s_row_is_refused(loaded, monkeypatch):
    e, p, (df, *_rest) = loaded
    gone = df["row_id"].iloc[0]
    with pytest.raises(TR.LoaderError, match="not locked ids"):
        TR._cell_check(df, {k: v for k, v in p.cell_of_id.items() if k != gone}, "rows")
    wrong = dict(p.cell_of_id)
    wrong[gone] = LK.CELL_NONLAKE if wrong[gone] == LK.CELL_LAKE else LK.CELL_LAKE
    with pytest.raises(TR.LoaderError, match="another cell"):
        TR._cell_check(df, wrong, "rows")
    # inside load: a row the frozen rule builds whose id is missing from the list is refused, not dropped
    p.cell_of_id = {k: v for k, v in p.cell_of_id.items() if k != gone}
    with pytest.raises(TR.LoaderError, match="not locked ids"):
        TR.load(e.freeze, p, log=lambda *a: None)


def test_a_locked_id_that_is_not_a_candidate_is_refused(world, L):
    lst = TR.verify_lock(world.spec, world.registry, L)
    st = TR.candidate_stage(L, M7.load_list(M7.LIST_PATH, sha256=world.m7sha, n_rows=4))
    lock = {**lst, "ids": {**lst["ids"], "lake": lst["ids"]["lake"] | {"0" * 16}}}
    with pytest.raises(TR.LoaderError, match="not Test-S candidates"):
        TR.reproduce(L, st, lock)
    lock = {**lst, "ids": {**lst["ids"], "lake": lst["ids"]["lake"] | {world.rid["c1_i"]}}}
    with pytest.raises(TR.LoaderError, match="M7 keys list"):
        TR.reproduce(L, st, lock)


# ------------------------------------------------------------------------------------------------ labels
def test_no_label_accounting_by_cell_and_reason(loaded):
    e, p, (df, _pix, _f, _c, rec) = loaded
    assert rec["no_label"]["lake"] == {"wqp_preference": 1, "wqp_preference_presumed_label": 1, "surface_rule": 1,
                                       "added_row_gives_way": 2, "no_label_after_rules": 3}
    assert rec["no_label"]["nonlake"] == {r: 0 for r in TR.REASONS}
    # the two presumed readings (lead ruling), by cell
    assert rec["presumed"] == {"lake": {"wqp_preference_presumed_label": 1,
                                        "added_row_gives_way_to_a_presumed_base_row": 1},
                               "nonlake": {"wqp_preference_presumed_label": 0,
                                           "added_row_gives_way_to_a_presumed_base_row": 0}}
    assert e.wid["gw_presumed"] not in set(df["row_id"])                      # gave way to a never-read row
    # pipeline order of the reasons, written into the record
    assert rec["no_label_reason_order"] == list(TR.REASONS) == [
        "wqp_preference", "wqp_preference_presumed_label", "surface_rule", "added_row_gives_way",
        "no_label_after_rules"]
    ids = set(df["row_id"])
    assert e.rid["wqp_pref"] not in ids and e.wid["pref"] in ids                 # WQP preferred (labelled)
    assert e.rid["presumed"] not in ids                                         # neighbour never read: presumed
    assert e.rid["y2022"] in ids and e.wid["unlab_nb"] not in ids               # unlabelled neighbour: kept
    assert e.rid["in"] in ids and e.wid["gaveway"] not in ids                   # added row gives way to a base row
    assert not {e.rid["lo"], e.wid["mixed"], e.wid["added_none"]} & ids
    assert rec["wqp_preference"] == {**rec["wqp_preference"], "n_dropped": 1, "n_dropped_presumed_label": 1}
    add = df[df["added"]]
    assert list(add["row_id"]) == [e.wid["added"]] and add["doc"].iloc[0] == 5.0
    assert add[list(D.TARGETS)].isna().all().all() and np.isnan(add["turbidity_fnu_v1"]).all()
    r = df.set_index("row_id")
    assert r.loc[e.wid["two_chips"], "tp"] == pytest.approx(0.06)               # replicate median (R-3)
    assert r.loc[e.rid["in"], "tp"] == pytest.approx(0.03)                      # R-8 station join
    assert r.loc[e.wid["ntu"], "doc_cens"] and r.loc[e.wid["ntu"], "doc_dl"] == 0.5 and np.isnan(r.loc[e.wid["ntu"],
                                                                                                         "doc"])
    assert rec["values_read"]["wqp_discrete_rows"]["tp"] == 3                   # the 2018 result is never read


def test_turbidity_is_the_ntu_class_ntu_plus_unspecified(loaded):
    e, _p, (df, *_r) = loaded
    r = df.set_index("row_id")
    assert r.loc[e.wid["ntu"], "turbidity"] == 4.0 and r.loc[e.wid["ntu"], "turbidity_unit_class"] == "NTU"
    assert r.loc[e.rid["in"], "turbidity"] == 3.0 and r.loc[e.rid["in"], "turbidity_unit_class"] == "unspecified"
    assert np.isnan(r.loc[e.wid["fnu"], "turbidity"]) and r.loc[e.wid["fnu"], "turbidity_fnu_v1"] == 5.0
    assert r.loc[e.wid["fnu"], "turbidity_unit_class"] == "FNU"
    assert e.wid["mixed"] not in r.index                                        # mixed units: no turbidity label
    has = df["turbidity"].notna()
    assert set(df.loc[has, "turbidity_unit_class"]) == {"NTU", "unspecified"} == set(D.TURBIDITY_FIT_CLASSES)


def test_labels_come_through_wqp_surface_and_targets_never_wqp_v2(world, L, monkeypatch):
    tree = ast.parse((REPO / "sentinel/models/orbit_v2/testrows.py").read_text())
    names = {a.name for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
    mods = {n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert not any("wqp_v2" in x for x in names | mods)
    assert {"wqp_surface", "targets"} <= names
    poison = types.ModuleType("sentinel.data.wqp_v2")
    poison.__getattr__ = lambda name: (_ for _ in ()).throw(AssertionError(f"wqp_v2.{name} was used"))
    monkeypatch.setitem(sys.modules, "sentinel.data.wqp_v2", poison)
    calls = {"apply": 0, "labels": 0}
    real_apply, real_lab = WS.apply, T.site_date_labels

    def apply(smp, log=print, side=None):
        calls["apply"] += 1
        assert side is not None and set(side["sample_key"]) == set(smp["sample_key"])   # this side table, these rows
        return real_apply(smp, log=log, side=side)

    def labels(res, target):
        calls["labels"] += 1
        return real_lab(res, target)

    monkeypatch.setattr(WS, "apply", apply)
    monkeypatch.setattr(T, "site_date_labels", labels)
    p = prep(world, L)
    claim(world)
    df = TR.load(world.freeze, p, log=lambda *a: None)[0]
    assert calls["apply"] == 1 and calls["labels"] >= 2
    assert world.wid["unlab_nb"] not in set(df["row_id"])                     # no surface result: no label
    with pytest.raises(TR.LoaderError, match="side table"):
        import dataclasses
        TR.prepare(world.freeze, sources=Src(world), spec=dataclasses.replace(world.spec, side_table_sha256="0" * 64),
                   registry=world.registry, lock_module=L)


def _v1_tables(monkeypatch, e):
    monkeypatch.setattr(WS, "require_rulings", lambda: None)
    return D.aquacorr_rows(log=lambda *a: None), D.wqp_rows(log=lambda *a: None)


def test_label_assembly_equals_the_frozen_functions(world, L, monkeypatch):
    """data.aquacorr_rows / data.wqp_rows read every row; the loader's assembly gives the same rows for its keys."""
    aq_all, wq_all = _v1_tables(monkeypatch, world)
    src = Src(world)
    mids = sorted(aq_all["row_src_id"].unique())
    mine = TR.aquacorr_rows(src.aquacorr_requests(mids), src.aquacorr_plan(), src.index("aquacorr"))
    cols = list(aq_all.columns)
    pd.testing.assert_frame_equal(mine[cols].sort_values(["row_src_id", "chip_id"]).reset_index(drop=True),
                                  aq_all.sort_values(["row_src_id", "chip_id"]).reset_index(drop=True))
    want = set(TR._pairs(wq_all["row_src_id"].str.split("|").str[0], wq_all["date"]))
    smp = src.wqp_samples(want)
    mt = TR.chosen_matchups(src.wqp_matchups(want), src.index("wqp"))
    base = smp[smp.target.isin(D.TARGETS) & smp.jrc_water_ok.astype("boolean").fillna(False)]
    mw, _ = TR.wqp_rows(smp, mt, src.side_table(base["sample_key"]))
    pd.testing.assert_frame_equal(mw[list(wq_all.columns)].sort_values("row_src_id").reset_index(drop=True),
                                  wq_all.sort_values("row_src_id").reset_index(drop=True), check_dtype=False)


def test_added_rows_and_the_r8_join_equal_the_dev_v5m_builder(world, L, monkeypatch):
    p = prep(world, L)
    base = pd.DataFrame({"source": pd.Series(dtype=object), "row_src_id": pd.Series(dtype=object),
                         "lat": pd.Series(dtype=float), "lon": pd.Series(dtype=float),
                         "date": pd.Series(dtype="datetime64[ns]")})
    monkeypatch.setattr(B, "log", lambda *a: None)
    _out, prot, _c = B.added_rows(base, [HIST])
    src = Src(world)
    sk = src.wqp_sample_keys(set(TR._pairs(prot["row_src_id"].str.split("|").str[0], prot["date"])))
    sk["date"] = TR._dates(sk["date"]).to_numpy()
    mine = TR.wqp_added_rows(sk, TR.chosen_matchups(src.wqp_matchups(set(TR._pairs(sk.point_key, sk.date))),
                                                    src.index("wqp")))
    mine = p.LS.assign_split(mine)
    mine["row_id"] = p.LS.row_ids(mine.source, mine.row_src_id, mine.chip_id)
    cols = ["row_id", "row_src_id", "chip_id", "site_id", "item_id", "waterbody", "role", "block"]
    a = mine[mine["row_id"].isin(set(prot["row_id"]))][cols].sort_values("row_id").reset_index(drop=True)
    b = prot[cols].sort_values("row_id").reset_index(drop=True)
    assert len(a) == len(b) == len(prot) and a.astype(str).equals(b.astype(str))
    # R-8 / C-9 join: the builder's function for the development roles, the loader's for the test role
    monkeypatch.setattr(T, "site_roles", BT._fake_site_roles)
    rows = pd.DataFrame([r[:7] for r in JOIN_ROWS], columns=["source", "site_id", "lon", "lat", "waterbody", "role",
                                                            "buffer_excluded"])
    s1, t1, c1 = B.join_sites(rows, BT._stations())
    s2, t2, c2 = TR.join_sites(rows, BT._stations(), T.DEV_ROLES)
    assert list(s1) == list(s2) == [r[7] for r in JOIN_ROWS] and t1.equals(t2)
    flip = {"train": "test", "test": "train"}
    truth = {k: (v[0], flip.get(v[1], v[1]), v[2]) for k, v in BT.TRUTH.items()}
    monkeypatch.setattr(BT, "TRUTH", truth)
    s3, _t3, _c3 = TR.join_sites(rows.assign(role=rows.role.map(lambda r: flip.get(r, r))), BT._stations(), ("test",))
    assert list(s3) == [r[7] if r[5] == "train" else None for r in JOIN_ROWS]


JOIN_ROWS = [  # the builder test's truth table: source, site_id, lon, lat, waterbody, role, buffer_excluded -> site
    ("wqp", "W-train", 5.0, 10.0, "L1", "train", False, "W-train"),
    ("wqp", "W-test", 5.0, 11.0, "L1", "train", False, None),
    ("wqp", "W-buf", 5.0, 12.0, "L1", "train", False, None),
    ("wqp", "W-val", 5.0, 13.0, "L4", "train", False, None),
    ("wqp", "W-train", 5.0, 10.0, "L8", "train", False, None),
    ("wqp", "W-gone", 5.0, 14.0, "L1", "train", False, None),
    ("wqp", "W-train", 5.0, 10.0, "L1", "train", True, None),
    ("wqp", "W-train", 5.0, 10.0, "L1", "test", False, None),
    ("aquacorr", "", 5.0, 20.0, "L2", "train", False, "A-near"),
    ("aquacorr", "", 5.0, 20.0, "L2", "val", False, "A-val"),
    ("aquacorr", "", 5.0, 20.0, "L9", "train", False, None),
    ("aquacorr", "", 5.0, 30.0, "L5", "train", False, None),
    ("aquacorr", "", 5.0, 40.0, "L6", "val", False, "A-tie-a"),
    ("aquacorr", "", 5.0, 50.0, "L2", "train", False, None),
    ("aquacorr", "", 5.0, 20.0, "L2", "train", True, None),
]


# ------------------------------------------------------------------------------------------------ chips and context
def test_dev_v5m_format_context_inside_the_rule(loaded):
    e, p, (df, pix, feats, (cmeta, carrays), rec) = loaded
    n = len(df)
    assert set(DM.ROW_ARRAYS) <= set(feats) and all(len(feats[k]) == n for k in DM.ROW_ARRAYS)
    assert all(len(v) == n for v in pix.values()) and pix["n_pix"].min() > 0
    assert list(cmeta.columns) == list(TR.CTX_META_COLS) and all(len(v) == len(cmeta) for v in carrays.values())
    assert (cmeta["role"] == "test").all() and not cmeta["buffer_excluded"].any()
    DM.check_context(df, feats["cidx"], feats["cdt"], cmeta)
    assert (feats["cidx"] >= 0).any() and rec["context"]["n_context_chips"] == len(cmeta)
    assert {"row_id", "block", "waterbody", "lat", "lon", "date", "role", "in_lake", "buffer_excluded", "added",
            "source", "platform", "item_id", "sensing_time_utc", "protected", "chip_date", "turbidity_unit_class",
            *D.TARGETS, *DM.new_cols()} <= set(df.columns)
    LK.require_test_s_only(df)


def test_the_context_pin_must_still_describe_the_stores(world, L):
    ai = paths.PROCESSED / "s2_chips" / "wqp" / "index" / "part-00000.parquet"
    ix = pd.read_parquet(ai)
    extra = ix.iloc[[0]].assign(request_key="late|req0", chip_id="late_chip")             # a chip added after the pin
    pd.concat([ix, extra], ignore_index=True).to_parquet(ai, index=False)
    with pytest.raises(TR.LoaderError, match="context-store pin"):
        prep(world, L)


# ------------------------------------------------------------------------------------------------ pins
def test_nothing_outside_data_pin_specs_is_read(world, L, monkeypatch):
    for name, (d, pats) in LK.DATA_PIN_SPECS.items():
        root = Path(TR._pin_root(d))
        for pat in pats:
            assert TR.pinned(root / pat.replace("**/", "a/").replace("*", "x")), (name, pat)
    for bad in (paths.PROCESSED / "gloria" / "gloria_samples.parquet", DM.cache_dir() / DM.TABLE,
                paths.PROCESSED / "wqp_discrete" / "variable=tp" / "other.parquet",
                paths.PROCESSED / "s2_chips" / "wqp" / "shards" / "a" / "b.npz", REPO / "README.md"):
        with pytest.raises(TR.LoaderError, match="DATA_PIN_SPECS"):
            TR.pinned(bad)
    import pyarrow.dataset as ds
    import pyarrow.parquet as pq

    seen = []
    roots = [Path(r).resolve() for r in (paths.PROCESSED, paths.RUNS_ROOT, paths.MANIFESTS, paths.RAW)]

    def rec(fn):
        def f(path, *a, **k):
            q = Path(str(path)).resolve()
            if any(str(q).startswith(str(r)) for r in roots):
                seen.append(q)
            return fn(path, *a, **k)
        return f

    for mod, name in ((pd, "read_parquet"), (pq, "read_table"), (pq, "read_schema"), (np, "load"), (ds, "dataset")):
        monkeypatch.setattr(mod, name, rec(getattr(mod, name)))
    p = prep(world, L)
    claim(world)
    TR.load(world.freeze, p, log=lambda *a: None)
    assert seen and all(TR.pinned(q) for q in seen)
    assert set(p.columns_read) <= set(world.lock["columns_read"])
    # a reader pointed at an unpinned file is refused before it opens it
    monkeypatch.setattr(WS, "side_dir", lambda: paths.PROCESSED / "elsewhere")
    with pytest.raises(TR.LoaderError, match="DATA_PIN_SPECS"):
        Src(world).side_meta()


# ------------------------------------------------------------------------------------------------ determinism
def test_output_is_deterministic(world, L):
    out = []
    for i in range(2):
        p = prep(world, L)
        if i == 0:
            claim(world)
        out.append(TR.load(world.freeze, p, log=lambda *a: None))
    (d1, p1, f1, c1, r1), (d2, p2, f2, c2, r2) = out
    pd.testing.assert_frame_equal(d1, d2)
    assert sorted(p1) == sorted(p2) and all(np.array_equal(p1[k], p2[k], equal_nan=True) for k in p1)
    assert sorted(f1) == sorted(f2) and all(np.array_equal(f1[k], f2[k], equal_nan=True) for k in f1)
    pd.testing.assert_frame_equal(c1[0], c2[0])
    assert all(np.array_equal(c1[1][k], c2[1][k], equal_nan=True) for k in c1[1])
    assert json.dumps(r1, sort_keys=True) == json.dumps(r2, sort_keys=True)
    assert list(d1["row_id"]) == sorted(d1.loc[~d1["added"], "row_id"]) + sorted(d1.loc[d1["added"], "row_id"])


# ------------------------------------------------------------------------------------------------ depth presence
def _side_depth(world, keep_depth):
    """Rewrite the synthetic side table with sample depths only where ``keep_depth(sample_key)``; returns the spec."""
    import dataclasses

    f = paths.PROCESSED / WS.SIDE_NAME / WS.SIDE_FILE
    side = pd.read_parquet(f)
    side["sample_depth_m"] = side["sample_depth_m"].where(side["sample_key"].map(keep_depth))
    side.to_parquet(f, index=False)
    m = paths.PROCESSED / WS.SIDE_NAME / WS.META_FILE
    meta = json.loads(m.read_text())
    meta["side_table_sha256"] = _sha(f)
    m.write_text(json.dumps(meta))
    return dataclasses.replace(world.spec, side_table_sha256=_sha(f))


def test_prepare_refuses_when_no_locked_non_secchi_sample_has_a_depth(world, L):
    spec = _side_depth(world, lambda k: False)
    with pytest.raises(TR.LoaderError, match="sample depth"):
        TR.prepare(world.freeze, sources=Src(world), spec=spec,
                   registry=registry_rows(spec, world.lock), lock_module=L)


def test_prepare_passes_when_some_have_a_depth_and_records_both_counts(world, L):
    p0 = prep(world, L)
    assert p0.depth["n_depth_present"] >= 1 and p0.depth["n_depth_missing"] >= 1          # unlab_nb has none
    one = "WQP-A1|2021-03-01|turbidity|c|NTU"
    spec = _side_depth(world, lambda k: k == one)
    p = TR.prepare(world.freeze, sources=Src(world), spec=spec, registry=registry_rows(spec, world.lock),
                   lock_module=L)
    assert p.depth["n_depth_present"] == 1
    assert p.depth["n_depth_present"] + p.depth["n_depth_missing"] == p.depth["n_non_secchi_samples"] > 1
    claim(world)
    rec = TR.load(world.freeze, p, log=lambda *a: None)[4]
    assert rec["depth_presence_before_claim"] == p.depth


def test_the_depth_check_reads_no_value_column(world, L, monkeypatch):
    import pyarrow.parquet as pq

    reads = []

    def rec(fn):
        def f(path, *a, columns=None, **k):
            reads.append((Path(str(path)).as_posix(), None if columns is None else list(columns)))
            return fn(path, *a, columns=columns, **k)
        return f

    real_read = T._read

    def t_read(target, columns, *a, **k):
        reads.append((T.source_file(target).as_posix(), list(columns)))
        return real_read(target, columns, *a, **k)

    monkeypatch.setattr(pd, "read_parquet", rec(pd.read_parquet))
    monkeypatch.setattr(pq, "read_table", rec(pq.read_table))
    monkeypatch.setattr(T, "_read", t_read)
    src = Src(world)
    p = prep(world, L, sources=src)
    assert "side_depth_present" in src.calls and not set(src.calls) & set(TR.VALUE_READERS)
    side = [c for f, c in reads if f.endswith(WS.SIDE_FILE)]
    assert side and all(c is not None and set(c) <= {"sample_key", "sample_depth_m"} for c in side)
    assert ["sample_key", "sample_depth_m"] in side
    for f, c in reads:
        if f.endswith(("/s2_chip_requests.parquet", "/samples.parquet")):
            assert c is not None and not [x for x in c if L.label_like(x)], (f, c)
        if "/wqp_discrete/variable=" in f:
            assert c is not None and not set(c) & set(T.VALUE_COLS), (f, c)
    assert p.depth["n_non_secchi_samples"] > 0


# ------------------------------------------------------------------------------------------------ review fixes
FORBIDDEN_BEFORE_CLAIM = {"censored", "censor_type", "depth_m", "activity_relative_depth", "status_class", "value",
                          "detection_limit"}


def test_prepare_requests_no_label_censoring_or_depth_column_from_any_reader(world, L, monkeypatch):
    """F-1: before the claim no reader is asked for a value, detection limit, censoring flag, depth or status column
    (nor any label-like column); the side-table depth PRESENCE read (sample_key, sample_depth_m) is the only depth read
    and targets.read_keys / key_counts are never used."""
    import pyarrow.dataset as ds
    import pyarrow.parquet as pq

    reads = []
    schema = pq.read_schema

    def rec(fn):
        def f(path, *a, columns=None, **k):
            name = str(path if isinstance(path, (str, Path)) else path.name)    # a path or an open file
            cols = list(columns) if columns is not None else list(schema(name).names)
            reads.append((Path(name).as_posix(), cols, columns is None))
            return fn(path, *a, columns=columns, **k)
        return f

    def never(*a, **k):
        raise AssertionError("a targets key reader was used before the claim")

    monkeypatch.setattr(pd, "read_parquet", rec(pd.read_parquet))
    monkeypatch.setattr(pq, "read_table", rec(pq.read_table))
    monkeypatch.setattr(ds, "dataset", never)
    for name in ("_read", "read_keys", "key_counts", "read_results"):
        monkeypatch.setattr(T, name, never)
    src = Src(world)
    p = prep(world, L, sources=src)
    assert "result_unit_keys" in src.calls and not set(src.calls) & set(TR.VALUE_READERS)
    assert set(p.unit_check) == set(T.SPECS) and sum(v["n_rows_checked"] for v in p.unit_check.values()) > 0
    depth_reads = [c for f, c, _ in reads if "sample_depth_m" in c]
    assert depth_reads == [list(TR.DEPTH_COLS)]
    for f, cols, whole in reads:
        if f.endswith(WS.SIDE_FILE):
            assert not whole and set(cols) <= set(TR.DEPTH_COLS), (f, cols)
            continue
        bad = (set(cols) & FORBIDDEN_BEFORE_CLAIM) | {c for c in cols if L.label_like(c)}
        assert not bad, (f, sorted(bad))
    wd = [c for f, c, _ in reads if "/wqp_discrete/variable=" in f]
    assert wd and all(c == list(TR.UNIT_KEY_COLS) for c in wd)


def test_prepare_refuses_another_new_target_unit_before_the_claim(world, L):
    import pyarrow as pa
    import pyarrow.parquet as pq

    f = T.source_file("tp")
    t = pq.read_table(f).to_pylist()
    t.append({**t[0], "unit": "ug/L", "activity_start_date": pd.Timestamp("2016-01-01").date(),
              "status_class": "rejected", "depth_m": 30.0})      # rejected and deep: a superset check still sees it
    pq.write_table(pa.Table.from_pylist(t, schema=pq.read_schema(f)), f)
    with pytest.raises(TR.LoaderError, match="unit"):
        prep(world, L)


def test_samples_are_filtered_by_date_at_the_reader(world, L, monkeypatch):
    """F-2: inside the claim the sample reader filters by date as well as by point, so the 2024 sample of a locked
    point never leaves the file."""
    import pyarrow.parquet as pq

    seen, real = [], pq.read_table

    def read_table(path, *a, columns=None, filters=None, **k):
        t = real(path, *a, columns=columns, filters=filters, **k)
        if str(path).endswith("/samples.parquet"):
            d = pd.to_datetime(pd.Series(t.column("date").to_pylist())) if t.num_rows else pd.Series([], dtype=object)
            seen.append(([x[0] for x in (filters or [])], d.max() if len(d) else None))
        return t

    p = prep(world, L)
    claim(world)
    monkeypatch.setattr(pq, "read_table", read_table)
    TR.load(world.freeze, p, log=lambda *a: None)
    assert seen and all("date" in cols and "point_key" in cols for cols, _ in seen)
    assert all(mx is None or mx <= pd.Timestamp(LK.ARCHIVE_DATE_MAX) for _, mx in seen)
    lo, hi = TR._day_bounds(pq.read_schema(paths.PROCESSED / HIST / "samples.parquet").field("date").type,
                            ["2020-06-01", "2021-03-05"])
    assert pd.Timestamp(lo.as_py()) == pd.Timestamp("2020-06-01") and pd.Timestamp(hi.as_py()) == pd.Timestamp(
        "2021-03-06")


def test_load_refuses_keys_prepared_under_no_freeze(world, L):
    """F-3: a prepared object that carries no freeze sha256 is refused, as is one of another freeze."""
    p = TR.prepare(None, sources=Src(world), spec=world.spec, registry=world.registry, lock_module=L,
                   log=lambda *a: None)
    claim(world)
    with pytest.raises(TR.LoaderError, match="no freeze or another freeze"):
        TR.load(world.freeze, p, log=lambda *a: None)
    p.freeze_sha256 = "e" * 64
    with pytest.raises(TR.LoaderError, match="no freeze or another freeze"):
        TR.load(world.freeze, p, log=lambda *a: None)
