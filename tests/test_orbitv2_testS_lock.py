# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""scripts/data/orbitv2_testS_lock.py (the keys-only Test-S id-list lock) on synthetic key tables only.

Every table is a small synthetic parquet file under a temporary data root; the lake assignment is a synthetic
look-up table fed to the frozen ``split.assign``; the dev_v5m table, the M7 list and the v1 FREEZE pins are synthetic
too. No real table, label, registry row, run log or file under docs/preregistration or the real runs root is read
or written: TrainingRun and the registry writer are replaced, and the real preregistration folder is checked to be
unchanged after every test. The synthetic files DO carry label columns (``chla_value``, ``value``, ``chla``, ``tp``
...) so that the keys-only reader is tested against files where a whole-table read would bring labels in."""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import inspect
import json
import stat
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from sentinel.core import paths
from sentinel.models.orbit import data as D
from sentinel.models.orbit import features as F1
from sentinel.models.orbit import split as SP
from sentinel.models.orbit_v2 import looks as LK
from sentinel.models.orbit_v2 import m7keys as M7

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "data" / "orbitv2_testS_lock.py"
REAL_PRE = REPO / "docs" / "preregistration"
REAL_RUNS_ROOT = Path(paths.RUNS_ROOT).resolve()
M = 1.0 / 111_195.0                      # one metre of latitude, in degrees
TAG = "20261209"
HIST = "s2_wqp_matchups_hist"
LABEL_COLUMNS_IN_FILES = ("chla_value", "tss_value", "sdd_value", "turbidity_value", "doc_value", "chla_outlier",
                          "chla_method_class", "value", "value_min", "detection_limit", "censored", "n_results",
                          "chla", "tss", "turbidity", "secchi", "tp", "tp_cens", "tp_dl", "doc", "turbidity_fnu")


@pytest.fixture(scope="module")
def L():
    spec = importlib.util.spec_from_file_location("orbitv2_testS_lock_under_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.log = lambda *a: None
    return mod


def _real_lock_files():
    return sorted((p.name, p.stat().st_mtime_ns) for p in REAL_PRE.glob("orbit_testS_*"))


class _Run:
    def __init__(self, *a, **k):
        self.metrics, self.notes = {}, []

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def metric(self, k, v):
        self.metrics[k] = v

    def note(self, t):
        self.notes.append(t)


@pytest.fixture(autouse=True)
def _guard(L, monkeypatch):
    """No real registry row, no run-log entry, no real preregistration file; nothing under the real runs root."""
    before = _real_lock_files()

    def no_registry(**k):
        raise AssertionError("a test tried to write a registry row")

    monkeypatch.setattr(L, "_log_result", no_registry)
    monkeypatch.setattr(L, "TrainingRun", _Run)
    monkeypatch.setattr(L, "read_registry", lambda *a, **k: [])
    yield
    assert _real_lock_files() == before, "a test changed docs/preregistration"


# ------------------------------------------------------------------------------------------------ geometry
def _grid(n=60000):
    for i in range(n):
        yield 30.0 + (i % 150) * 0.137, -124.0 + (i // 150) * 0.173


def lake_anchor(role):
    """A pour point whose 50-km lake block has ``role`` under the frozen rule."""
    for lat, lon in _grid():
        if SP.role_of_block(SP.spatial_blocks([lat], [lon], SP.BLOCK_KM)[0]) == role:
            return lat, lon
    raise AssertionError(role)


def nonlake_region(role, inner=None):
    """A corner point whose 200-km non-lake block holds every point up to 0.06 degrees away and has ``role`` (and,
    if given, the inner-block flag) under the frozen rule."""
    for lat, lon in _grid():
        bl = {SP.spatial_blocks([lat + dy], [lon + dx], SP.NONLAKE_BLOCK_KM)[0]
              for dy in (-0.06, 0.0, 0.06) for dx in (-0.06, 0.0, 0.06)}
        if len(bl) != 1:
            continue
        b = "N" + bl.pop()
        if SP.role_of_block(b) == role and (inner is None or bool(F1.inner_block([b])[0]) == inner):
            return lat, lon
    raise AssertionError((role, inner))


NOLAKE = {"hylak_id": pd.NA, "lake_dist_m": np.nan, "lake_area_km2": np.nan, "lake_pour_lon": np.nan,
          "lake_pour_lat": np.nan, "near_hylak_id": pd.NA, "near_dist_m": np.nan, "near_pour_lon": np.nan,
          "near_pour_lat": np.nan}


def _lake(hid, pour, area, dist=0.0):
    return {"hylak_id": hid, "lake_dist_m": dist, "lake_area_km2": area, "lake_pour_lon": pour[1],
            "lake_pour_lat": pour[0], "near_hylak_id": hid, "near_dist_m": dist, "near_pour_lon": pour[1],
            "near_pour_lat": pour[0]}


def fake_lakes(registry):
    """The lake look-up of split.assign from a synthetic table (point key -> lake record); unknown points: no lake."""
    def f(lon, lat):
        keys = SP.point_key(np.asarray(lon, float), np.asarray(lat, float))
        return pd.DataFrame([{"point_key": k, **registry.get(k, NOLAKE)} for k in keys])
    return f


def row_id(source, src, chip):
    return hashlib.sha1(f"{source}|{src}|{chip}".encode()).hexdigest()[:16]


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _item(d, plat="S2A", tile="T14TPL"):
    d = pd.Timestamp(d).strftime("%Y%m%d")
    return f"{plat}_MSIL2A_{d}T170000_N0213_R069_{tile}_{d}T200000"


# ------------------------------------------------------------------------------------------------ synthetic world
def make_env(tmp_path, monkeypatch, L, *, national_row=False, dev_tamper=None, variant=None):
    """A synthetic data root, runs root, dev_v5m table, M7 list and v1 FREEZE pins, with the expected lock."""
    e = SimpleNamespace()
    data, runs = tmp_path / "data", tmp_path / "runs"
    proc, man = data / "processed", data / "manifests"
    for p in (proc, man, runs):
        p.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(paths, "PROCESSED", proc)
    monkeypatch.setattr(paths, "MANIFESTS", man)
    monkeypatch.setattr(paths, "RUNS_ROOT", runs)
    (man / "hydrolakes.json").write_text(json.dumps({"files": [{"path": "processed/hydrolakes/hydrolakes_na_eu.parquet",
                                                               "sha256": "ab" * 32}]}))
    lt, lr = lake_anchor("test"), lake_anchor("train")
    fit, inn = nonlake_region("train", False), nonlake_region("train", True)
    val, tnl = nonlake_region("val"), nonlake_region("test")
    lake_t, lake_r = _lake(101, lt, 0.4), _lake(202, lr, 3.0)
    lake_t_outside = _lake(101, lt, 0.4, dist=300.0)                     # buffer rule (b)
    near_r = {**NOLAKE, "near_hylak_id": 202, "near_dist_m": 600.0, "near_pour_lon": lr[1], "near_pour_lat": lr[0]}
    reg = {}

    def put(lat, lon, rec):
        if rec is not None:
            reg[SP.point_key([lon], [lat])[0]] = rec

    slots = iter([(fit[0] + (i % 6) * 0.007, fit[1] + (i // 6) * 0.007) for i in range(36)])
    aq, wq = [], []

    def A(name, date, where=None, lake=lake_t, **kw):
        lat, lon = where if where is not None else next(slots)
        mid = 1000 + len(aq)
        r = {"name": name, "mid": mid, "lat": lat, "lon": lon, "date": pd.Timestamp(date), "site": f"AQSAT_S{mid}",
             "sensor": "S2A", "platform": "S2A", "scl": 9, "n": {"chla": 1, "secchi": 1, "tss": 0, "turbidity": 0},
             "status": "ok", "chip": f"aqchip_{mid}", "req": f"aqreq_{mid}"}
        r.update(kw)
        put(lat, lon, lake)
        aq.append(r)
        return r

    a = {}
    a["in"] = A("in", "2019-08-01")
    a["lo"] = A("lo", "2015-06-23")                       # first day of the window (inclusive)
    a["hi"] = A("hi", "2023-12-31")                       # last day of the window (inclusive)
    A("before", "2015-06-22")
    A("after", "2024-01-01")
    A("train_lake", "2019-08-10", lake=lake_r)
    a["nonlake"] = A("nonlake", "2019-08-15", where=tnl, lake=None)
    # a test-role non-lake point within 1 km of a train-role lake (rule a), and a test-lake point outside the
    # polygon whose own 200-km block is train-role (rule b): both buffer-excluded, so in neither cell
    A("buffer_near_other_role_lake", "2019-08-20", where=(tnl[0] + 0.01, tnl[1] + 0.03), lake=near_r)
    A("buffer_outside_polygon", "2019-08-25", lake=lake_t_outside)
    A("image_qc_fail", "2019-09-05", scl=2)
    m1 = A("merge_member", "2019-09-10", scl=6, n={"chla": 1, "secchi": 0, "tss": 3, "turbidity": 0})
    a["merge_rep"] = A("merge_rep", "2019-09-10", where=(m1["lat"] + 10 * M, m1["lon"]), scl=9)
    a["c1_i"] = A("c1_rule_i", "2019-09-20")
    a["c1_ii"] = A("c1_rule_ii", "2019-10-01")
    cm = A("c1_member", "2019-10-10", scl=5)
    a["c1_rep"] = A("c1_member_rep", "2019-10-10", where=(cm["lat"] + 8 * M, cm["lon"]), scl=9)
    a["o2_fit"] = A("o2_fit", "2019-10-20")
    a["o2_date"] = A("o2_other_date", "2019-10-30")
    a["o2_far"] = A("o2_far", "2019-11-30")
    a["o2_inner"] = A("o2_inner", "2019-11-10", where=inn)
    a["o2_val"] = A("o2_val_role", "2019-11-20", where=val)
    om = A("o2_member", "2019-12-15", scl=6)              # merged with the row 18 m north (the representative);
    a["o2_member_rep"] = A("o2_member_rep", "2019-12-15", where=(om["lat"] + 18 * M, om["lon"]), scl=9)
    # a fit row 90 m south of the member is 108 m from the representative: it leaves only under the strict reading
    a["y2022"] = A("y2022", "2022-07-01")
    a["wqp_pref"] = A("wqp_pref", "2020-05-01")
    a["g_lab"] = A("gloria_labelled", "2019-12-20")         # a labelled GLORIA pretraining sample 60 m away
    a["g_unlab"] = A("gloria_unlabelled", "2019-12-25")     # unlabelled sample 60 m away; a labelled one, next day
    a["g_flag"] = A("gloria_flagged", "2019-12-30")         # labelled but any_qc_flag
    a["g_inner"] = A("gloria_inner_block", "2020-01-05", where=(inn[0] + 0.01, inn[1] + 0.01))
    a["g_test"] = A("gloria_test_role", "2020-01-15")       # the GLORIA sample lies in a test-role lake
    A("platform_mismatch", "2020-05-10", sensor="S2B")
    A("no_ok_chip", "2019-12-05", status="error")

    def W(name, date, where=None, lake=lake_t, sites=("WQP-A1",), jrc=True, mts=((9, True, True, "ok"),), set_=HIST,
          targets=("chla", "secchi")):
        lat, lon = where if where is not None else next(slots)
        put(lat, lon, lake)
        r = {"name": name, "lat": lat, "lon": lon, "date": pd.Timestamp(date), "sites": sites, "jrc": jrc, "mts": mts,
             "set": set_, "pk": f"{lat:.6f}_{lon:.6f}", "targets": targets}
        wq.append(r)
        return r

    w = {}
    w["two_chips"] = W("two_chips", "2020-06-01", mts=((5, True, True, "ok"), (9, True, True, "ok")))
    W("no_jrc_water", "2020-06-10", jrc=False)
    W("not_same_day", "2020-06-20", mts=((9, False, True, "ok"),))
    w["pref"] = W("pref", "2020-05-01", where=(a["wqp_pref"]["lat"] + 30 * M, a["wqp_pref"]["lon"]), targets=("tss",))
    w["c1_site"] = W("c1_second_site", "2020-07-01", sites=("WQP-A1", "WQP-Z9"))
    W("chosen_chip_not_ok", "2020-07-10", mts=((9, True, True, "error"), (5, True, True, "ok")))
    w["nonlake"] = W("nonlake", "2020-07-20", where=(tnl[0] + 0.02, tnl[1] + 0.02), lake=None)
    if national_row:
        W("from_another_set", "2019-12-01", set_="s2_wqp_matchups")
    e.lakes = fake_lakes(reg)
    monkeypatch.setattr(L, "lakes_readonly", e.lakes)

    # ---- AquaCorr tables and chip store (label columns present, never to be read)
    ag = proc / "aquacorr_global"
    ag.mkdir(parents=True)
    req = pd.DataFrame({
        "matchup_id": np.array([r["mid"] for r in aq], np.int64), "site_id": [r["site"] for r in aq],
        "source": "AquaSat_v1", "lat": [r["lat"] for r in aq], "lon": [r["lon"] for r in aq],
        "date_insitu": pd.Series([r["date"].date() for r in aq], dtype=object),
        "sensor": [r["sensor"] for r in aq], "chip_request_key": [r["req"] for r in aq],
        **{c: [r["n"][t] for r in aq] for t, c in L.AQ_COUNT_COLS.items()},
        "passed_qc": True, "chla_value": 11.0, "tss_value": 2.0, "sdd_value": 1.5, "turbidity_value": 3.0,
        "doc_value": 4.0, "chla_outlier": False, "chla_method_class": "extraction_lab"})
    req.to_parquet(ag / "s2_chip_requests.parquet", index=False)
    pd.DataFrame({"chip_request_key": [r["req"] for r in aq], "item_id": [_item(r["date"]) for r in aq],
                  "source": "x", "match_kind": "designated"}).to_parquet(ag / "s2_chip_plan.parquet", index=False)

    def aq_idx(rs, status):
        return pd.DataFrame({
            "request_key": [r["req"] for r in rs], "status": status, "chip_id": [r["chip"] for r in rs],
            "shard": "s0.npz", "item_id": [_item(r["date"], r["platform"]) for r in rs],
            "platform": [r["platform"] for r in rs],
            "sensing_time_utc": [r["date"].strftime("%Y-%m-%dT17:00:00.000Z") for r in rs],
            "lat": [r["lat"] for r in rs], "lon": [r["lon"] for r in rs], "mgrs_tile": "14TPL",
            "scl_c3_n_water": [r["scl"] for r in rs], "jrc_water_ok": True,
            "offset_suspect": ["double" if r["name"] == "in" else "" for r in rs],   # stale: recomputed to ""
            "scl_c3_cloud_medium": 0.0, "scl_c3_cloud_high": 0.0, "scl_c3_thin_cirrus": 0.0,
            "scl_c3_cloud_shadow": 0.0, "rw3_B02": 0.04, "rw3_B11": 0.01, "rw3_B04": 0.03,
            "qc_refl_p01_min": 0.0, "qc_water_b11_median": 0.01, "scl_chip_cloud_medium": 0.0,
            "scl_chip_cloud_high": 0.0, "scl_chip_thin_cirrus": 0.0})

    ai = proc / "s2_chips" / "aquacorr" / "index"
    ai.mkdir(parents=True)
    early = [r for r in aq if r["name"] in ("no_ok_chip", "merge_member")]
    aq_idx(early, ["ok" if r["name"] == "no_ok_chip" else "error" for r in early]).to_parquet(
        ai / "part-00000.parquet", index=False)                       # superseded by part-00001 (last row wins)
    aq_idx(aq, [r["status"] for r in aq]).to_parquet(ai / "part-00001.parquet", index=False)

    # ---- WQP matchup sets and chip store
    smp, mt, wix = {}, {}, []
    for r in wq:
        s, m_ = smp.setdefault(r["set"], []), mt.setdefault(r["set"], [])
        for site in r["sites"]:
            for tgt in r["targets"]:
                key = f"{site}|{r['date']:%Y-%m-%d}|{tgt}|c|u"
                s.append({"site_id": site, "date": r["date"], "target": tgt, "characteristic": "c", "unit": "u",
                          "value": 7.0, "value_min": 6.0, "value_max": 8.0, "n_results": 2, "n_censored": 0,
                          "detection_limit": np.nan, "censored": False, "lat": r["lat"], "lon": r["lon"],
                          "point_key": r["pk"], "sample_key": key, "jrc_water_ok": r["jrc"]})
                for j, (scl, sameday, ok, status) in enumerate(r["mts"]):
                    rk = f"{r['name']}|req{j}"
                    m_.append({"sample_key": key, "point_key": r["pk"], "date": r["date"], "target": tgt,
                               "item_id": _item(r["date"], "S2B"), "request_key": rk, "win_same_day": sameday,
                               "chip_ok": ok, "jrc_water_ok": True, "offset_suspect": "", "rw3_B02": 0.04,
                               "rw3_B11": 0.01, "scl_c3_n_water": 0.0, "scl_c3_cloud_medium": 1.0,   # never used
                               "scl_c3_n_water_chip": float(scl), "scl_c3_cloud_medium_chip": 0.0,
                               "scl_c3_cloud_high_chip": 0.0, "scl_c3_thin_cirrus_chip": 0.0,
                               "scl_c3_cloud_shadow_chip": 0.0})
        for j, (scl, sameday, ok, status) in enumerate(r["mts"]):
            wix.append({"request_key": f"{r['name']}|req{j}", "status": status, "chip_id": f"wqpchip_{r['name']}_{j}",
                        "shard": "w0.npz", "item_id": _item(r["date"], "S2B"), "platform": "S2B",
                        "sensing_time_utc": r["date"].strftime("%Y-%m-%dT16:30:00Z"), "lat": r["lat"],
                        "lon": r["lon"], "point_key": r["pk"]})
    if variant:                       # a later sample of a point-date, same point_key string, other coordinates
        r = w["two_chips"]
        vlat = r["lat"] + (3e-7 if variant == "benign" else 0.003)
        put(vlat, r["lon"], lake_t if variant == "benign" else lake_r)
        smp[HIST].append({"site_id": "WQP-B2", "date": r["date"], "target": "chla", "characteristic": "c",
                          "unit": "u", "value": 7.0, "value_min": 6.0, "value_max": 8.0, "n_results": 1,
                          "n_censored": 0, "detection_limit": np.nan, "censored": False, "lat": vlat,
                          "lon": r["lon"], "point_key": r["pk"], "sample_key": f"WQP-B2|{r['date']:%Y-%m-%d}|chla|c|u",
                          "jrc_water_ok": True})
    for name in smp:
        d = proc / name
        d.mkdir(parents=True)
        pd.DataFrame(smp[name]).to_parquet(d / "samples.parquet", index=False)
        pd.DataFrame(mt[name]).drop_duplicates(["sample_key", "request_key"]).to_parquet(d / "matchups.parquet",
                                                                                        index=False)
    wi = proc / "s2_chips" / "wqp" / "index"
    wi.mkdir(parents=True)
    pd.DataFrame(wix).to_parquet(wi / "part-00000.parquet", index=False)

    # ---- GLORIA samples next to some Test-S rows
    def G(gid, row, dm, when, lab=True, flag=False, lake=None):
        lat, lon = row["lat"] + dm * M, row["lon"]
        put(lat, lon, lake)
        v = 987.654 if lab else np.nan
        return {"GLORIA_ID": gid, "Latitude": lat, "Longitude": lon, "time_utc": pd.Timestamp(when, tz="UTC"),
                "any_qc_flag": flag, "Chla": v, "TSS": np.nan, "Turbidity": np.nan, "Secchi_depth": np.nan,
                "Site_name": "x", "rrs_S2A_B2": 0.01}

    gl = pd.DataFrame([G("G1", a["g_lab"], 60, "2019-12-20T15:00"), G("G2", a["g_unlab"], 60, "2019-12-25T15:00",
                                                                     lab=False),
                       G("G3", a["g_flag"], 60, "2019-12-30T15:00", flag=True),
                       G("G4", a["g_inner"], 60, "2020-01-05T15:00"), G("G5", a["y2022"], 60, "2022-07-01T15:00"),
                       G("G6", a["g_unlab"], -60, "2019-12-26T15:00"),
                       G("G7", a["g_test"], 60, "2020-01-15T15:00", lake=lake_t)])
    (proc / "gloria").mkdir()
    gl.to_parquet(proc / "gloria" / "gloria_samples.parquet", index=False)

    # ---- dev_v5m: fit / inner / val rows next to some Test-S rows (split columns from the frozen rule)
    dv = [("fit", a["o2_fit"], 50, "2019-10-20"), ("fit_other_date", a["o2_date"], 50, "2019-10-31"),
          ("fit_far", a["o2_far"], 150, "2019-11-30"), ("inner", a["o2_inner"], 50, "2019-11-10"),
          ("val", a["o2_val"], 50, "2019-11-20"), ("train_role_2022", a["y2022"], 50, "2022-07-01"),
          ("fit_near_member", om, -90, "2019-12-15")]
    dev = pd.DataFrame({"row_id": [f"dev{i:02d}" for i in range(len(dv))],
                        "lat": [r["lat"] + dm * M for _, r, dm, _ in dv], "lon": [r["lon"] for _, r, _, _ in dv],
                        "date": pd.to_datetime([d for *_, d in dv])})
    sp = SP.assign(dev.lon.to_numpy(), dev.lat.to_numpy(), dev.date.to_numpy(), lakes=e.lakes(dev.lon, dev.lat),
                   log=lambda *x: None)
    dev = pd.concat([dev, sp[["role", "tblock", "block", "cell", "buffer_excluded", "protected", "waterbody",
                              "in_lake"]]], axis=1)
    fit_m, inner_m = F1.fit_and_inner(dev, "base")
    assert list(fit_m) == [True, True, True, False, False, False, True]
    assert list(inner_m) == [False] * 3 + [True] + [False] * 3
    assert not dev.protected.any()
    dev["chla"], dev["tp"], dev["tp_cens"], dev["tp_dl"], dev["added"] = 9.0, 0.02, False, np.nan, False
    if dev_tamper == "protected":
        dev.loc[0, "protected"] = True
    elif dev_tamper == "role":
        dev.loc[0, "role"] = "val"
    ddir = runs / "orbit" / "cache" / "dev_v5m"
    ddir.mkdir(parents=True)
    dev.to_parquet(ddir / "table.parquet", index=False)
    (ddir / "info.json").write_text(json.dumps({"sha256": {"table.parquet": _sha(ddir / "table.parquet")},
                                                "build_counts": {"m7_c1": {
                                                    "before": {"all": {"n_key_rows": 11399}},
                                                    "matched_and_removed": {"n_matched": 49},
                                                    "removed_by_source": {"aquacorr": 11, "wqp": 38}}}}))
    monkeypatch.setattr(L, "DEV_V5M_TABLE_SHA256", _sha(ddir / "table.parquet"))

    # ---- M7 keys list (synthetic, 4 rows)
    lst = pd.DataFrame([
        {"m2_waterbody": "L101", "s2_sensing_date": "2019-09-21", "source": "aquacorr", "site_id": "NO-SITE",
         "sample_date": "2001-01-01"},                                                  # rule (i) for c1_rule_i
        {"m2_waterbody": "L999", "s2_sensing_date": "2001-01-01", "source": "aquacorr",
         "site_id": a["c1_ii"]["site"], "sample_date": "2019-10-01"},                   # rule (ii) for c1_rule_ii
        {"m2_waterbody": "L999", "s2_sensing_date": "2001-01-01", "source": "aquacorr", "site_id": cm["site"],
         "sample_date": "2019-10-10"},                          # rule (ii) on the NON-representative member only
        {"m2_waterbody": "L999", "s2_sensing_date": "2001-01-01", "source": "wqp", "site_id": "WQP-Z9",
         "sample_date": "2020-07-01"}])                         # rule (ii) on a second site id of a WQP point-date
    for c in M7.COLUMNS:
        lst[c] = lst.get(c, "x")
    m7p = tmp_path / "m7_keys.csv"
    lst[list(M7.COLUMNS)].to_csv(m7p, index=False)
    m7sha = _sha(m7p)
    monkeypatch.setattr(L, "load_m7_list", lambda: M7.load_list(m7p, sha256=m7sha, n_rows=4))
    monkeypatch.setattr(M7, "LIST_PATH", m7p)

    # ---- pins: a synthetic stamped text, the synthetic v1 FREEZE with content pins of two data folders
    names = ("aquacorr_tables", "wqp_matchups")
    frz = tmp_path / "FREEZE_orbit.json"
    frz.write_text(json.dumps({"data_pins": {n: LK.pin(*LK.DATA_PIN_SPECS[n]) for n in names}}))
    doc = tmp_path / "stamped.md"
    doc.write_text("stamped text\n")
    e.pins = {"doc": (doc, _sha(doc)), "freeze": (frz, _sha(frz)), "dev": (ddir / "table.parquet",
                                                                         _sha(ddir / "table.parquet")),
              "m7": (m7p, m7sha), "gloria": (proc / "gloria" / "gloria_samples.parquet",
                                             _sha(proc / "gloria" / "gloria_samples.parquet"))}
    monkeypatch.setattr(L, "pinned_files", lambda: dict(e.pins))
    monkeypatch.setattr(L, "freeze_v1_path", lambda: frz)
    monkeypatch.setattr(L, "FREEZE_PINS", names)
    monkeypatch.setattr(L, "M2S_CANDIDATE", tmp_path / "orbit_S_freeze_candidate.json")
    monkeypatch.setattr(L, "M2S_FREEZE", tmp_path / "FREEZE_orbit_S.json")
    monkeypatch.setattr(L, "canonical_out_dir", lambda: tmp_path / "canonical")

    # ---- the expected lock
    rid = {k: row_id("aquacorr", r["mid"], r["chip"]) for k, r in a.items()}
    wid = {"two_chips": row_id("wqp", f"{w['two_chips']['pk']}|2020-06-01", "wqpchip_two_chips_1"),
           "pref": row_id("wqp", f"{w['pref']['pk']}|2020-05-01", "wqpchip_pref_0"),
           "c1_site": row_id("wqp", f"{w['c1_site']['pk']}|2020-07-01", "wqpchip_c1_second_site_0"),
           "nonlake": row_id("wqp", f"{w['nonlake']['pk']}|2020-07-20", "wqpchip_nonlake_0")}
    e.lake = sorted([rid[k] for k in ("in", "lo", "hi", "merge_rep", "o2_date", "o2_far", "o2_val", "y2022",
                                      "wqp_pref", "g_unlab", "g_flag", "g_inner", "g_test")]
                    + [wid["two_chips"], wid["pref"]])
    e.nonlake = sorted([rid["nonlake"], wid["nonlake"]])
    e.excluded = sorted([rid[k] for k in ("c1_i", "c1_ii", "c1_rep", "o2_fit", "o2_inner", "o2_member_rep", "g_lab")]
                        + [wid["c1_site"]])
    e.rid, e.wid, e.tmp, e.dev_dir, e.proc = rid, wid, tmp_path, ddir, proc
    return e


def run_main(L, e, out_name="out", *extra):
    out = e.tmp / out_name
    assert L.main(["--out-dir", str(out), "--tag", TAG, *extra]) == 0
    return out, json.loads((out / f"orbit_testS_lock_{TAG}.json").read_text())


@pytest.fixture
def reads(monkeypatch):
    """Every parquet read of the test, with the columns it asked for."""
    import pyarrow.parquet as pq

    calls = []
    orig_pd, orig_pq = pd.read_parquet, pq.read_table

    def rp(path, *a, columns=None, **k):
        calls.append((str(path), None if columns is None else list(columns)))
        return orig_pd(path, *a, columns=columns, **k)

    def rt(source, *a, columns=None, **k):
        calls.append((str(source), None if columns is None else list(columns)))
        return orig_pq(source, *a, columns=columns, **k)

    monkeypatch.setattr(pd, "read_parquet", rp)
    monkeypatch.setattr(pq, "read_table", rt)
    return calls


# ------------------------------------------------------------------------------------------------ the lock itself
def test_definition_filters_and_exclusions_give_the_expected_ids(L, tmp_path, monkeypatch):
    e = make_env(tmp_path, monkeypatch, L)
    out, rec = run_main(L, e)
    lake = (out / f"orbit_testS_ids_{TAG}.txt").read_text().splitlines()
    nonlake = (out / f"orbit_testS_nonlake_ids_{TAG}.txt").read_text().splitlines()
    assert lake == e.lake                                 # sorted, exactly the expected rows
    assert nonlake == e.nonlake
    assert not set(e.excluded) & set(lake) and not set(e.excluded) & set(nonlake)
    assert rec["n_ids"] == {"lake": len(e.lake), "nonlake": len(e.nonlake)}
    # window bounds are inclusive; outside, other roles, buffer rows, QC failures and merged members are absent
    assert e.rid["lo"] in lake and e.rid["hi"] in lake
    st = rec["stages"]
    assert st["aquacorr_chip_rows"] == 31 and st["aquacorr_image_qc_pass"] == 29      # no ok chip / QC / platform
    assert st["aquacorr_merge"] == {"n_rows": 29, "n_merged_rows": 26, "equals_data_dedupe": True}
    assert st["in_window"] == {"aquacorr": 24, "wqp": 4}
    assert st["wqp_point_dates_with_same_day_chip"] == 4          # no JRC water / not same day / chosen chip not ok
    assert rec["candidates"]["lake"]["any"]["n_rows"] == len(e.lake) + len(e.excluded)
    assert rec["candidates"]["nonlake"]["any"]["n_rows"] == 2
    # each id file's sha256 is in the record, and the files are read-only
    for k in ("lake", "nonlake"):
        f = out / L.OUT_NAMES[k].format(tag=TAG)
        assert rec["ids_sha256"][k] == _sha(f)
        assert stat.S_IMODE(f.stat().st_mode) == 0o444
    assert rec["candidate_ids_sha256"]["lake"] == hashlib.sha256(
        "".join(f"{i}\n" for i in sorted(e.lake + e.excluded)).encode()).hexdigest()
    assert rec["excluded_ids_sha256"]["any"]["lake"] == hashlib.sha256(
        "".join(f"{i}\n" for i in e.excluded).encode()).hexdigest()


def test_c1_removal_counts_each_rule_and_the_strictest_reading(L, tmp_path, monkeypatch):
    e = make_env(tmp_path, monkeypatch, L)
    _, rec = run_main(L, e)
    x = rec["excluded_rows"]
    assert x["c1_m7"]["lake"] == {"n_rows": 4, "by_source": {"aquacorr": 3, "wqp": 1}}
    assert x["c1_m7_rule_i"]["lake"]["n_rows"] == 1                 # water body + sensing date within 1 day
    assert x["c1_m7_rule_ii"]["lake"]["n_rows"] == 3                # site id + sample date
    assert x["c1_m7_both"]["lake"]["n_rows"] == 0
    # the merged row whose NON-representative member matches, and the WQP point-date whose second site id
    # matches, leave only under the strictest reading; the representative-keys count shows the difference
    assert x["c1_m7_representative_keys_only"]["lake"]["n_rows"] == 2
    assert x["c1_m7"]["nonlake"]["n_rows"] == 0
    assert rec["c1"]["sha256"] == M7.LIST_SHA256 and rec["c1"]["rule"] == M7.RULE


def test_o2_cross_role_exclusion_is_fit_or_inner_within_100m_on_the_same_date(L, tmp_path, monkeypatch):
    e = make_env(tmp_path, monkeypatch, L)
    out, rec = run_main(L, e)
    lake = set((out / f"orbit_testS_ids_{TAG}.txt").read_text().splitlines())
    assert e.rid["o2_fit"] not in lake and e.rid["o2_inner"] not in lake        # fit row / inner row, 50 m, same day
    assert e.rid["o2_date"] in lake                                            # fit row 50 m away, next day
    assert e.rid["o2_far"] in lake                                             # fit row 150 m away, same day
    assert e.rid["o2_val"] in lake                                             # val-role row: neither fit nor inner
    assert e.rid["y2022"] in lake                         # train role but a 2022 date: not in the 'base' fit cell
    assert e.rid["o2_member_rep"] not in lake             # its merged member lies 90 m from a fit row
    x = rec["excluded_rows"]["o2_fit_or_inner_within_100m_same_date"]
    assert x["lake"] == {"n_rows": 3, "by_source": {"aquacorr": 3, "wqp": 0}}
    assert rec["excluded_rows"]["o2_representative_point_only"]["lake"]["n_rows"] == 2
    assert rec["o2"]["n_fit_rows"] == 4 and rec["o2"]["n_inner_rows"] == 1 and rec["o2"]["fit_scheme"] == "base"
    assert rec["excluded_rows"]["any"]["lake"]["n_rows"] == len(e.excluded)


def test_counts_merge_members_wqp_preference_flag_and_two_chip_choice(L, tmp_path, monkeypatch):
    e = make_env(tmp_path, monkeypatch, L)
    _, rec = run_main(L, e)
    c = rec["counts"]["lake"]
    assert c["any"]["n_rows"] == len(e.lake) and c["any"]["n_waterbodies"] == 1
    assert c["by_source"]["aquacorr"]["n_rows"] == 13 and c["by_source"]["wqp"]["n_rows"] == 2
    t = c["aquacorr_by_target_count_columns"]
    assert t["tss"]["n_rows"] == 1                  # only via the merged member's tss_n_same_day
    assert t["chla"]["n_rows"] == 13 and t["turbidity"]["n_rows"] == 0
    assert c["aquacorr_wqp_preference_possible"] == 1             # flagged, not excluded
    assert e.rid["wqp_pref"] in (e.tmp / "out" / f"orbit_testS_ids_{TAG}.txt").read_text()
    assert c["small_lake_lt1km2"]["n_rows"] == len(e.lake)
    assert c["years"]["2015"] == 1 and c["years"]["2023"] == 1
    assert e.wid["two_chips"] in e.lake           # the chip with the most centre water pixels (ids computed above)


def test_only_key_columns_are_ever_requested(L, tmp_path, monkeypatch, reads):
    e = make_env(tmp_path, monkeypatch, L)
    reads.clear()                                         # reads made while building the synthetic world
    _, rec = run_main(L, e)
    assert reads, "the lock read no table"
    presence = {"GLORIA_ID", *L.GLORIA_TARGET_COLS}
    n_presence = 0
    for path, cols in reads:
        assert cols is not None and len(cols) > 0, f"whole-table read of {path}"
        if path.endswith("gloria_samples.parquet") and set(cols) == presence:
            n_presence += 1                     # the documented label-presence indicator, and nothing else
            continue
        assert not [c for c in cols if L.label_like(c)], (path, cols)
        assert not set(cols) & set(LABEL_COLUMNS_IN_FILES), (path, cols)
        assert set(cols) <= L.KEY_COLUMNS, (path, sorted(set(cols) - L.KEY_COLUMNS))
    assert n_presence == 1
    smp_reads = [cols for path, cols in reads if path.endswith(f"{HIST}/samples.parquet")]
    assert smp_reads and all("target" in c and "value" not in c for c in smp_reads)   # the NAME, never the value
    # the files read do hold label columns, so a whole-table read would have brought labels in
    import pyarrow.parquet as pq

    assert {"chla_value", "sdd_value"} <= set(pq.read_schema(e.proc / "aquacorr_global" / "s2_chip_requests.parquet")
                                             .names)
    assert {"value", "detection_limit"} <= set(pq.read_schema(e.proc / HIST / "samples.parquet").names)
    assert {"chla", "tp"} <= set(pq.read_schema(e.dev_dir / "table.parquet").names)
    assert rec["keys_only"] is True and rec["label_values_read"] == L.LABEL_VALUES_READ
    assert "presence indicator only" in rec["label_values_read"] and "no label value is kept or output" in rec[
        "label_values_read"]
    for name, cols in rec["columns_read"].items():
        assert not [c for c in cols if L.label_like(c)], name


def test_output_is_deterministic(L, tmp_path, monkeypatch):
    e = make_env(tmp_path, monkeypatch, L)
    o1, r1 = run_main(L, e, "out1")
    o2, r2 = run_main(L, e, "out2")
    for k in ("lake", "nonlake"):
        n = L.OUT_NAMES[k].format(tag=TAG)
        assert (o1 / n).read_bytes() == (o2 / n).read_bytes()
        lines = (o1 / n).read_text().splitlines()
        assert lines == sorted(lines) and len(lines) == len(set(lines))
        assert all(len(x) == 16 and int(x, 16) >= 0 for x in lines)
    for r in (r1, r2):
        r.pop("created")
        r.pop("ids_files")
    assert r1 == r2


def test_registration_only_with_the_flag_and_only_once(L, tmp_path, monkeypatch):
    e = make_env(tmp_path, monkeypatch, L)
    rows = []
    monkeypatch.setattr(L, "_log_result", lambda **k: rows.append(k) or {"id": "row1", **k})
    run_main(L, e, "plain")
    assert rows == []                                     # no --register: no registry row
    with pytest.raises(SystemExit, match="outside"):      # the row always names the canonical files
        L.main(["--out-dir", str(tmp_path / "elsewhere"), "--tag", TAG, "--register"])
    assert L.main(["--tag", TAG, "--register"]) == 0      # canonical_out_dir() is a temporary folder here
    assert len(rows) == 1
    r = rows[0]
    assert (r["workstream"], r["experiment"], r["metric"]) == ("M2-orbit", "orbit_round3/testS_lock", "n_rows_locked")
    assert r["value"] == float(len(e.lake)) and r["n"] == len(e.lake)
    canon = tmp_path / "canonical"
    assert r["extra"]["ids_sha256"]["lake"] == _sha(canon / f"orbit_testS_ids_{TAG}.txt")
    assert r["extra"]["lock_sha256"] == _sha(canon / f"orbit_testS_lock_{TAG}.json")
    monkeypatch.setattr(L, "read_registry", lambda *a, **k: [{"id": "row1", "experiment": L.EXPERIMENT}])
    with pytest.raises(SystemExit, match="registered once"):
        L.main(["--tag", "20261210", "--register"])
    assert len(rows) == 1


# ------------------------------------------------------------------------------------------------ refusals
def _no_table_read(L, monkeypatch):
    def never(*a, **k):
        raise AssertionError("a table was read before the refusal")
    monkeypatch.setattr(L, "read_keys", never)


@pytest.mark.parametrize("which", ["doc", "freeze", "dev", "m7", "gloria"])
def test_refused_before_any_read_when_a_pinned_file_differs(L, tmp_path, monkeypatch, which):
    e = make_env(tmp_path, monkeypatch, L)
    p, sha = e.pins[which]
    e.pins[which] = (p, sha[:-1] + ("0" if sha[-1] != "0" else "1"))
    _no_table_read(L, monkeypatch)
    with pytest.raises(SystemExit, match="pinned inputs differ"):
        L.main(["--out-dir", str(tmp_path / "out"), "--tag", TAG])
    assert not (tmp_path / "out").exists()


def test_refused_before_any_read_when_a_freeze_content_pin_differs(L, tmp_path, monkeypatch):
    e = make_env(tmp_path, monkeypatch, L)
    plan = e.proc / "aquacorr_global" / "s2_chip_plan.parquet"
    df = pd.read_parquet(plan)
    df.loc[0, "match_kind"] = "alternate_tile"            # a changed input table
    df.to_parquet(plan, index=False)
    _no_table_read(L, monkeypatch)
    with pytest.raises(SystemExit, match="aquacorr_tables: content differs"):
        L.main(["--out-dir", str(tmp_path / "out"), "--tag", TAG])
    with pytest.raises(L.LockError, match="no FREEZE data pin"):
        L.verify_freeze_pins(names=())


def test_refused_when_the_m7_list_differs(L, tmp_path, monkeypatch):
    e = make_env(tmp_path, monkeypatch, L)
    p = e.pins["m7"][0]
    monkeypatch.setattr(L, "load_m7_list", lambda: M7.load_list(p, sha256="0" * 64, n_rows=4))
    with pytest.raises(SystemExit, match="differs from the ruled"):
        L.main(["--out-dir", str(tmp_path / "out"), "--tag", TAG])


def test_refusals_without_any_input_table(L, tmp_path, monkeypatch):
    e = make_env(tmp_path, monkeypatch, L)
    _no_table_read(L, monkeypatch)
    out = tmp_path / "out"
    out.mkdir()
    (out / f"orbit_testS_lock_{TAG}.json").write_text("{}")
    with pytest.raises(SystemExit, match="refusing to overwrite an existing lock"):
        L.main(["--out-dir", str(out), "--tag", TAG])
    L.M2S_CANDIDATE.write_text("{}")
    with pytest.raises(SystemExit, match="before the M2S freeze candidate"):
        L.main(["--out-dir", str(tmp_path / "out2"), "--tag", TAG])
    L.M2S_CANDIDATE.unlink()
    monkeypatch.setattr(L, "read_registry", lambda *a, **k: [{"id": "z", "experiment": "orbit_TEST_S_dev_v5m"}])
    with pytest.raises(SystemExit, match="rows of the M2S look"):
        L.main(["--out-dir", str(tmp_path / "out3"), "--tag", TAG])
    with pytest.raises(SystemExit, match="not a date"):
        L.main(["--out-dir", str(tmp_path / "out4"), "--tag", "2026-12-09"])
    assert not any((tmp_path / f"out{i}").exists() for i in (2, 3, 4))
    assert e.lake                                            # the world itself was fine


def test_pins_only_reads_no_table(L, tmp_path, monkeypatch, capsys):
    make_env(tmp_path, monkeypatch, L)
    _no_table_read(L, monkeypatch)
    assert L.main(["--pins-only", "--out-dir", str(tmp_path / "out"), "--tag", TAG]) == 0
    got = json.loads(capsys.readouterr().out)
    assert set(got["pins"]["freeze_data_pins"]) == {"aquacorr_tables", "wqp_matchups"}
    assert not (tmp_path / "out").exists()


def test_r9b_refuses_a_test_s_wqp_row_of_another_matchup_set(L, tmp_path, monkeypatch):
    make_env(tmp_path, monkeypatch, L, national_row=True)
    with pytest.raises(SystemExit, match="R-9b"):
        L.main(["--out-dir", str(tmp_path / "out"), "--tag", TAG])
    assert not (tmp_path / "out").exists()


def test_wqp_sample_coordinate_variants_must_agree_on_the_cell(L, tmp_path, monkeypatch):
    e = make_env(tmp_path / "benign", monkeypatch, L, variant="benign")
    out, rec = run_main(L, e)
    assert rec["stages"]["wqp_coordinates"]["n_point_dates_with_coordinate_variants"] == 1
    assert rec["stages"]["wqp_coordinates"]["n_cell_disagreements"] == 0
    assert (out / f"orbit_testS_ids_{TAG}.txt").read_text().splitlines() == e.lake
    e2 = make_env(tmp_path / "conflict", monkeypatch, L, variant="conflict")
    with pytest.raises(SystemExit, match="another Test-S cell"):
        L.main(["--out-dir", str(e2.tmp / "out"), "--tag", TAG])
    assert not (e2.tmp / "out").exists()


@pytest.mark.parametrize("tamper,msg", [("protected", "holds protected rows"),
                                        ("role", "split column 'role' differs")])
def test_dev_v5m_reference_is_checked(L, tmp_path, monkeypatch, tamper, msg):
    make_env(tmp_path, monkeypatch, L, dev_tamper=tamper)
    with pytest.raises(SystemExit, match=msg):
        L.main(["--out-dir", str(tmp_path / "out"), "--tag", TAG])
    assert not (tmp_path / "out").exists()


# ------------------------------------------------------------------------------------------------ units
def test_reader_refuses_label_columns_and_whole_table_reads(L, tmp_path):
    f = tmp_path / "t.parquet"
    pd.DataFrame({"matchup_id": [1], "chla_value": [3.0], "value": [1.0]}).to_parquet(f, index=False)
    assert list(L.read_keys(f, ["matchup_id"]).columns) == ["matchup_id"]
    for cols in (["matchup_id", "chla_value"], ["value"], [], ["some_new_column"]):
        with pytest.raises(L.LockError):
            L.read_keys(f, cols)


def test_key_columns_are_not_label_like_and_label_columns_are(L):
    assert not [c for c in L.KEY_COLUMNS if L.label_like(c)]
    for c in (*LABEL_COLUMNS_IN_FILES, "acdom440_value", "toc_value", "chla_std_same_day", "chla_selection",
              "chla_srcflag", "chla_recommended", "point_chla", "cmp:mdn_b", "v2@unit0", "q|v1|0.5", "chla_unit",
              "sample_depth_m", "surface", "drop_reason", "n_results_all", "ssc", "acdom440", "turbidity_all_units",
              "turbidity_fnu_v1", "tn", "y", "y_dl", "pred_chla"):
        assert L.label_like(c), c
    assert set(L.AQ_COUNT_COLS.values()) <= L.KEY_COLUMNS          # counts, as the stamped Test-L lock
    assert "target" in L.KEY_COLUMNS and not L.label_like("target")    # the WQP sample target NAME
    assert all(L.label_like(c) for c in L.GLORIA_TARGET_COLS) and not set(L.GLORIA_TARGET_COLS) & L.KEY_COLUMNS


def test_row_id_rule_is_the_frozen_loader_rule(L):
    src = inspect.getsource(D.build_table)
    assert 'hashlib.sha1(f"{s}|{i}|{c}".encode()).hexdigest()[:16]' in src
    assert "zip(df.source, df.row_src_id, df.chip_id)" in src
    assert L.row_ids(["wqp", "aquacorr"], ["40.1_-90.2|2020-01-02", "77"], ["c1", "c2"]) == [
        row_id("wqp", "40.1_-90.2|2020-01-02", "c1"), row_id("aquacorr", "77", "c2")]
    assert "row_src_id\": df.matchup_id.astype(str)" in inspect.getsource(D.aquacorr_rows)
    assert '(df.point_key + "|" + df.date.dt.strftime("%Y-%m-%d"))' in inspect.getsource(D.wqp_rows)


def test_chip_index_equals_the_frozen_index_reader(L, tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "PROCESSED", tmp_path)
    d = tmp_path / "s2_chips" / "aquacorr" / "index"
    d.mkdir(parents=True)
    base = {"shard": "s", "item_id": "i", "platform": "S2A", "sensing_time_utc": "2020-01-01T00:00:00Z",
            "scl_c3_n_water": 9, "jrc_water_ok": True, "offset_suspect": "", "scl_c3_cloud_medium": 0.0,
            "scl_c3_cloud_high": 0.0, "scl_c3_thin_cirrus": 0.0, "scl_c3_cloud_shadow": 0.0, "rw3_B02": 0.1,
            "rw3_B11": 0.01, "qc_refl_p01_min": 0.0, "qc_water_b11_median": 0.01, "scl_chip_cloud_medium": 0.0,
            "scl_chip_cloud_high": 0.0, "scl_chip_thin_cirrus": 0.0, "extra_col": 1}
    pd.DataFrame([{**base, "request_key": "a", "status": "ok", "chip_id": "ca"},
                  {**base, "request_key": "b", "status": "error", "chip_id": "cb0"}]).to_parquet(
        d / "part-00000.parquet", index=False)
    pd.DataFrame([{**base, "request_key": "a", "status": "error", "chip_id": "ca1"},      # last row wins: dropped
                  {**base, "request_key": "b", "status": "ok", "chip_id": "cb"},
                  {**base, "request_key": "c", "status": "ok", "chip_id": "cc", "qc_refl_p01_min": -0.2},
                  {**base, "request_key": "d", "status": "ok", "chip_id": "cd", "qc_water_b11_median": 0.2}]
                 ).to_parquet(d / "part-00001.parquet", index=False)
    mine = L.chip_index("aquacorr", L.AQ_IDX_COLS).reset_index(drop=True)
    ref = D._index("aquacorr")[list(mine.columns)].reset_index(drop=True)
    pd.testing.assert_frame_equal(mine, ref)
    assert mine.request_key.tolist() == ["b", "c", "d"]
    assert mine.offset_suspect.tolist() == ["", "double", "bright_water"]


def test_merge_equals_data_dedupe_including_ties(L):
    base = {"source": "aquacorr", "site_id": "s", "platform": "S2A", "date": pd.Timestamp("2019-07-01"),
            "chip_id": "c", "n_chla": 0, "n_secchi": 0, "n_tss": 0, "n_turbidity": 0}
    a = pd.DataFrame([
        {**base, "row_src_id": "9", "lat": 45.0, "lon": -93.0, "scl_c3_n_water": 9, "chip_id": "c9"},
        {**base, "row_src_id": "10", "lat": 45.0 + 5 * M, "lon": -93.0, "scl_c3_n_water": 9, "chip_id": "c10",
         "n_tss": 2},                                       # tie on water pixels: "10" < "9" as strings
        {**base, "row_src_id": "11", "lat": 45.0 + 300 * M, "lon": -93.0, "scl_c3_n_water": 5, "chip_id": "c11"},
        {**base, "row_src_id": "12", "lat": 45.0, "lon": -93.0, "scl_c3_n_water": 6, "chip_id": "c12",
         "platform": "S2B"},                                # another platform: never merged
    ])
    reps, members = L.merge_aquacorr(a)
    assert len(members) == 4 and members["_k"].nunique() == 3
    assert sorted(reps.row_src_id) == ["10", "11", "12"]
    assert reps.set_index("row_src_id").loc["10", "n_merged"] == 2
    assert reps.set_index("row_src_id").loc["10", "n_tss"] == 2
    assert L.check_merge(a, reps)["equals_data_dedupe"]
    with pytest.raises(L.LockError, match="differs from data.dedupe"):
        L.check_merge(a, reps.assign(row_src_id=["9", "11", "12"]))


def test_the_script_never_calls_a_value_reading_loader(L):
    tree = ast.parse(SCRIPT.read_text())
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)} | {
        n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    for bad in ("build_table", "aquacorr_rows", "wqp_rows", "load_dev", "load_freeze", "check_rows",
                "require_open_claim", "drop_protected", "read_index_parts", "_index", "load_cache", "claim"):
        assert bad not in names, bad
    assert not [n for n in ast.walk(tree) if isinstance(n, ast.Attribute) and n.attr == "load"
                and isinstance(n.value, ast.Name) and n.value.id == "DM"]
    calls = {n.func.attr: {k.arg for k in n.keywords} for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Attribute) and n.func.attr in ("read_parquet", "read_table", "read_csv")}
    # the key reader, and the GLORIA label-presence read (named columns, filtered to the pretraining candidates)
    assert calls == {"read_parquet": {"columns"}, "read_table": {"columns", "filters"}}
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "gloria_label_presence")
    assert any(isinstance(n, ast.Attribute) and n.attr == "read_table" for n in ast.walk(fn))


def test_script_is_outside_the_frozen_v1_globs_and_inside_the_m2s_hash(L):
    rel = "scripts/data/orbitv2_testS_lock.py"
    from fnmatch import fnmatch

    from sentinel.models.orbit import guard as G1
    assert not any(fnmatch(rel, g) for g in G1.FROZEN_GLOBS)
    assert rel in LK.frozen_files()
    assert "__main__" in SCRIPT.read_text()                 # importing it runs nothing (M2S closure test loads it)


# ------------------------------------------------------------------------------------ lead answers 2026-12-09
def test_gloria_labelled_samples_join_the_o2_reference_and_are_counted_separately(L, tmp_path, monkeypatch):
    e = make_env(tmp_path, monkeypatch, L)
    out, rec = run_main(L, e)
    lake = set((out / f"orbit_testS_ids_{TAG}.txt").read_text().splitlines())
    assert e.rid["g_lab"] not in lake                     # labelled, train role, <= 2021, 60 m, same UTC date
    for k in ("g_unlab", "g_flag", "g_inner", "g_test", "y2022"):
        assert e.rid[k] in lake, k                        # unlabelled / flagged / inner block / test role / 2022
    x = rec["excluded_rows"]
    assert x["o2_gloria_labelled_within_100m_same_date"]["lake"] == {"n_rows": 1, "by_source": {"aquacorr": 1,
                                                                                               "wqp": 0}}
    assert x["o2_fit_or_inner_within_100m_same_date"]["lake"]["n_rows"] == 3        # the dev_v5m count, unchanged
    assert x["o2_dev_v5m_or_gloria"]["lake"]["n_rows"] == 4
    g = rec["o2_gloria"]
    got = (g["n_samples"], g["n_unflagged"], g["n_pretraining_candidates"], g["n_labelled_reference"])
    assert got == (7, 6, 3, 2)
    assert g["sha256"] == L.GLORIA_SHA256 and g["file"] == f"PROCESSED:{L.GLORIA_REL}"
    assert rec["excluded_ids_sha256"]["o2_gloria"]["lake"] == hashlib.sha256(
        f"{e.rid['g_lab']}\n".encode()).hexdigest()
    text = "".join(p.read_text() for p in out.iterdir())
    assert "987.654" not in text and "987.65" not in text   # no GLORIA value reaches an output
    assert any(k.endswith(L.GLORIA_REL) for k in rec["inputs_sha256"])


def test_gloria_label_presence_returns_booleans_only(L, tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    f = tmp_path / "g.parquet"
    pq.write_table(pa.table({"GLORIA_ID": ["a", "b", "c", "d"],
                             "Chla": pa.array([float("nan"), None, 1.0, None], pa.float64()),
                             "TSS": pa.array([None, None, None, 2.0], pa.float64()),
                             "Turbidity": pa.array([None] * 4, pa.float64()),
                             "Secchi_depth": pa.array([float("nan")] * 4, pa.float64())}), f)
    got = L.gloria_label_presence(f, ["a", "b", "c", "d", "zz"])
    assert list(got.columns) == ["GLORIA_ID", "labelled"] and got["labelled"].dtype == bool
    assert dict(zip(got.GLORIA_ID, got.labelled)) == {"a": False, "b": False, "c": True, "d": True}
    assert L.gloria_label_presence(f, []).empty


def test_wqp_per_target_counts_come_from_the_target_name(L, tmp_path, monkeypatch):
    e = make_env(tmp_path, monkeypatch, L)
    _, rec = run_main(L, e)
    c = rec["counts"]["lake"]
    w = {t: v["n_rows"] for t, v in c["wqp_by_target_sample_names"].items()}
    assert w == {"chla": 1, "secchi": 1, "tss": 1, "turbidity": 0}          # two_chips: chla+secchi; pref: tss
    u = {t: v["n_rows"] for t, v in c["by_target_upper_bound"].items()}
    assert u == {"chla": 14, "secchi": 14, "tss": 2, "turbidity": 0}
    assert c["wqp_by_target_sample_names"]["chla"]["n_waterbodies"] == 1


def test_both_c1_counts_are_reported_with_the_reasons(L, tmp_path, monkeypatch):
    e = make_env(tmp_path, monkeypatch, L)
    _, rec = run_main(L, e)
    cmp_ = rec["c1"]["comparison_with_dev_v5m"]
    assert cmp_["dev_v5m_build_counts_m7_c1"] == {"n_key_rows_before": 11399, "n_matched": 49,
                                                  "removed_by_source": {"aquacorr": 11, "wqp": 38}}
    assert cmp_["lock"]["lake"] == {"n_candidate_rows": len(e.lake) + len(e.excluded), "n_matched_strict": 4,
                                    "n_matched_representative_keys": 2}
    assert len(cmp_["why_they_differ"]) == 4 and "20 m merge" in cmp_["why_they_differ"][0]
