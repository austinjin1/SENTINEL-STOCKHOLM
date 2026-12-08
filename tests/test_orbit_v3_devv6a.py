# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""dev_v6a builder (sentinel/models/orbit_v3/devv6a.py): synthetic data only; nothing on disk is read except code."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sentinel.models.orbit import data as D  # noqa: E402
from sentinel.models.orbit import features as F1  # noqa: E402
from sentinel.models.orbit_v3 import devv6a as V  # noqa: E402

LAT0, LON0 = 44.0, -93.0
M_PER_DEG = 111_195.0


def _off(lat, dx_m=0.0, dy_m=0.0):
    return lat + dy_m / M_PER_DEG, LON0 + dx_m / (M_PER_DEG * np.cos(np.radians(lat)))


# ------------------------------------------------------------------------------------------------ history index

def test_history_index_matches_brute_force():
    rng = np.random.default_rng(7)
    n = 900
    days = pd.Timestamp("2016-01-01") + pd.to_timedelta(rng.integers(0, 400, n), unit="D")
    mem = pd.DataFrame({"matchup_id": rng.permutation(np.arange(10_000, 10_000 + n)).astype(np.int64),
                        "waterbody": rng.choice(["L1", "L2", "P3|4"], n), "role": rng.choice(["train", "val"], n),
                        "date": days})
    tg = mem.sample(150, random_state=1)[["waterbody", "role", "date", "matchup_id"]].rename(
        columns={"matchup_id": "own"}).reset_index(drop=True)
    extra = pd.DataFrame({"waterbody": ["L1", "L2", "nolake"], "role": ["train", "val", "train"],
                          "date": pd.to_datetime(["2016-03-01", "2016-06-01", "2016-06-01"]), "own": [-1, -1, -1]})
    tg = pd.concat([tg, extra], ignore_index=True)
    tg["t"] = np.arange(len(tg))
    fast = V.history_index(tg, mem).sort_values(["t", "slot"]).reset_index(drop=True)
    slow = V.history_brute(tg, mem).sort_values(["t", "slot"]).reset_index(drop=True)
    assert len(fast) == len(slow) > 0
    for c in ("t", "member", "slot", "dt_days"):
        assert (fast[c].to_numpy(np.int64) == slow[c].to_numpy(np.int64)).all(), c
    assert fast.groupby("t").size().max() <= V.H_NEAR + V.H_FAR
    assert (fast.dt_days.abs() >= V.H_MIN_DT).all()
    own = tg.set_index("t").own
    assert not (fast.member.to_numpy() == own.loc[fast.t].to_numpy()).any()


def test_history_same_role_and_waterbody_only():
    mem = pd.DataFrame({"matchup_id": [1, 2, 3, 4], "waterbody": ["L1", "L1", "L2", "L1"],
                        "role": ["train", "val", "train", "train"],
                        "date": pd.to_datetime(["2016-01-10", "2016-01-10", "2016-01-10", "2016-01-02"])})
    tg = pd.DataFrame({"t": [0], "waterbody": ["L1"], "role": ["train"], "date": [pd.Timestamp("2016-01-01")],
                       "own": [-1]})
    h = V.history_index(tg, mem)
    assert sorted(h.member) == [1]            # 4 is 1 day away (< 3), 2 is val, 3 is another water body


# ----------------------------------------------------------------------------------------------------- view A

def test_view_a_join_order_and_ties():
    la, lo = _off(LAT0)
    lac, loc_ = _off(LAT0, dy_m=-20_000)                     # rows c, d and their candidates lie 20 km south
    la50, lo50 = _off(lac, dx_m=50)
    la80, lo80 = _off(lac, dx_m=80)
    la300, lo300 = _off(lac, dx_m=300)
    dev = pd.DataFrame({"row_id": ["a", "b", "c", "d"], "source": ["aquacorr", "wqp", "wqp", "wqp"],
                        "row_src_id": ["11", "x", "y", "z"], "site_norm": ["S1", "S2", "S9", "S8"],
                        "lat": [la, la, lac, lac], "lon": [lo, lo, loc_, loc_], "dkey": ["20200101"] * 4,
                        "platform": ["S2A", "S2B", "S2A", "S2A"]})
    dev.loc[3, "dkey"] = "20200102"
    cand = pd.DataFrame({"matchup_id": [12, 11, 21, 20, 31, 30, 40],
                         "site_norm": ["S1", "S1", "S2", "S2", "Q1", "Q2", "Q3"],
                         "lat": [la, la, la, la, la50, la50, la300], "lon": [lo, lo, lo, lo, lo50, lo50, lo300],
                         "dkey": ["20200101"] * 6 + ["20200102"],
                         "sensor": ["S2A", "S2A", "S2B", "S2A", "S2A", "S2A", "S2A"]})
    cand = pd.concat([cand, pd.DataFrame({"matchup_id": [29], "site_norm": ["Q4"], "lat": [la80], "lon": [lo80],
                                          "dkey": ["20200101"], "sensor": ["S2A"]})], ignore_index=True)
    va = V.view_a_join(dev, cand).set_index("row_id")
    assert va.loc["a", "matchup_id"] == 11 and va.loc["a", "join"] == "own_matchup"
    assert va.loc["b", "matchup_id"] == 21 and va.loc["b", "join"] == "site_date"     # same platform beats lower id
    assert va.loc["c", "matchup_id"] == 30 and va.loc["c", "join"] == "within_100m"   # 50 m tie -> lower id; 80 m loses
    assert "d" not in va.index                                                       # 300 m away: no view A


# ----------------------------------------------------------------------------------------------------- select

def _keys_table():
    rows = []
    mid = 1000
    for i, (role, date, sensor, src) in enumerate([
            ("train", "2018-07-01", "L8", "AquaSat_v1"),       # 0 fit or inner
            ("train", "2018-07-02", "S2A", "ChemLotUS"),       # 1 S2 with a Test-S scene key
            ("train", "2018-07-03", "L7", "AquaMatch"),        # 2 Landsat within 160 km of a Test-S point that day
            ("test", "2018-07-04", "L8", "AquaSat_v1"),        # 3 protected
            ("val", "2024-07-04", "L8", "AquaSat_v1"),         # 4 protected (2024)
            ("val", "2022-07-05", "L9", "AquaSat_v1"),         # 5 sel
            ("train", "2022-07-06", "L8", "AquaSat_v1"),       # 6 train x val years: member only
            ("train", "2018-07-07", "L5", "GLORIA"),           # 7 GLORIA
            ("train", "2018-07-08", "L8", "AquaSat_v1"),       # 8 same date within 100 m of a dev row
            ("train", "2018-07-09", "L8", "AquaSat_v1"),       # 9 same date within 100 m of a test-role WQP station
    ]):
        la, lo = _off(LAT0, dy_m=10_000 * i)
        rows.append({"matchup_id": mid + i, "site_id": f"AQSAT_S{i}", "site_norm": f"S{i}", "lat": la, "lon": lo,
                     "date": pd.Timestamp(date), "sensor": sensor, "passed_qc": True, "region": "US_conus",
                     "source": src, "mgrs_tile": "15TVL" if sensor.startswith("S2") else None,
                     "waterbody": f"L{i}", "in_lake": True, "block": f"B{i}", "role": role,
                     "buffer_excluded": False, "chla_n_same_day": 1, "sdd_n_same_day": 0, "tss_n_same_day": 0,
                     "turbidity_n_same_day": 0})
    x = pd.DataFrame(rows)
    x["dkey"] = V.dkey_of(x.date)
    x["tblock"] = V.SP.time_block(x.date.to_numpy())
    x["cell"] = x.role + "x" + x.tblock
    x["protected"] = (x.role == "test") | x.tblock.isin(["test", "test_b"])
    return x


def test_select_exclusions_and_cells():
    x = _keys_table()
    ts_keys = {"15TVL|20180702"}
    la2, lo2 = _off(x.lat[2], dy_m=150_000)
    ts_pts = pd.DataFrame({"lat": [la2], "lon": [lo2], "dkey": ["20180703"]})
    dev = pd.DataFrame({"lat": [x.lat[8]], "lon": [x.lon[8] + 0.0005], "dkey": ["20180708"]})
    test_ref = pd.DataFrame({"lat": [x.lat[9] + 0.0004], "lon": [x.lon[9]], "dkey": ["20180709"]})
    sonde = pd.DataFrame({"lat": [0.0], "lon": [0.0]})
    out, c = V.select(x, dev, ts_keys, ts_pts, test_ref, {"S2|20180703"}, set(), sonde)
    pool = out.pool.to_numpy()
    assert pool.tolist() == [True, False, False, False, False, True, True, False, True, False]
    inner0 = bool(F1.inner_block(["B0"])[0])
    assert out.rowcell[0] == ("inner" if inner0 else "fit")
    assert out.rowcell[5] == "sel" and out.rowcell[6] == "" and out.rowcell[8] == ""     # 8: dev duplicate
    assert out.dup_dev[8] and out.pool[8]                                               # stays a member
    assert c["excluded_testS_scene_key_s2"] == 1 and c["excluded_testS_scene_160km_landsat"] == 1
    assert c["excluded_cross_role_test_100m_same_date"] == 1 and c["excluded_gloria"] == 1
    assert out.wqp_site_date[2] and not out.wqp_site_date[0]                            # AquaMatch source


def test_select_testl_and_sonde():
    x = _keys_table()
    sonde = pd.DataFrame({"lat": [x.lat[5]], "lon": [x.lon[5] + 0.0003]})
    out, c = V.select(x, x.iloc[:0].assign(dkey=[]), set(), pd.DataFrame(columns=["lat", "lon", "dkey"]),
                      pd.DataFrame(columns=["lat", "lon", "dkey"]), set(), {"1000"}, sonde)
    assert not out.pool[0] and not out.pool[5]
    assert c["excluded_testL_id"] == 1 and c["excluded_reserved_sonde_100m"] == 1


# ----------------------------------------------------------------------------------------------------- labels

def test_aquacorr_label_rules():
    t = pd.DataFrame({"matchup_id": [1, 2, 3, 4, 5, 6],
                      "chla_value": [10.0, 10.0, 10.0, 5000.0, 10.0, 10.0],
                      "chla_n_same_day": [1, 1, 1, 1, 0, 1],
                      "chla_srcflag": [1, 1 | (1 << 8), 2, 1, 1, 1],          # 2: outlier; 3: in vivo
                      "chla_unit": ["ug/L", "ug/L", "ug/L", "ug/L", "ug/L", "mg/L"],
                      "sdd_value": [1.0] * 6, "sdd_n_same_day": [1] * 6, "sdd_srcflag": [0] * 6,
                      "sdd_unit": ["m"] * 6,
                      "tss_value": [np.nan] * 6, "tss_n_same_day": [0] * 6, "tss_srcflag": [0] * 6,
                      "tss_unit": [None] * 6,
                      "turbidity_value": [3.0] * 6, "turbidity_n_same_day": [1] * 6,
                      "turbidity_srcflag": [2] * 6, "turbidity_unit": ["NTU_or_FNU_unspecified"] * 6})
    lab, audit, flags = V.aquacorr_label_rules(t)
    assert lab.chla.notna().tolist() == [True, False, False, False, False, False]
    assert audit["chla"]["n_outlier"] == 1 and audit["chla"]["n_in_vivo"] == 1
    assert audit["chla"]["n_range_fail"] == 1 and audit["chla"]["n_unit_fail"] == 1
    assert lab.turbidity.notna().all()                    # protocol v0.3: AquaCorr unit-unspecified is fit class
    assert lab.secchi.notna().all() and lab.tss.isna().all()
    k = V.k4(flags, [1, 2, 3, 4, 5, 6])
    assert k["chla"]["n_judged"] == 3 and k["chla"]["n_fail"] == 2 and k["chla"]["dropped"]
    assert not k["secchi"]["dropped"] and not k["turbidity"]["dropped"]


def _wqp_rows():
    la, lo = _off(LAT0)
    la2, lo2 = _off(LAT0, dx_m=60)
    base = dict(activity_relative_depth=None, status_class="accepted", time_utc=pd.NaT, censored=False,
                detection_limit=np.nan, activity_start_date=pd.Timestamp("2019-06-01"))
    r = [
        dict(site_id="A", lat=la, lon=lo, characteristic="Chlorophyll a", unit="ug/L", value=12.0, depth_m=0.5,
             result_id="r1"),
        dict(site_id="B", lat=la2, lon=lo2, characteristic="Chlorophyll a", unit="ug/L", value=12.0, depth_m=0.5,
             result_id="r2"),                                                      # duplicate station within 100 m
        dict(site_id="A", lat=la, lon=lo, characteristic="Chlorophyll a", unit="ug/L", value=40.0, depth_m=5.0,
             result_id="r3", activity_start_date=pd.Timestamp("2019-06-02")),    # deep: not surface
        dict(site_id="A", lat=la, lon=lo, characteristic="Depth, Secchi disk depth", unit="cm", value=150.0,
             depth_m=np.nan, result_id="r4"),
        dict(site_id="A", lat=la, lon=lo, characteristic="Turbidity", unit="NTU", value=4.0, depth_m=0.2,
             result_id="r5"),
        dict(site_id="C", lat=la + 1, lon=lo, characteristic="Turbidity", unit="NTU", value=4.0, depth_m=0.2,
             result_id="r6"),
        dict(site_id="C", lat=la + 1, lon=lo, characteristic="Turbidity", unit="FNU", value=5.0, depth_m=0.2,
             result_id="r7"),                                                      # mixed NTU + FNU: excluded
        dict(site_id="C", lat=la + 1, lon=lo, characteristic="Total suspended solids", unit="mg/L", value=9000.0,
             depth_m=0.2, result_id="r8"),                                         # out of range
    ]
    df = pd.DataFrame([{**base, **x} for x in r])
    df.insert(0, "variable", "x")
    return df


def test_wqp_label_rules():
    lab, rep = V.wqp_label_rules(_wqp_rows())
    lab = lab.set_index("site_id")
    assert rep["dedupe"]["n_dropped"] == 1
    assert "B" not in lab.index                                   # its duplicate was merged into A (smaller site_id)
    assert lab.loc["A", "chla"] == 12.0 and len(lab.loc[["A"]]) == 1   # the 5 m result (06-02) gives no label
    assert lab.loc["A", "secchi"] == pytest.approx(1.5)            # cm -> m
    assert lab.loc["A", "turbidity"] == 4.0
    assert "C" not in lab.index                                   # mixed turbidity and out-of-range TSS: nothing left
    assert rep["turbidity_site_date_classes"].get("mixed") == 1


# ----------------------------------------------------------------------------------------------------- audit

def test_audit_refuses_protected_testl_scene_and_outside_pool():
    x = _keys_table()
    out, _ = V.select(x, x.iloc[:0].assign(dkey=[]), {"15TVL|20180702"}, pd.DataFrame(columns=["lat", "lon", "dkey"]),
                      pd.DataFrame(columns=["lat", "lon", "dkey"]), set(), {"1007"}, pd.DataFrame({"lat": [0.0],
                                                                                                   "lon": [0.0]}))
    ok = V.audit_ids({"rows": [1000, 1005]}, out, {"1007"}, {"15TVL|20180702"})
    assert ok["rows"]["n_ids"] == 2
    for bad in ([1003], [1001], [1007], [99]):
        with pytest.raises(RuntimeError):
            V.audit_ids({"rows": bad}, out, {"1007"}, {"15TVL|20180702"})


def test_scene_radius_contains_an_mgrs_tile():
    assert V.SCENE_RADIUS_M > 109_800 * np.sqrt(2) * 1.002       # tile diagonal with a UTM scale margin


def test_protocol_constants_unchanged():
    assert D.VALID["chla"] == (0.05, 3000.0) and D.TURBIDITY_FIT_CLASSES == ("NTU", "unspecified")


def test_o10_counts_identical_and_differing_pairs(tmp_path):
    """O10: identical same-date samples within 100 m are merged by wqp_v2; differing ones are kept and counted,
    including those that straddle two role blocks."""
    rows = _wqp_rows()
    root = tmp_path / "wqp_discrete"
    (root / "variable=chla").mkdir(parents=True)
    keep = rows.drop(columns=["variable"])
    keep.to_parquet(root / "variable=chla" / "data.parquet", index=False)
    st = keep.drop_duplicates("site_id")[["site_id", "lat", "lon"]].assign(role="train", block=["b1", "b2", "b3"])
    out = V.o10_counts(st, ["chla"], root=root)
    # A and B (60 m apart) share the 2019-06-01 chl-a sample 12.0 -> one identical pair, in two blocks
    assert out["sample_pairs_same_date_100m"] == 1 and out["identical_merged"] == 1 and out["differing_kept"] == 0
    keep.loc[keep.result_id == "r2", "value"] = 13.0
    (root / "variable=chla" / "data.parquet").unlink()
    keep.to_parquet(root / "variable=chla" / "data.parquet", index=False)
    out = V.o10_counts(st, ["chla"], root=root)
    assert out["differing_kept"] == 1 and out["differing_straddling_two_role_blocks"] == 1
