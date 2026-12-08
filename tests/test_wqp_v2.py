# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""load_wqp_v2 (lead ruling round 3 part 2, E9): sidecars are never read; same-day duplicate stations are merged;
the pinned v1 loader is untouched. Synthetic tables in a temporary root only."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from sentinel.core import paths  # noqa: E402
from sentinel.data import matchups as M  # noqa: E402
from sentinel.data import wqp_v2 as W  # noqa: E402

DLAT_50M = 50.0 / 111_195.0
DLAT_150M = 150.0 / 111_195.0


def _row(rid, site, lat, lon, date, value, *, char="Chlorophyll a", unit="ug/L", censored=False, dl=np.nan):
    return {"result_id": rid, "site_id": site, "lat": lat, "lon": lon, "activity_start_date": date,
            "characteristic": char, "unit": unit, "value": value, "censored": censored, "detection_limit": dl,
            "depth_m": 0.5, "organization": site.split("-")[0]}


def _root(tmp_path, rows, *, sidecars=True):
    root = tmp_path / "wqp_discrete"
    (root / "variable=chla").mkdir(parents=True)
    pd.DataFrame(rows).to_parquet(root / "variable=chla" / "data.parquet", index=False)
    sites = pd.DataFrame(rows)[["site_id", "lat", "lon"]].drop_duplicates("site_id")
    sites.assign(site_type="Lake").to_parquet(root / "_stations.parquet", index=False)
    if sidecars:
        rej = pd.DataFrame([{"qc_reason": "blank", "variable": "chla", "characteristic": "Chlorophyll a",
                             "value": 999.0, "unit": "ug/L", "censored": False, "detection_limit": np.nan,
                             "site_id": "ORG1-A", "activity_start_date": "2020-07-01", "result_id": "rej-1"}])
        rej.to_parquet(root / "_qc_rejects.parquet", index=False)
        unm = pd.DataFrame([{"unmapped_reason": "ambiguous", "variable": None, "characteristic": "Chlorophyll",
                             "value": 7.0, "unit": "ug/L", "censored": False, "detection_limit": np.nan,
                             "site_id": "ORG1-A", "activity_start_date": "2020-07-02", "result_id": "unm-1"}])
        unm.to_parquet(root / "_unmapped.parquet", index=False)
    return root


def test_sidecars_are_never_read_but_v1_still_reads_them(tmp_path, monkeypatch):
    rows = [_row("r1", "ORG1-A", 45.0, -93.0, "2020-07-01", 5.0)]
    root = _root(tmp_path, rows)
    out = W.load_wqp_v2(root=root)
    assert set(out.results.result_id) == {"r1"}
    assert out.report["sidecars_excluded"] == ["_qc_rejects.parquet", "_unmapped.parquet"]
    assert all("_qc_rejects" not in f and "_unmapped" not in f for f in out.report["files_read"])
    assert out.stations is not None and set(out.stations.site_id) == {"ORG1-A"}
    # the pinned v1 loader is unchanged: it recognises tables by columns and reads both sidecars (review W6)
    monkeypatch.setattr(paths, "PROCESSED", tmp_path)
    res1, _, used1 = M.load_wqp("processed", ["chla"])
    assert {999.0, 7.0} <= set(pd.to_numeric(res1["value"], errors="coerce"))      # the rejected and unmapped rows
    assert {p.name for p in used1} >= {"_qc_rejects.parquet", "_unmapped.parquet"}


def test_same_day_duplicates_within_100_m_are_merged_and_nothing_else_is():
    lat, lon = 45.0, -93.0
    rows = [
        _row("a1", "ORG1-A", lat, lon, "2020-07-01", 5.0),
        _row("b1", "ORG2-B", lat + DLAT_50M, lon, "2020-07-01", 5.0),       # duplicate of a1: dropped
        _row("a2", "ORG1-A", lat, lon, "2020-07-02", 5.0),
        _row("b2", "ORG2-B", lat + DLAT_50M, lon, "2020-07-02", 6.0),       # different value: kept
        _row("a3", "ORG1-A", lat, lon, "2020-07-03", 5.0),
        _row("c3", "ORG3-C", lat + DLAT_150M, lon, "2020-07-03", 5.0),      # 150 m away: kept
        _row("a4", "ORG1-A", lat, lon, "2020-07-04", np.nan, censored=True, dl=1.0),
        _row("b4", "ORG2-B", lat + DLAT_50M, lon, "2020-07-04", np.nan, censored=True, dl=1.0),  # dup censored
        _row("a5", "ORG1-A", lat, lon, "2020-07-05", 1.0),
        _row("b5", "ORG2-B", lat + DLAT_50M, lon, "2020-07-05", 1.0, unit="mg/m3"),  # different unit: kept
        _row("a6", "ORG1-A", lat, lon, "2020-07-06", 2.0),
        _row("b6", "ORG2-B", lat + DLAT_50M, lon, "2020-07-07", 2.0),       # different date: kept
        _row("a7", "ORG1-A", lat, lon, "2020-07-08", 3.0),
        _row("a7b", "ORG1-A", lat, lon, "2020-07-08", 3.0),                 # same-station replicate: not touched
    ]
    res = pd.DataFrame(rows).assign(variable="chla")
    res["date"] = res["activity_start_date"]
    out, rep = W.dedupe_same_day_stations(res)
    assert set(res.result_id) - set(out.result_id) == {"b1", "b4"}
    assert rep["n_dropped"] == 2 and rep["dropped_by_variable"] == {"chla": 2}


def test_a_chain_of_stations_is_one_group_and_the_smallest_site_is_kept():
    lat, lon = 45.0, -93.0
    rows = [_row("z", "ORG9-Z", lat, lon, "2021-08-01", 4.0),
            _row("m", "ORG5-M", lat + DLAT_50M * 1.5, lon, "2021-08-01", 4.0),     # 75 m from Z
            _row("a", "ORG1-A", lat + DLAT_50M * 3.0, lon, "2021-08-01", 4.0)]     # 150 m from Z, 75 m from M
    res = pd.DataFrame(rows).assign(variable="chla", date="2021-08-01")
    out, rep = W.dedupe_same_day_stations(res)
    assert list(out.result_id) == ["a"] and rep["n_groups"] == 1 and rep["n_dropped"] == 2


def test_rows_without_coordinates_are_never_merged():
    rows = [_row("a", "ORG1-A", 45.0, -93.0, "2021-08-01", 4.0),
            _row("b", "ORG2-B", np.nan, np.nan, "2021-08-01", 4.0)]
    res = pd.DataFrame(rows).assign(variable="chla", date="2021-08-01")
    out, rep = W.dedupe_same_day_stations(res)
    assert set(out.result_id) == {"a", "b"} and rep["n_dropped"] == 0


def test_variable_selection_and_unknown_variable(tmp_path):
    root = _root(tmp_path, [_row("r1", "ORG1-A", 45.0, -93.0, "2020-07-01", 5.0)], sidecars=False)
    assert W.available_variables(root) == ["chla"]
    out = W.load_wqp_v2(variables=["chla"], root=root, dedupe=False)
    assert list(out.results.variable) == ["chla"] and out.results["date"].iloc[0] == "2020-07-01"
    assert "dedupe" not in out.report
    with pytest.raises(FileNotFoundError, match="tp"):
        W.load_wqp_v2(variables=["chla", "tp"], root=root)


def test_the_pinned_v1_loader_is_not_modified_by_importing_v2():
    assert M.load_wqp.__module__ == "sentinel.data.matchups"
    src = (REPO / "sentinel" / "data" / "matchups.py").read_bytes()
    assert b"load_wqp_v2" not in src                       # v2 lives only in its own module
    # the pinned v1 file (= the side-table meta's matchups_py_sha256; re-review W-6)
    assert hashlib.sha256(src).hexdigest() == "e8d7ec66a29d2b7df075b1b2c83f26366edc05ea9d47f6e3686192dd23682810"


# ------------------------------------------------------------------ re-review 2026-12-07, W-1 to W-4

def _multi_root(tmp_path):
    """chl-a spread over three partitions plus a turbidity partition and both sidecars (as the real store)."""
    root = tmp_path / "wqp_discrete"
    parts = {"chla": [_row("c1", "ORG1-A", 45.0, -93.0, "2020-07-01", 5.0)],
             "chla_corrected": [_row("c2", "ORG1-A", 45.0, -93.0, "2020-07-02", 6.0,
                                     char="Chlorophyll a, corrected for pheophytin")],
             "chla_uncorrected": [_row("c3", "ORG2-B", 45.1, -93.0, "2020-07-03", 8.0,
                                       char="Chlorophyll a, uncorrected for pheophytin")],
             "turbidity_ntu": [_row("t1", "ORG1-A", 45.0, -93.0, "2020-07-01", 3.0, char="Turbidity", unit="NTU")]}
    for v, rows in parts.items():
        (root / f"variable={v}").mkdir(parents=True)
        pd.DataFrame(rows).to_parquet(root / f"variable={v}" / "data.parquet", index=False)
    pd.DataFrame([{"site_id": "ORG1-A", "lat": 45.0, "lon": -93.0}, {"site_id": "ORG2-B", "lat": 45.1, "lon": -93.0}]
                 ).to_parquet(root / "_stations.parquet", index=False)
    pd.DataFrame([{"qc_reason": "blank", "variable": "chla", "characteristic": "Chlorophyll a", "value": 999.0,
                   "unit": "ug/L", "censored": False, "detection_limit": np.nan, "site_id": "ORG1-A",
                   "activity_start_date": "2020-07-01", "result_id": "rej-1"}]).to_parquet(root / "_qc_rejects.parquet",
                                                                                         index=False)
    pd.DataFrame([{"unmapped_reason": "x", "variable": None, "characteristic": "Chlorophyll", "value": 7.0,
                   "unit": "ug/L", "censored": False, "detection_limit": np.nan, "site_id": "ORG1-A",
                   "activity_start_date": "2020-07-02", "result_id": "unm-1"}]).to_parquet(root / "_unmapped.parquet",
                                                                                          index=False)
    return root


def test_targets_mode_equals_v1_minus_the_sidecars(tmp_path, monkeypatch):
    root = _multi_root(tmp_path)
    v2 = W.load_wqp_v2(["chla"], root=root, dedupe=False)
    assert set(v2.results.result_id) == {"c1", "c2", "c3"} and set(v2.results.target) == {"chla"}
    assert v2.report["partitions_by_target"] == {"chla": ["chla", "chla_corrected", "chla_uncorrected"]}
    monkeypatch.setattr(paths, "PROCESSED", tmp_path)
    res1, _, _ = M.load_wqp("processed", ["chla"])                # v1 keeps no result_id: compare row contents
    key = lambda d: sorted(zip(d.characteristic.astype(str), pd.to_numeric(d.value).round(9)))  # noqa: E731
    sidecar_rows = [("Chlorophyll", 7.0), ("Chlorophyll a", 999.0)]
    v1_rows = key(res1)
    for r in sidecar_rows:
        v1_rows.remove(r)                                          # v1 reads both sidecars; v2 never does
    assert key(v2.results) == v1_rows                              # parity with v1 minus the two sidecars


def test_a_partial_partition_selection_is_refused(tmp_path):
    root = _multi_root(tmp_path)
    with pytest.raises(ValueError, match="partial target selection"):
        W.load_wqp_v2(variables=["chla"], root=root)            # 2 of 3 chl-a partitions missing (W-1)
    out = W.load_wqp_v2(variables=["chla"], root=root, allow_partial=True, dedupe=False)
    assert out.report["partial_targets"] == {"chla": ["chla_corrected", "chla_uncorrected"]}
    W.load_wqp_v2(variables=["chla", "chla_corrected", "chla_uncorrected"], root=root, dedupe=False)


def test_sample_level_dedupe_keeps_daily_medians_and_is_order_independent():
    """W-2: A has {4.0, 10.0} and B (50 m away) has {4.0}. Different samples: nothing merges, whatever the order."""
    lat, lon = 45.0, -93.0
    rows = [_row("a1", "ORG1-A", lat, lon, "2020-07-01", 4.0), _row("a2", "ORG1-A", lat, lon, "2020-07-01", 10.0),
            _row("b1", "ORG0-B", lat + DLAT_50M, lon, "2020-07-01", 4.0),
            # identical samples {2.0, 3.0} at both stations on another day: B's whole sample is dropped
            _row("a3", "ORG1-A", lat, lon, "2020-07-02", 2.0), _row("a4", "ORG1-A", lat, lon, "2020-07-02", 3.0),
            _row("b3", "ORG0-B", lat + DLAT_50M, lon, "2020-07-02", 3.0),
            _row("b4", "ORG0-B", lat + DLAT_50M, lon, "2020-07-02", 2.0)]
    res = pd.DataFrame(rows).assign(variable="chla")
    res["date"] = res["activity_start_date"]
    kept = None
    for seed in range(6):
        sh = res.sample(frac=1.0, random_state=seed)
        if seed % 2:
            sh = sh.assign(site_id=sh.site_id.replace({"ORG0-B": "ORG9-B"}))       # B sorts after A
        out, rep = W.dedupe_same_day_stations(sh)
        dropped = set(res.result_id) - set(out.result_id)
        want = {"a3", "a4"} if seed % 2 == 0 else {"b3", "b4"}                    # the larger site_id's sample goes
        assert dropped == want, (seed, dropped)
        assert {"a1", "a2", "b1"} <= set(out.result_id)                           # 7.0 stays A's median
        assert rep["n_samples_dropped"] == 1
        kept = out if kept is None else kept


def test_dedupe_raises_on_missing_columns():
    res = pd.DataFrame({"site_id": ["A"], "value": [1.0]})
    with pytest.raises(ValueError, match="W-4"):
        W.dedupe_same_day_stations(res)
