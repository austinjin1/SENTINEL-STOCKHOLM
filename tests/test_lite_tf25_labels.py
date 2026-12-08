# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""TF25 chip labels (sentinel/models/litev2/tf25_labels.py): the frozen national-2b label rules inside the pinned
TF25 windows. Synthetic frames shaped like ``load_wqp_v2``'s ``results`` only; no loader is called and no file is
read (RESEARCH_PLAN R9)."""

from __future__ import annotations

import ast
import inspect
import json

import numpy as np
import pandas as pd
import pytest

from sentinel.data import matchups as M
from sentinel.data import wqp_harmonize as H
from sentinel.data import wqp_v2 as V2
from sentinel.models.lite import data as D
from sentinel.models.litev2 import labels2b as L
from sentinel.models.litev2 import tf25 as T
from sentinel.models.litev2 import tf25_labels as TL
from sentinel.models.litev2 import wqp_rule as WR
from sentinel.models.orbit import wqp_surface as WS

D0 = "2024-07-15"                                    # NAIP date of the main test chip
# label column -> (characteristic, harmonised unit, harmonised partition)
SPEC = {"secchi": ("Depth, Secchi disk depth", "m", "secchi"),
        "turbidity": ("Turbidity", "NTU", "turbidity_ntu"),
        "turb_fnu": ("Turbidity", "FNU", "turbidity_fnu"),
        "turb_ntru": ("Turbidity", "NTRU", "turbidity_ntru"),
        "tss": ("Total suspended solids", "mg/L", "tss"),
        "ssc": ("Suspended Sediment Concentration (SSC)", "mg/L", "ssc"),
        "chla": ("Chlorophyll a", "ug/L", "chla")}


def _r(site, label, day, value, *, depth=0.5, rel="", censored=False, unit=None, char=None, variable=None,
       status="Accepted", base=D0):
    """One harmonised, QC-passed result row ``day`` days after ``base`` (censored: value NaN, limit = ``value``)."""
    c, u, v = SPEC[label]
    return {"variable": variable or v, "site_id": site, "lat": 45.0, "lon": -93.0,     # every site at one point
            "activity_start_date": (pd.Timestamp(base) + pd.Timedelta(days=day)).date(),
            "characteristic": char or c, "unit": u if unit is None else unit,
            "value": np.nan if censored else float(value), "censored": bool(censored),
            "detection_limit": float(value) if censored else np.nan, "depth_m": depth,
            "activity_relative_depth": rel, "status_class": status}


def _results(rows):
    """Rows as ``load_wqp_v2(targets=LOADER_TARGETS, columns=LOADER_COLUMNS).results`` returns them: the partition
    name, the harmonised columns, the local date as 'YYYY-MM-DD' and the target of the characteristic."""
    df = pd.DataFrame(rows)
    df["result_id"] = [f"r{i}" for i in range(len(df))]
    df["depth_m"] = df["depth_m"].astype("float32")
    df["date"] = pd.to_datetime(df["activity_start_date"]).dt.strftime("%Y-%m-%d")
    df["target"] = df["characteristic"].map(M.NAME_TO_TARGET)
    return df


def _chips(*spec):
    """(uid, site_id, naip_date) -> the chips frame of the sealed look."""
    return pd.DataFrame([{"uid": u, "naip_chip_id": f"chip-{u}", "site_id": s, "naip_date": d,
                          "water_body": f"wb-{s}", "site_class": "lake_reservoir"} for u, s, d in spec])


def _pairs(chips, labels=None):
    labels = TL.LABELS if labels is None else labels
    return pd.DataFrame([{"site_id": c.site_id, "item_id": f"item-{c.uid}", "target": t, "uid": c.uid}
                         for c in chips.itertuples() for t in labels])


def _run(chips, res, pairs=None):
    res = _results(res) if isinstance(res, list) else res
    return TL.tf25_labels(chips, _pairs(chips) if pairs is None else pairs, res, log=lambda *_: None)


ONE = _chips(("A1", "A", D0))


# ------------------------------------------------------------------------------ constants and sources

def test_label_columns_windows_and_loader_arguments():
    assert TL.LABELS == ("secchi", "turbidity", "turb_fnu", "tss", "ssc", "chla", "turb_ntru")
    assert TL.Y_COLS == tuple(L.Y_COLS) and TL.OUT_COLS[0] == "uid" and TL.OUT_COLS[-1] == "dt_label_days"
    assert set(TL.LABELS) == set(T.WINDOW_D) == set(T.TARGET_VARS)
    assert dict(T.WINDOW_D) == {**{t: 1 for t in TL.LABELS}, "secchi": 7}
    assert set(TL.LOADER_TARGETS) == set(D.TARGETS) | {tgt for tgt, _u, _b in L.RECOVERED.values()}
    assert set(TL.LOADER_TARGETS) <= set(M.WQP_TARGETS)
    cols = TL.LOADER_COLUMNS
    assert len(set(cols)) == len(cols) and set(V2.DEFAULT_COLUMNS) <= set(cols)
    # every column national-2b's reader takes (labels2b.harmonised_results), so QC and depth fields are never lost
    assert {c for c in M.RESULT_KEEP if c not in ("date", "variable")} | {"depth_m", "censor_type"} <= set(cols)
    assert {"depth_m", "activity_relative_depth", "status_class", "qc_class", "censored"} <= set(cols)
    assert not {"date", "variable", "target"} & set(cols)                 # made by load_wqp_v2 itself
    assert set(TL.RESULT_COLS) - {"variable"} <= set(cols)
    assert TL.LABEL_UNIT == {"secchi": "m", "turbidity": "NTU", "tss": "mg/L", "chla": "ug/L", "turb_fnu": "FNU",
                             "turb_ntru": "NTRU", "ssc": "mg/L"}
    assert all(L.TARGET_UNIT[t] == TL.LABEL_UNIT[t] for t in L.TARGET_UNIT)
    assert all(tuple(L.BOUNDS[t]) == tuple(D.BOUNDS[t]) for t in D.TARGETS)


def _partitions(route: str) -> set:
    return set(H.TURBIDITY_UNITS.values()) if route == "@turbidity" else {route}


def test_unit_routing_equals_the_lock_partitions_under_the_harmonised_units():
    """national-2b routes turbidity by unit; the TF25 lock keyed cells by partition. With one canonical unit per
    partition (wqp_harmonize) both give the same label column, and the loader's characteristic names land only in
    partitions the lock lists."""
    allowed = {v for vs in T.TARGET_VARS.values() for v in vs}
    for t in TL.LOADER_TARGETS:
        for name in M.WQP_TARGETS[t]:
            routes = H.CHAR_ROUTES.get(name)
            for r in (routes or {}).values():                      # None: ambiguous, never in a partition
                assert _partitions(r) <= allowed, (name, r)
    for lab, parts in T.TARGET_VARS.items():
        for v in parts:
            names = {n for n, rr in H.CHAR_ROUTES.items() if rr and any(v in _partitions(x) for x in rr.values())}
            targets = {M.NAME_TO_TARGET.get(n) for n in names}
            assert len(targets) == 1 and None not in targets, (v, targets)
            got = TL.label_column(pd.Series(sorted(targets)), pd.Series([H.VARIABLES[v].unit]))
            assert got.iloc[0] == lab, (v, got.iloc[0])


def test_rules_come_from_the_frozen_functions_and_no_loader_is_called():
    tree = ast.parse(inspect.getsource(TL))
    calls, attrs = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            f = node.func
            calls.add(f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", ""))
        if isinstance(node, ast.Attribute):
            attrs.add(node.attr)
    assert {"sample_table", "check_depth_read", "sample_key", "harmonise", "chip_labels",
            "recovered_uncensored"} <= calls
    assert not calls & {"load_wqp", "load_wqp_v2", "harmonised_results", "wqp_surface_samples", "surface_table",
                        "apply_rule", "load_side", "read_parquet", "read_table", "read_csv", "open", "median",
                        "log10"}
    assert not attrs & {"SURFACE_MAX_M", "DEPTH_EXEMPT", "UNIT_FACTORS"}


# ------------------------------------------------------------------------------ window and site

@pytest.mark.parametrize("label", TL.LABELS)
def test_window_edges_are_included_and_one_day_more_is_not(label):
    w = T.WINDOW_D[label]                                                     # Secchi 7, every other label 1
    res = [_r("A", label, -(w + 1), 20.0), _r("A", label, -w, 2.0), _r("A", label, w, 4.0),
           _r("A", label, w + 1, 20.0)]
    out, rep = _run(ONE, res)
    assert out.loc[0, f"n_{label}"] == 2
    assert out.loc[0, f"y_{label}"] == pytest.approx(np.log10(3.0))          # with the edges +-(w+1): log10(12)
    others = [t for t in TL.LABELS if t != label]
    assert out.loc[0, [f"y_{t}" for t in others]].isna().all()
    assert (out.loc[0, [f"n_{t}" for t in others]] == 0).all()
    s1 = rep["by_target"][label]["step1_sites_dates_window"]
    assert s1["result_rows_kept"] == 2 and s1["result_rows_outside_every_window"] == 2


def test_a_label_never_comes_from_another_site_even_at_the_same_point():
    chips = _chips(("A1", "A", D0), ("B1", "B", D0))
    res = [_r("A", "chla", 0, 10.0), _r("B", "chla", 0, 40.0),               # every site at one point (lat, lon)
           _r("C", "chla", 0, 99.0), _r("C", "secchi", 0, 5.0)]              # C: no TF25 chip
    out, rep = _run(chips, res)
    assert out["y_chla"].tolist() == pytest.approx([1.0, np.log10(40.0)])
    assert out["n_chla"].tolist() == [1, 1] and out["y_secchi"].isna().all()
    assert rep["n_result_rows"] == 4 and rep["n_result_rows_at_tf25_sites"] == 2


def test_a_sample_in_the_window_of_two_chips_of_one_site_labels_both():
    chips = _chips(("A1", "A", D0), ("A2", "A", "2024-07-16"))
    out, _ = _run(chips, [_r("A", "chla", 0, 10.0), _r("A", "chla", 2, 30.0)])
    assert out["n_chla"].tolist() == [1, 2]
    assert out["y_chla"].tolist() == pytest.approx([1.0, np.log10(20.0)])
    assert out["dt_label_days"].tolist() == [0.0, -1.0]                     # A2: -1 and +1 tie, earlier wins


def test_samples_outside_the_tf25_dates_are_never_used():
    chips = _chips(("A1", "A", "2024-01-03"), ("B1", "B", "2026-11-28"))
    res = [_r("A", "secchi", -4, 9.0, base="2024-01-03"), _r("A", "secchi", 2, 2.0, base="2024-01-03"),
           _r("B", "secchi", 3, 9.0, base="2026-11-28"), _r("B", "secchi", -1, 3.0, base="2026-11-28")]
    out, rep = _run(chips, res)
    assert out["y_secchi"].tolist() == pytest.approx(np.log10([2.0, 3.0]))
    assert rep["by_target"]["secchi"]["step1_sites_dates_window"]["result_rows_outside_tf25_dates"] == 2


def test_nothing_outside_tf25_sites_and_windows_is_processed(monkeypatch):
    res = _results([_r("A", "chla", 0, 10.0),
                    _r("A", "chla", 30, 5.0),                                  # TF25 site, outside every window
                    _r("Z", "chla", 0, 5.0),                                   # not a TF25 site
                    _r("Z", "turbidity", 0, 5.0, unit="FNU")])                 # FNU inside the NTU partition
    res.loc[[1, 2], "censored"] = True                                         # censored rows carrying a value
    res["result_depth"] = [np.nan, 5.0, 5.0, 5.0]                              # a populated WQX depth field
    seen = []
    orig = WR.sample_table
    monkeypatch.setattr(WR, "sample_table", lambda r, **kw: (seen.append(r.copy()), orig(r, **kw))[1])
    out, rep = _run(ONE, res)                                                  # no guard fires on those rows
    assert out.loc[0, "y_chla"] == pytest.approx(1.0) and out.loc[0, "n_chla"] == 1
    assert len(seen) == 1 and seen[0]["result_id"].tolist() == ["r0"]
    assert rep["n_result_rows_at_tf25_sites"] == 2


def test_a_cell_outside_the_locked_pairs_stays_nan():
    pairs = pd.concat([_pairs(ONE, labels=("secchi",)),
                       pd.DataFrame([{"site_id": "Z", "item_id": "x", "target": "chla", "uid": "Z1"},
                                     {"site_id": "Z", "item_id": "x", "target": "chla", "uid": None}])],
                      ignore_index=True)
    out, rep = _run(ONE, [_r("A", "secchi", 0, 2.0), _r("A", "chla", 0, 10.0)], pairs=pairs)
    assert out.loc[0, "y_secchi"] == pytest.approx(np.log10(2.0))
    assert np.isnan(out.loc[0, "y_chla"]) and out.loc[0, "n_chla"] == 0
    chla = rep["by_target"]["chla"]
    assert chla["step1_sites_dates_window"]["result_rows_in_window_of_cells_not_in_pairs"] == 1
    assert chla["step1_sites_dates_window"]["result_rows_kept"] == 0 and chla["step2_surface_rule"]["rows_in"] == 0
    assert chla["step4_chip_median"]["cells_in_pairs"] == 0
    assert rep["n_pair_rows_without_chip"] == 2 and rep["n_pair_cells"] == 1


# ------------------------------------------------------------------------------ surface rule

def test_surface_rule_is_the_shared_reader_and_secchi_is_exempt():
    res = [_r("A", "chla", 0, 10.0, depth=0.3), _r("A", "chla", 0, 500.0, depth=6.0),   # the deep result is out
           _r("A", "chla", 1, 300.0, depth=5.0),                                          # deep only
           _r("A", "chla", -1, 99.0, depth=0.5, rel="Bottom"),                            # flagged bottom only
           _r("A", "secchi", 0, 2.5, depth=3.0),                                          # Secchi: depth exempt
           _r("A", "tss", 0, 7.0, depth=np.nan), _r("A", "tss", 1, 9.0, depth=1.0),       # unknown; the 1.0 m edge
           _r("A", "tss", -1, 400.0, depth=1.01),                                         # just deeper than 1 m
           _r("A", "turbidity", 0, 3.0, status="rejected")]                               # no QC-passed result
    out, rep = _run(ONE, res)
    r = out.iloc[0]
    assert r["y_chla"] == pytest.approx(1.0) and r["n_chla"] == 1
    assert r["y_secchi"] == pytest.approx(np.log10(2.5)) and r["n_secchi"] == 1
    assert r["y_tss"] == pytest.approx(np.log10(8.0)) and r["n_tss"] == 2
    assert np.isnan(r["y_turbidity"]) and r["n_turbidity"] == 0
    s2 = {t: rep["by_target"][t]["step2_surface_rule"] for t in ("chla", "tss", "turbidity")}
    assert s2["chla"] == {"rows_in": 3, "dropped_no_qc_passed_result": 1, "dropped_no_surface_result": 1,
                          "rows_kept": 1}
    assert s2["tss"] == {"rows_in": 3, "dropped_no_qc_passed_result": 0, "dropped_no_surface_result": 1,
                         "rows_kept": 2}
    assert s2["turbidity"] == {"rows_in": 1, "dropped_no_qc_passed_result": 1, "dropped_no_surface_result": 0,
                               "rows_kept": 0}


def test_depth_guard_of_the_orbit_reader_runs():
    with pytest.raises(WS.SurfaceRuleError, match="sample_depth_m is null for all"):
        _run(ONE, [_r("A", "chla", 0, 10.0, depth=np.nan), _r("A", "secchi", 0, 2.0)])
    out, _ = _run(ONE, [_r("A", "secchi", 0, 2.0, depth=np.nan)])            # Secchi is outside the guard
    assert out.loc[0, "n_secchi"] == 1


# ------------------------------------------------------------------------------ frozen harmonisation

def test_frozen_unit_factors():
    res = [_r("A", "secchi", 0, 10.0, unit="ft"), _r("A", "secchi", 1, 150.0, unit="cm"),
           _r("A", "secchi", 2, 50.0, unit="in"),                              # not a lite.data Secchi unit
           _r("A", "tss", 0, 5.0, unit="ppm"), _r("A", "tss", 0, 7.0),          # ppm == mg/L
           _r("A", "chla", 0, 3.0, unit="mg/m3")]                               # mg/m3 == ug/L
    out, rep = _run(ONE, res)
    r = out.iloc[0]
    assert r["y_secchi"] == pytest.approx(np.log10((10 * 0.3048 + 1.5) / 2)) and r["n_secchi"] == 2
    assert r["y_tss"] == pytest.approx(np.log10(6.0)) and r["n_tss"] == 2
    assert r["y_chla"] == pytest.approx(np.log10(3.0)) and r["n_chla"] == 1
    assert rep["by_target"]["secchi"]["step3_frozen_harmonise"]["dropped_unit"] == 1


def test_censored_results_never_become_a_label_value():
    res = [_r("A", "chla", 0, 1.0, censored=True),                                       # censored sample
           _r("A", "turbidity", 0, 0.5, censored=True), _r("A", "turbidity", 0, 4.0),   # one sample, value 4.0
           _r("A", "turb_fnu", 0, 2.0, censored=True), _r("A", "turb_fnu", 1, 6.0)]
    out, rep = _run(ONE, res)
    r = out.iloc[0]
    assert np.isnan(r["y_chla"]) and r["n_chla"] == 0
    assert r["y_turbidity"] == pytest.approx(np.log10(4.0)) and r["n_turbidity"] == 1
    assert r["y_turb_fnu"] == pytest.approx(np.log10(6.0)) and r["n_turb_fnu"] == 1
    h = {t: rep["by_target"][t]["step3_frozen_harmonise"]["dropped_censored"] for t in ("chla", "turbidity",
                                                                                          "turb_fnu")}
    assert h == {"chla": 1, "turbidity": 0, "turb_fnu": 1}
    # a censored result that carries a value (found in 2024+ rows by the label-free checks): the value is cleared
    # to the frozen convention (NaN), so it never enters a median or becomes a label
    out2, rep2 = _run(ONE, _results([_r("A", "chla", 0, 5.0)]).assign(censored=True))
    assert np.isnan(out2.loc[0, "y_chla"]) and out2.loc[0, "n_chla"] == 0
    assert rep2["censored_window_results_value_cleared"]["chla"] == 1
    mixed = _results([_r("A", "turbidity", 0, 9.0), _r("A", "turbidity", 0, 4.0)])
    mixed.loc[0, "censored"] = True                                         # same sample: censored 9.0, measured 4.0
    out3, _ = _run(ONE, mixed)
    assert out3.loc[0, "y_turbidity"] == pytest.approx(np.log10(4.0))        # the limit never enters the median


def test_bounds_are_the_national2b_bounds():
    res = [_r("A", "turbidity", -1, 0.01), _r("A", "turbidity", 0, 4.0), _r("A", "turbidity", 1, 2000.0),
           _r("A", "tss", 0, 50.0), _r("A", "tss", 1, 1500.0),               # lite.data.BOUNDS tss 0.1-1000
           _r("A", "ssc", 0, 5000.0), _r("A", "ssc", 1, 20000.0),            # labels2b.BOUNDS ssc 0.1-10000
           _r("A", "turb_fnu", 0, 3.0), _r("A", "turb_fnu", 1, 1500.0)]      # labels2b.BOUNDS turb_fnu 0.05-1000
    out, rep = _run(ONE, res)
    r = out.iloc[0]
    assert r["y_turbidity"] == pytest.approx(np.log10(4.0)) and r["n_turbidity"] == 1
    assert r["y_tss"] == pytest.approx(np.log10(50.0)) and r["n_tss"] == 1
    assert r["y_ssc"] == pytest.approx(np.log10(5000.0)) and r["n_ssc"] == 1
    assert r["y_turb_fnu"] == pytest.approx(np.log10(3.0)) and r["n_turb_fnu"] == 1
    oob = {t: rep["by_target"][t]["step3_frozen_harmonise"]["dropped_out_of_bounds"]
           for t in ("turbidity", "tss", "ssc", "turb_fnu")}
    assert oob == {"turbidity": 2, "tss": 1, "ssc": 1, "turb_fnu": 1}


def test_label_is_log10_of_the_median_of_sample_medians():
    res = [_r("A", "chla", -1, 1.0), _r("A", "chla", -1, 2.0), _r("A", "chla", -1, 3.0),   # sample value 2
           _r("A", "chla", 0, 10.0),                                                       # sample value 10
           _r("A", "chla", 1, 30.0), _r("A", "chla", 1, 50.0)]                             # sample value 40
    out, _ = _run(ONE, res)
    assert out.loc[0, "n_chla"] == 3
    assert out.loc[0, "y_chla"] == pytest.approx(1.0)                   # median(2, 10, 40); pooled results: 6.5


def test_turbidity_is_routed_by_unit():
    res = [_r("A", "turbidity", 0, 5.0), _r("A", "turb_fnu", 0, 7.0), _r("A", "turb_ntru", 0, 9.0),
           _r("A", "turbidity", 1, 5.0, char="Turbidity Field")]
    out, _ = _run(ONE, res)
    r = out.iloc[0]
    assert r["y_turbidity"] == pytest.approx(np.log10(5.0)) and r["n_turbidity"] == 2
    assert r["y_turb_fnu"] == pytest.approx(np.log10(7.0)) and r["n_turb_fnu"] == 1
    assert r["y_turb_ntru"] == pytest.approx(np.log10(9.0)) and r["n_turb_ntru"] == 1
    with pytest.raises(TL.TF25LabelError, match="TARGET_VARS"):              # an FNU row inside the NTU partition
        _run(ONE, [_r("A", "turbidity", 0, 5.0, unit="FNU")])


def test_chla_partitions_pool_into_one_label():
    res = [_r("A", "chla", 0, 4.0),
           _r("A", "chla", 0, 6.0, char="Chlorophyll a, corrected for pheophytin", variable="chla_corrected"),
           _r("A", "chla", 0, 8.0, char="Chlorophyll a, uncorrected for pheophytin", variable="chla_uncorrected"),
           _r("A", "chla", 0, 10.0, char="Chlorophyll a, free of pheophytin", variable="chla_corrected")]
    out, _ = _run(ONE, res)
    assert out.loc[0, "n_chla"] == 4 and out.loc[0, "y_chla"] == pytest.approx(np.log10(7.0))


def test_harmonise_on_the_original_rows_only_changes_no_value():
    rows = pd.DataFrame({"naip_chip_id": "c", "target": ["turbidity", "turbidity", "turbidity", "ssc", "chla",
                                                         "secchi", "tss"],
                         "unit": ["NTU", "FNU", "NTRU", "mg/L", "ug/L", "m", "mg/L"],
                         "value": [4.0, 5.0, 6.0, 7.0, 8.0, 2.0, 3.0], "censored": False})
    rows["label"] = TL.label_column(rows["target"], rows["unit"])
    assert rows["label"].tolist() == ["turbidity", "turb_fnu", "turb_ntru", "ssc", "chla", "secchi", "tss"]
    full, _ = D.harmonise(rows)                                              # what labels2b.chip_table is given
    sub, _ = D.harmonise(rows[rows["label"].isin(D.TARGETS)])                 # what tf25_labels gives it
    pd.testing.assert_frame_equal(full, sub)


# ------------------------------------------------------------------------------ output frame and report

def test_rows_follow_the_chips_order():
    chips = _chips((30, "C", D0), (10, "A", D0), (20, "B", D0))
    out, _ = _run(chips, [_r("A", "chla", 0, 10.0), _r("B", "chla", 0, 20.0), _r("C", "chla", 0, 30.0)])
    assert out["uid"].tolist() == [30, 10, 20]
    assert out["y_chla"].tolist() == pytest.approx(np.log10([30.0, 10.0, 20.0]))
    assert list(out.columns) == list(TL.OUT_COLS)


def test_dt_label_days_sign_and_nearest_kept_sample():
    chips = _chips(("after", "A", D0), ("before", "B", D0), ("both", "C", D0), ("tie", "D", D0), ("none", "E", D0))
    res = [_r("A", "chla", 1, 10.0),
           _r("B", "secchi", -5, 2.0),
           _r("C", "secchi", -5, 2.0), _r("C", "chla", 1, 10.0), _r("C", "chla", 0, 10.0, depth=5.0),  # 0: not kept
           _r("D", "chla", -1, 10.0), _r("D", "tss", 1, 10.0)]
    out, _ = _run(chips, res)
    assert out["dt_label_days"].iloc[:4].tolist() == [1.0, -5.0, 1.0, -1.0]   # sample date - NAIP date
    assert np.isnan(out["dt_label_days"].iloc[4])


def test_a_block_without_any_sample_gives_nan_rows():
    out, rep = _run(_chips(("A1", "A", D0), ("B1", "B", D0)), [_r("Z", "chla", 0, 10.0)])
    assert out[list(TL.Y_COLS)].isna().all().all() and (out[list(TL.N_COLS)] == 0).all().all()
    assert out["dt_label_days"].isna().all() and rep["n_chips_with_a_label"] == 0


def test_inputs_that_break_the_rule_are_refused():
    res = _results([_r("A", "chla", 0, 10.0)])
    with pytest.raises(TL.TF25LabelError, match="duplicate uid"):
        _run(pd.concat([ONE, ONE], ignore_index=True), res)
    with pytest.raises(TL.TF25LabelError, match="other than their chip"):
        _run(ONE, res, pairs=_pairs(ONE).assign(site_id="B"))
    with pytest.raises(TL.TF25LabelError, match="unknown target"):
        _run(ONE, res, pairs=_pairs(ONE, labels=("microcystin",)))
    with pytest.raises(TL.TF25LabelError, match="depth_m"):
        _run(ONE, res.drop(columns=["depth_m"]))
    with pytest.raises(TL.TF25LabelError, match="not dates"):
        _run(ONE.assign(naip_date="not a date"), res)


def _numbers(obj):
    if isinstance(obj, dict):
        for v in obj.values():
            yield from _numbers(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _numbers(v)
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        yield obj


def test_report_holds_counts_only_and_adds_up():
    res = [_r("A", "chla", 0, 10.0), _r("A", "chla", 1, 400.0, depth=4.0), _r("A", "chla", 5, 3.0),
           _r("A", "secchi", 2, 2.0, unit="in"), _r("A", "secchi", -3, 2.0), _r("A", "ssc", 0, 30000.0),
           _r("A", "turb_fnu", 1, 2.0, censored=True), _r("A", "turbidity", 0, 1.0, status="rejected")]
    out, rep = _run(ONE, res)
    json.dumps(rep)
    assert all(isinstance(x, int) for x in _numbers(rep))                    # no label value can sit in it
    for t, b in rep["by_target"].items():
        s1, s2, s3 = b["step1_sites_dates_window"], b["step2_surface_rule"], b["step3_frozen_harmonise"]
        assert s1["result_rows_at_chip_sites"] == sum(s1[f"result_rows_{st}"] for st in TL.STEP1)
        assert s2["rows_in"] == s1["chip_sample_rows"]
        assert s2["rows_in"] == s2["dropped_no_qc_passed_result"] + s2["dropped_no_surface_result"] + s2["rows_kept"]
        assert s3["rows_in"] == s2["rows_kept"]
        assert s3["rows_in"] == (s3["dropped_unit"] + s3["dropped_censored"] + s3["dropped_missing_value"]
                                 + s3["dropped_out_of_bounds"] + s3["rows_kept"])
        assert s3["rows_kept"] == out.loc[0, f"n_{t}"]
        assert b["step4_chip_median"]["cells_with_label"] == int(s3["rows_kept"] > 0)
    assert rep["cells_with_label"] == {"secchi": 1, "turbidity": 0, "turb_fnu": 0, "tss": 0, "ssc": 0, "chla": 1,
                                       "turb_ntru": 0}
    assert rep["by_target"]["chla"]["step1_sites_dates_window"]["result_rows_outside_every_window"] == 1


# ------------------------------------------------------------------------------ R2 (M17): the sample-key guard
def test_one_sample_feeding_two_label_columns_is_refused(monkeypatch):
    """A sample key (site, date, target, characteristic, unit) must map to ONE label column; the guard refuses
    otherwise (reachable only if the label routing changed; killed mutant M17)."""
    res = _results([_r("A", "turbidity", 0, 4.0), _r("A", "turbidity", 0, 5.0, variable="turbidity_fnu")])
    monkeypatch.setattr(TL, "label_column", lambda target, unit: pd.Series(["turbidity", "turb_fnu"][:len(target)],
                                                                          index=target.index))
    with pytest.raises(TL.TF25LabelError, match="sample key"):
        _run(ONE, res)
