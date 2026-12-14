# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""orbit_v2/testcells.py (R-6 reference set, §1.6 rule, R-9c keys) and scripts/data/orbitv2_split_report_dev_v5m.py
(shrink rule, survival rates, keys-only guard) on synthetic rows. No real table, registry row, docs file or runs-root
file is read or written."""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sentinel.models.orbit_v2 import testcells as TC

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts/data/orbitv2_split_report_dev_v5m.py"


def _load():
    spec = importlib.util.spec_from_file_location("split_report_under_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


SR = _load()


def _item(tile, day, orbit=97):
    return f"S2A_MSIL2A_{day}T160000_R{orbit:03d}_T{tile}_20240101T000000"


def _chips(rows):
    """rows: (tile, YYYYMMDD, orbit) -> frame of chip keys."""
    return pd.DataFrame({"item_id": [_item(t, d, o) for t, d, o in rows],
                         "sensing_time_utc": [f"{d[:4]}-{d[4:6]}-{d[6:]}T16:00:00Z" for _, d, _ in rows],
                         "relative_orbit": [o for _, _, o in rows]})


# ------------------------------------------------------------------------------------------------ R-6 reference set
def test_r6_reference_set_takes_every_role_year_context_and_ssl_and_drops_buffer_and_protected():
    dev = _chips([("16TCN", "20190601", 97), ("16TCN", "20220601", 97), ("17TAB", "20200101", 11),
                  ("18TXQ", "20210505", 54), ("19TCG", "20210506", 54)])
    dev["role"] = ["train", "val", "val", "train", "train"]               # every role and year block
    dev["buffer_excluded"] = [False, False, False, True, False]
    dev["protected"] = [False, False, False, False, True]
    ctx = _chips([("15RYN", "20180303", 40)])
    ssl = _chips([("10SFH", "20170707", 113)])
    ref, rec = TC.reference_set_r6(dev, ctx, ssl)
    assert ref == {"16TCN|20190601", "16TCN|20220601", "17TAB|20200101", "15RYN|20180303", "10SFH|20170707"}
    assert "18TXQ|20210505" not in ref and "19TCG|20210506" not in ref     # buffer and protected rows left out
    assert rec["parts"]["dev_rows"]["n_protected_or_buffer_left_out"] == 2
    assert rec["parts"]["context_chips"]["n_keys"] == 1 and rec["parts"]["ssl_chips"]["n_keys_new"] == 1
    assert rec["n_reference_keys"] == 5


def test_r6_reference_set_refuses_a_missing_part_and_counts_unkeyed_chips():
    dev = _chips([("16TCN", "20190601", 97)]).assign(protected=False, buffer_excluded=False)
    with pytest.raises(TC.CellError, match="ssl_chips"):
        TC.reference_set_r6(dev, _chips([]), None)
    with pytest.raises(TC.CellError, match="buffer_excluded"):
        TC.reference_set_r6(dev.drop(columns=["buffer_excluded"]), _chips([]), _chips([]))
    bad = pd.DataFrame({"item_id": ["no_tile_here"], "sensing_time_utc": ["2019-06-01T16:00:00Z"],
                        "relative_orbit": [97]})
    ref, rec = TC.reference_set_r6(dev, bad, _chips([]))
    assert ref == {"16TCN|20190601"} and rec["parts"]["context_chips"]["n_without_key"] == 1


def test_r6_is_wider_than_the_superseded_fit_inner_set_and_the_report_never_calls_it():
    src = SCRIPT.read_text()
    assert "reference_scenes(" not in src.replace("reference_scenes_", "")      # the decision path never uses it
    assert "reference_set_r6" in src
    assert "SUPERSEDED" in TC.reference_scenes.__doc__


# ------------------------------------------------------------------------------------------------ §1.6 rule
def _cell(n_rows, n_disjoint, n_blocks, n_blocks_disjoint):
    """``n_rows`` chl-a rows over ``n_blocks`` blocks; the first ``n_disjoint`` rows are disjoint and lie in exactly
    ``n_blocks_disjoint`` blocks."""
    assert n_blocks_disjoint <= n_disjoint and n_blocks - n_blocks_disjoint <= n_rows - n_disjoint
    blocks = [f"B{i % n_blocks_disjoint}" for i in range(n_disjoint)]
    blocks += [f"B{n_blocks_disjoint + (i % (n_blocks - n_blocks_disjoint))}" if n_blocks > n_blocks_disjoint
               else "B0" for i in range(n_rows - n_disjoint)]
    dj = np.r_[np.ones(n_disjoint, bool), np.zeros(n_rows - n_disjoint, bool)]
    return dj, np.array(blocks)


@pytest.mark.parametrize("n,nd,nb,nbd,want", [
    (100, 60, 10, 8, "scene_disjoint"),        # both thresholds met exactly
    (100, 59, 10, 8, "all_rows"),              # rows 59 %
    (100, 60, 10, 7, "all_rows"),              # blocks 70 %
    (10, 6, 5, 4, "scene_disjoint"),           # small cell, both exactly at the threshold
    (10, 6, 5, 3, "all_rows"),                 # blocks 60 %
    (10, 7, 5, 5, "scene_disjoint"),           # both above
])
def test_primary_cell_threshold_edges(n, nd, nb, nbd, want):
    dj, blocks = _cell(n, nd, nb, nbd)
    cell, rec = TC.primary_cell(dj, blocks)
    assert (rec["n_rows_scene_disjoint"], rec["n_blocks_scene_disjoint"], rec["n_blocks"]) == (nd, nbd, nb)
    assert cell == want


def test_primary_cell_exact_fractions_at_awkward_sizes():
    # 3/5 of 15 rows = 9; 4/5 of 15 blocks = 12 (float 0.8 * 15 is not a concern with the integer test)
    dj, blocks = _cell(15, 9, 15, 9)
    assert TC.primary_cell(dj, blocks)[0] == "all_rows"           # 9 of 15 blocks < 80 %
    dj = np.r_[np.ones(12, bool), np.zeros(3, bool)]
    blocks = np.array([f"B{i}" for i in range(15)])
    assert TC.primary_cell(dj, blocks)[0] == "scene_disjoint"     # 12/15 rows, 12/15 blocks: exactly 80 %
    dj = np.r_[np.ones(11, bool), np.zeros(4, bool)]
    assert TC.primary_cell(dj, blocks)[0] == "all_rows"           # 11/15 blocks < 80 %


def test_disjoint_by_target_decides_on_chla_only_both_branches():
    # 10 chl-a rows in 5 blocks + 10 Secchi-only rows; reference holds the scenes of some chl-a rows
    keys = np.array([f"16TCN|2019060{i % 10}" if i < 10 else f"17TAB|2020010{i % 10}" for i in range(20)])
    blocks = np.array([f"B{i // 2}" for i in range(20)])
    chla = np.r_[np.ones(10, bool), np.zeros(10, bool)]
    secchi = ~chla
    ref = {keys[0], keys[2], keys[4]}                              # rows 0, 2, 4 shared: 7/10 rows, 5/5 blocks
    ref |= set(keys[10:])                                          # every Secchi row shared: must not matter
    d, rec = TC.disjoint_by_target(keys, blocks, {"chla": chla, "secchi": secchi}, ref)
    assert d == "scene_disjoint" and rec["per_target"]["secchi"]["n_rows_scene_disjoint"] == 0
    assert rec["per_target"]["chla"]["row_share"] == 0.7 and rec["per_target"]["chla"]["block_share"] == 1.0
    ref2 = ref | {keys[6], keys[8]}                                # 5/10 rows < 60 %
    assert TC.disjoint_by_target(keys, blocks, {"chla": chla, "secchi": secchi}, ref2)[0] == "all_rows"
    ref3 = {keys[0], keys[1], keys[2], keys[3]}                    # 6/10 rows, 3/5 blocks < 80 %
    assert TC.disjoint_by_target(keys, blocks, {"chla": chla}, ref3)[0] == "all_rows"
    with pytest.raises(TC.CellError, match="chl-a"):
        TC.disjoint_by_target(keys, blocks, {"secchi": secchi}, ref)


def test_unkeyed_test_row_is_never_disjoint():
    keys = np.array(["16TCN|20190601", "NA|20190601", "16TCN|NA"])
    flag, rec = TC.scene_disjoint(keys, set())
    assert list(flag) == [True, False, False] and rec["n_without_key"] == 2


# ------------------------------------------------------------------------------------------------ R-9c
def test_orbit_key_formation_and_missing_parts():
    k = TC.orbit_key(["2019-06-01T16:00:00Z", "2019-06-01T16:00:00Z", "2019-06-01T16:00:00Z", None,
                      "2019-06-01T16:00:00Z", "2019-06-01T16:00:00Z"], [97, 7.0, None, 97, 144, 9.5])
    assert list(k) == ["20190601|R097", "20190601|R007", "20190601|NA", "NA|R097", "20190601|NA", "20190601|NA"]
    assert list(TC.keyed(k)) == [True, True, False, False, False, False]


def test_r9c_orbit_key_merges_tiles_of_one_pass_and_needs_the_orbit_column():
    dev = _chips([("16TCN", "20190601", 97)]).assign(protected=False, buffer_excluded=False)
    test = _chips([("16TDN", "20190601", 97), ("16TDN", "20190601", 98)])  # other tile, same pass / other pass
    ref_s, _ = TC.reference_set_r6(dev, _chips([]), _chips([]), kind="scene")
    ref_o, _ = TC.reference_set_r6(dev, _chips([]), _chips([]), kind="orbit")
    fs, _ = TC.scene_disjoint(TC.keys_of(test, "scene"), ref_s)
    fo, _ = TC.scene_disjoint(TC.keys_of(test, "orbit"), ref_o)
    assert list(fs) == [True, True] and list(fo) == [False, True]
    with pytest.raises(TC.CellError, match="relative_orbit"):
        TC.keys_of(test.drop(columns=["relative_orbit"]), "orbit")
    with pytest.raises(TC.CellError, match="unknown key kind"):
        TC.keys_of(test, "tile")


# ------------------------------------------------------------------------------------------------ shrink rule
def _keyrows(spec):
    """spec: list of (source, block, waterbody, targets named) -> key rows."""
    rows = []
    for i, (src, blk, wb, named) in enumerate(spec):
        r = {"row_id": f"r{i:04d}", "source": src, "block": blk, "waterbody": wb, "lake_area_km2": 5.0}
        for t in SR.TARGETS:
            r[f"n_{t}"] = 1 if (src == "aquacorr" and t in named) else 0
            r[f"w_{t}"] = bool(src == "wqp" and t in named)
        rows.append(r)
    return pd.DataFrame(rows)


def _rates(aq, wq, blocks=1.0, wbs=1.0):
    return {t: {"by_source": {"aquacorr": aq, "wqp": wq}, "blocks": blocks, "waterbodies": wbs, "flags": []}
            for t in SR.TARGETS}


def test_shrink_rows_floor_and_aquacorr_only_and_upper_bound():
    g = _keyrows([("aquacorr", "B1", "W1", {"chla"})] * 10 + [("wqp", "B2", "W2", {"chla", "secchi"})] * 7)
    rec = SR.shrink(g, _rates(0.5, 0.3))
    c = rec["chla"]
    assert c["upper_bound"]["n"] == 17 and c["upper_bound"]["by_source_rows"] == {"aquacorr": 10, "wqp": 7}
    assert c["shrunk_binding"]["n"] == 7                              # floor(10 * 0.5 + 7 * 0.3 = 7.1)
    assert c["aquacorr_only"] == {"n": 10, "n_waterbodies": 1, "n_blocks": 1, "n_shrunk": 5}
    assert rec["secchi"]["shrunk_binding"]["n"] == 2                  # floor(7 * 0.3 = 2.1)
    assert rec["tss"]["upper_bound"]["n"] == 0 and rec["tss"]["shrunk_binding"]["n"] == 0


def test_shrink_blocks_take_the_smaller_of_unit_rate_and_independent_expectation():
    # 4 blocks: B1 has 10 AquaCorr rows, B2..B4 one WQP row each
    g = _keyrows([("aquacorr", "B1", "W1", {"chla"})] * 10 + [("wqp", f"B{i}", f"W{i}", {"chla"}) for i in (2, 3, 4)])
    rec = SR.shrink(g, _rates(0.5, 0.5, blocks=0.9))
    u = rec["chla"]["shrunk_binding"]["unit_rules"]["blocks"]
    assert u["A_unit_rate"] == 3                                     # floor(4 * 0.9)
    assert u["B_expected_independent"] == pytest.approx((1 - 0.5 ** 10) + 3 * 0.5)
    assert u["binding"] == 2 and rec["chla"]["shrunk_binding"]["n_blocks"] == 2   # min(3, floor(2.499))
    rec = SR.shrink(g, _rates(0.5, 1.0, blocks=0.5))
    assert rec["chla"]["shrunk_binding"]["n_blocks"] == 2             # min(floor(2.0), floor(3.999)) = 2


def test_binding_rates_take_the_smaller_rate_and_fall_back():
    def cell(aq, wq, b):
        return {t: {"by_source": {"aquacorr": {"rate": aq}, "wqp": {"rate": wq}}, "blocks": {"rate": b},
                    "waterbodies": {"rate": b}} for t in SR.TARGETS}
    surv = {"all": cell(0.8, 0.4, 0.9), "small_lake": cell(0.6, None, 0.95), "nonlake": cell(None, None, None)}
    r = SR.binding_rates(surv, "small_lake")["chla"]
    assert r["by_source"] == {"aquacorr": 0.6, "wqp": 0.4} and r["blocks"] == 0.9 and not r["flags"]
    r = SR.binding_rates(surv, "nonlake")["chla"]
    assert r["by_source"] == {"aquacorr": 0.8, "wqp": 0.4}
    surv["all"] = cell(None, 0.4, None)
    r = SR.binding_rates(surv, "nonlake")["chla"]
    assert r["by_source"]["aquacorr"] == 0.0 and r["flags"] and r["blocks"] == 0.0


def test_survival_counts_only_key_named_rows_in_the_numerator():
    vk = _keyrows([("aquacorr", "B1", "W1", {"chla"}), ("aquacorr", "B1", "W1", {"chla"}),
                   ("aquacorr", "B2", "W2", set()), ("wqp", "B3", "W3", {"chla"}), ("wqp", "B4", "W4", {"chla"})])
    lab = pd.DataFrame({"row_id": ["r0000", "r0002", "r0003"], "role": "val",
                        "chla": [1.0, 2.0, np.nan], "secchi": np.nan, "tss": np.nan, "turbidity": np.nan})
    s = SR.survival(vk, lab)["chla"]
    assert s["by_source"]["aquacorr"] == {"n_key_named": 2, "n_labelled": 1, "rate": 0.5}
    assert s["by_source"]["wqp"] == {"n_key_named": 2, "n_labelled": 0, "rate": 0.0}
    assert s["n_labelled_in_cell_rows_not_key_named"] == 1           # r0002: labelled but no key names chl-a
    assert s["blocks"] == {"n_key_named": 3, "n_with_labelled_row": 1, "rate": 1 / 3}
    assert SR.survival(vk, lab)["tss"]["by_source"]["aquacorr"]["rate"] is None


# ------------------------------------------------------------------------------------------------ guards
def test_reader_refuses_every_value_column(tmp_path):
    p = tmp_path / "t.parquet"
    pd.DataFrame({"row_id": ["a"], "chla": [1.0], "turbidity_unit_class": ["NTU"], "tp_cens": [False],
                  "chla_n_same_day": [2]}).to_parquet(p)
    for col in ("chla", "turbidity_unit_class", "tp_cens", "value", "y", "arm:v1", "cmp:gbm", "secchi"):
        with pytest.raises(SR.ReportError, match="keys only"):
            SR.read_keys(p, ("row_id", col))
    assert list(SR.read_keys(p, ("row_id",)).columns) == ["row_id"]


def test_validation_label_read_is_filtered_to_val_rows(tmp_path, monkeypatch):
    p = tmp_path / "dev.parquet"
    pd.DataFrame({"row_id": ["a", "b", "c"], "role": ["val", "test", "train"], "source": "wqp", "in_lake": True,
                  "buffer_excluded": False, "block": "B", "waterbody": "W", "lake_area_km2": 1.0,
                  "chla": [1.0, 99.0, 98.0], "secchi": np.nan, "tss": np.nan, "turbidity": np.nan,
                  "turbidity_unit_class": "NTU"}).to_parquet(p)
    seen = []
    real = pd.read_parquet

    def spy(path, *a, **k):
        seen.append(k.get("filters"))
        return real(path, *a, **k)
    monkeypatch.setattr(SR.pd, "read_parquet", spy)
    got = SR.read_val_labels(p)
    assert list(got["row_id"]) == ["a"] and seen == [[("role", "==", "val")]]
    monkeypatch.setattr(SR.pd, "read_parquet", lambda *a, **k: real(p, columns=k.get("columns")))   # no filter
    with pytest.raises(SR.ReportError, match="not 'val'"):
        SR.read_val_labels(p)


def test_the_key_table_entering_the_report_may_hold_no_value_column():
    keys = pd.DataFrame({c: [] for c in SR.KEY_TABLE_COLS}).assign(chla=pd.Series(dtype=float))
    with pytest.raises(SR.ReportError, match="keys only"):
        SR.report(keys, {}, {}, {}, {}, pd.DataFrame(), np.array([]), np.zeros((0, 6)))


def test_static_every_table_read_goes_through_a_guarded_reader():
    """read_parquet is called only in read_keys, read_val_labels and main (the scratch key cache, checked right
    after); no other function of the script opens a table, and no Test-S path reaches read_val_labels."""
    tree = ast.parse(SCRIPT.read_text())
    where = []
    for fn in [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]:
        for node in ast.walk(fn):
            if isinstance(node, ast.Call) and getattr(node.func, "attr", None) in ("read_parquet", "read_table"):
                where.append(fn.name)
    assert sorted(set(where)) == ["main", "read_keys", "read_val_labels"]
    src = SCRIPT.read_text()
    assert src.count("read_val_labels(") == 2                          # its definition and the dev_v5m call in main
    assert 'read_val_labels(paths.RUNS_ROOT / "orbit" / "cache" / DEV_VERSION / "table.parquet")' in src


def test_lock_module_is_imported_not_edited():
    want = json.loads((REPO / SR.LOCK_JSON_REL).read_text())["code_sha256"]["REPO:" + SR.LOCK_SCRIPT_REL]
    assert hashlib.sha256((REPO / SR.LOCK_SCRIPT_REL).read_bytes()).hexdigest() == want


# ------------------------------------------------------------------------------------------------ dry run / write
def test_main_refuses_cache_under_docs_or_runs_and_with_write(tmp_path):
    with pytest.raises(SR.ReportError, match="must not lie"):
        SR.main(["--keys-cache", str(REPO / "docs" / "x.parquet")])
    with pytest.raises(SR.ReportError, match="dry runs only"):
        SR.main(["--keys-cache", str(tmp_path / "k.parquet"), "--write"])


def test_main_dry_run_prints_and_writes_nothing(monkeypatch, capsys, tmp_path):
    calls = {"write": 0}
    monkeypatch.setattr(SR, "load_lock_module", lambda: type("LS", (), {"COLUMNS_READ": {}})())
    monkeypatch.setattr(SR, "verify_lock", lambda LS, reg=None: ({"stamp_row": "x"}, {}))
    monkeypatch.setattr(SR, "read_lock_ids", lambda: {})
    monkeypatch.setattr(SR, "build_key_rows", lambda LS: pd.DataFrame())
    monkeypatch.setattr(SR, "chip_key_table", lambda s: pd.DataFrame())
    monkeypatch.setattr(SR, "reference_parts", lambda chips: ({}, {}))
    monkeypatch.setattr(SR, "read_val_labels", lambda p: pd.DataFrame())
    monkeypatch.setattr(SR, "read_keys", lambda *a, **k: pd.DataFrame({"row_id": []}))
    monkeypatch.setattr(SR.np, "load", lambda *a, **k: {"cidx": np.zeros((0, 6))})
    monkeypatch.setattr(SR, "report", lambda *a, **k: {"test_s_primary_cell": "all_rows", "columns_read": {},
                                                        "_flags": pd.DataFrame(columns=list(SR.FLAG_COLS))})
    monkeypatch.setattr(SR, "sha_file", lambda p: "0" * 64)

    def no_write(*a, **k):
        calls["write"] += 1
    monkeypatch.setattr(SR, "write_report", no_write)
    monkeypatch.setattr(SR, "REPO", tmp_path)                         # the would-be output does not exist here
    assert SR.main([]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["mode"] == "dry_run" and out["test_s_primary_cell"] == "all_rows" and calls["write"] == 0
    assert not (tmp_path / SR.OUT_REL).exists() and not (tmp_path / SR.FLAGS_REL).exists()


def test_write_report_is_write_once(tmp_path):
    p = tmp_path / "r.json"
    SR.write_report({"a": 1}, p)
    assert json.loads(p.read_text()) == {"a": 1} and (p.stat().st_mode & 0o777) == 0o444
    with pytest.raises(FileExistsError):
        SR.write_report({"a": 2}, p)


# ------------------------------------------------------------------------------------------------ end to end
def _world(n_disjoint_rows: int):
    """A tiny Test-S lake cell (20 chl-a rows, 10 blocks), a non-lake cell, validation rows and R-6 parts.
    ``n_disjoint_rows``: how many Test-S lake rows have a scene in no reference chip."""
    rows, chips = [], []
    for i in range(20):                                  # Test-S lake: two rows per block, alternating sources
        src = "aquacorr" if i % 2 == 0 else "wqp"
        day = f"201906{(i % 28) + 1:02d}"
        rows.append({"row_id": f"t{i:03d}", "source": src, "row_src_id": f"s{i}", "chip_store": src,
                     "chip_id": f"c{i}", "item_id": _item("16TCN", day, 97 if i % 2 else 98),
                     "sensing_time_utc": f"{day[:4]}-{day[4:6]}-{day[6:]}T16:00:00Z",
                     "date": pd.Timestamp(day), "role": "test", "tblock": "train", "in_lake": True,
                     "buffer_excluded": False, "block": f"TB{i // 2}", "waterbody": f"TW{i}",
                     "lake_area_km2": 0.5 if i < 6 else 3.0, "cell_s": "testxarchive_lake",
                     **{f"n_{t}": (1 if src == "aquacorr" and t == "chla" else 0) for t in SR.TARGETS},
                     **{f"w_{t}": bool(src == "wqp" and t == "chla") for t in SR.TARGETS}})
    for i in range(4):                                   # Test-S non-lake
        rows.append({**rows[i], "row_id": f"n{i:03d}", "chip_id": f"cn{i}", "in_lake": False,
                     "cell_s": "testxarchive_nonlake", "block": f"NB{i}", "waterbody": f"NW{i}"})
    for i in range(40):                                  # validation lake rows
        src = "aquacorr" if i % 2 == 0 else "wqp"
        rows.append({"row_id": f"v{i:03d}", "source": src, "row_src_id": f"vs{i}", "chip_store": src,
                     "chip_id": f"vc{i}", "item_id": _item("17TAB", "20200101", 11),
                     "sensing_time_utc": "2020-01-01T16:00:00Z", "date": pd.Timestamp("2020-01-01"),
                     "role": "val", "tblock": "train", "in_lake": True, "buffer_excluded": False,
                     "block": f"VB{i // 4}", "waterbody": f"VW{i // 2}", "lake_area_km2": 0.5 if i < 8 else 3.0,
                     "cell_s": "", **{f"n_{t}": (1 if src == "aquacorr" and t == "chla" else 0) for t in SR.TARGETS},
                     **{f"w_{t}": bool(src == "wqp" and t == "chla") for t in SR.TARGETS}})
    keys = pd.DataFrame(rows)[list(SR.KEY_TABLE_COLS)]
    for r in rows:
        chips.append({"chip_store": r["chip_store"], "chip_id": r["chip_id"], "item_id": r["item_id"],
                      "sensing_time_utc": r["sensing_time_utc"], "relative_orbit": 97 if "R097" in r["item_id"]
                      else (98 if "R098" in r["item_id"] else 11)})
    chips = pd.DataFrame(chips)
    ts = keys[keys.cell_s == "testxarchive_lake"]
    order = [*range(0, 20, 2), *range(1, 20, 2)]         # one row per block first: 10 rows cover all 10 blocks
    shared = ts.iloc[order[n_disjoint_rows:]]            # the scenes of these rows are in the reference set
    dev = pd.DataFrame({"item_id": shared.item_id.to_numpy(), "sensing_time_utc": shared.sensing_time_utc.to_numpy(),
                        "relative_orbit": np.nan, "protected": False, "buffer_excluded": False, "role": "train",
                        "chip_store": "wqp", "chip_id": [f"d{i}" for i in range(len(shared))]})
    parts = {"dev": dev, "context": _chips([]), "context_used": _chips([]), "ssl": _chips([]), "chips": chips}
    lock_ids = {"lake": set(ts.row_id), "nonlake": set(keys.loc[keys.cell_s == "testxarchive_nonlake", "row_id"])}
    # validation labels: AquaCorr chl-a survives 3 of 4, WQP 1 of 2
    vids = keys.loc[keys.role == "val", ["row_id", "source"]]
    k_src = vids.groupby("source").cumcount().to_numpy()   # position within the source
    chla = [(1.0 if k % 4 != 3 else np.nan) if s == "aquacorr" else (1.0 if k % 2 == 1 else np.nan)
            for k, s in zip(k_src, vids.source)]
    labels = pd.DataFrame({"row_id": vids.row_id.to_numpy(), "role": "val", "source": vids.source.to_numpy(),
                           "chla": chla, "secchi": np.nan, "tss": np.nan, "turbidity": np.nan})
    dev_ids = labels.row_id.to_numpy()
    cidx = np.full((len(dev_ids), 6), -1)
    cidx[: len(dev_ids) // 2] = 0                         # half the val rows have 6 context dates
    return keys, lock_ids, parts, labels, dev_ids, cidx


@pytest.mark.parametrize("n_dj,want", [(12, "scene_disjoint"), (11, "all_rows")])
def test_report_end_to_end_on_synthetic_rows(n_dj, want):
    keys, lock_ids, parts, labels, dev_ids, cidx = _world(n_dj)
    rec = SR.report(keys, {}, lock_ids, parts, {}, labels, dev_ids, cidx)
    s = rec["scene_rule_section_1_6"]
    assert rec["test_s_primary_cell"] == want and s["decision"] == want
    assert s["per_target"]["chla"]["n_rows"] == 20 and s["per_target"]["chla"]["n_rows_scene_disjoint"] == n_dj
    r = rec["validation_survival"]["rates"]["all"]["chla"]["by_source"]
    assert r["aquacorr"]["rate"] == 0.75 and r["wqp"]["rate"] == 0.5
    sub = "scene_disjoint" if want == "scene_disjoint" else "all_rows"
    c = rec["test_s_counts"]["all"][sub]["chla"]
    n_aq, n_wq = c["upper_bound"]["by_source_rows"]["aquacorr"], c["upper_bound"]["by_source_rows"]["wqp"]
    assert c["shrunk_binding"]["n"] == int(np.floor(0.75 * n_aq + 0.5 * n_wq + 1e-9))
    assert rec["test_s_primary_counts"]["all"]["chla"]["n"] == c["shrunk_binding"]["n"]
    assert set(rec["test_s_primary_counts"]) == {"all", "small_lake"}
    # R-9c: the dev chips carry no orbit in this world, so nothing is shared by the orbit key
    assert rec["r9c_sensing_date_relative_orbit"]["per_target"]["chla"]["n_rows_scene_disjoint"] == 20
    ctx = rec["context_availability"]["strata"]["all"]["chla"]
    assert ctx["share"]["6"] + ctx["share"]["0"] == pytest.approx(1.0)
    assert rec["test_s_value_columns_read"] == []


def test_report_refuses_a_locked_id_that_the_key_rows_do_not_hold():
    keys, lock_ids, parts, labels, dev_ids, cidx = _world(12)
    lock_ids["lake"] = lock_ids["lake"] | {"not_a_row"}
    with pytest.raises(SR.ReportError, match="not among the rebuilt"):
        SR.report(keys, {}, lock_ids, parts, {}, labels, dev_ids, cidx)
    keys, lock_ids, parts, labels, dev_ids, cidx = _world(12)
    with pytest.raises(SR.ReportError, match="differ from the lock"):
        SR.report(keys, {"candidate_ids_sha256": {"lake": "0" * 64}}, lock_ids, parts, {}, labels, dev_ids, cidx)


def test_keys_parse_every_iso_shape_not_only_the_first_one():
    """pandas infers one format from the first value; mixed ISO shapes must all be read (G-02 class)."""
    t = ["2019-09-11T16:15:01.024000Z", "2019-09-11T16:15:01Z", "2023-05-10T16:02:04+00:00", "garbage"]
    ids = [_item("17RMP", "20190911")] * 4
    assert list(TC.scene_key(ids, t)) == ["17RMP|20190911", "17RMP|20190911", "17RMP|20230510", "17RMP|NA"]
    assert list(TC.orbit_key(t, [97] * 4)) == ["20190911|R097", "20190911|R097", "20230510|R097", "NA|R097"]


def _flag_inputs():
    ts = pd.DataFrame({"row_id": ["b", "a", "c"]})
    tsn = pd.DataFrame({"row_id": ["z"]})
    ids = {"lake": {"a", "b", "c"}, "nonlake": {"z"}}
    return ts, tsn, ids


def test_scene_flags_cover_exactly_the_locked_ids_sorted_with_both_flags():
    ts, tsn, ids = _flag_inputs()
    f = SR.scene_flags(ts, tsn, [True, False, True], [False, False, True], [True], [False], ids)
    assert list(f.columns) == list(SR.FLAG_COLS) and list(f["row_id"]) == ["a", "b", "c", "z"]
    assert f.set_index("row_id").loc["b", "scene_disjoint"] and not f.set_index("row_id").loc["a", "scene_disjoint"]
    assert f.set_index("row_id").loc["c", "scene_disjoint_r9c"]
    assert set(f["cell"]) == {"testxarchive_lake", "testxarchive_nonlake"}
    text = SR.flags_text(f)
    assert text.splitlines()[0] == ",".join(SR.FLAG_COLS) and text.splitlines()[1] == "a,testxarchive_lake,0,0"
    assert SR.flags_sha256(f) == SR.hashlib.sha256(text.encode()).hexdigest()


@pytest.mark.parametrize("ids", [{"lake": {"a", "b"}, "nonlake": {"z"}}, {"lake": {"a", "b", "c", "d"}, "nonlake": {"z"}}])
def test_scene_flags_refuse_rows_that_are_not_exactly_the_locked_ids(ids):
    ts, tsn, _ = _flag_inputs()
    with pytest.raises(SR.ReportError):
        SR.scene_flags(ts, tsn, [True, False, True], [False] * 3, [True], [False], ids)


def test_scene_flags_refuse_a_length_mismatch():
    ts, tsn, ids = _flag_inputs()
    with pytest.raises(SR.ReportError):
        SR.scene_flags(ts, tsn, [True, False], [False] * 3, [True], [False], ids)


def test_shrink_floors_a_fractional_part_of_half_or_more():
    """Review 2026-12-14 F-3 (S1): floor, never round, even at a fractional part >= 0.5."""
    g = _keyrows([("aquacorr", "B1", "W1", {"chla"})] * 3 + [("wqp", "B2", "W2", {"chla"})] * 5)
    rec = SR.shrink(g, _rates(0.5, 0.5))
    c = rec["chla"]
    assert c["shrunk_binding"]["n_expected"] == pytest.approx(4.0)
    rec = SR.shrink(g, _rates(0.5, 0.7))                               # 1.5 + 3.5 = 5.0
    assert rec["chla"]["shrunk_binding"]["n"] == 5
    rec = SR.shrink(g, _rates(0.9, 0.5))                               # 2.7 + 2.5 = 5.2 -> 5
    assert rec["chla"]["shrunk_binding"]["n"] == 5
    rec = SR.shrink(g, _rates(0.9, 0.6))                               # 2.7 + 3.0 = 5.7 -> 5, not 6
    assert rec["chla"]["shrunk_binding"]["n"] == 5 and rec["chla"]["aquacorr_only"]["n_shrunk"] == 2   # 2.7 -> 2
