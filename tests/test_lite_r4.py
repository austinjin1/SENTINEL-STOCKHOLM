# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""SENTINEL-Lite round 4: the FRESH-S lock and its disjointness guard (keys only; no label value is read)."""

import json

import pandas as pd
import pytest

from sentinel.models.litev2 import r4 as R4

needs_lock = pytest.mark.skipif(not R4.LOCK_FILE.is_file(), reason="FRESH-S lock not written")


def test_key_columns_hold_no_value_column():
    assert not [c for c in R4.KEY_COLS if c.startswith(R4.FORBIDDEN_PREFIXES)]


@needs_lock
def test_lock_matches_keys_and_reads_no_label():
    L = R4.load_lock()
    assert L["rec"]["label_values_read"] is False
    assert L["rec"]["primary"]["chips"] == len(L["keys"])
    assert not [c for c in L["keys"].columns if c.startswith(R4.FORBIDDEN_PREFIXES)]


@needs_lock
def test_guard_refuses_a_locked_chip_site_and_water_body():
    k = R4.load_lock()["keys"].iloc[:1]
    with pytest.raises(R4.R4Error):
        R4.assert_disjoint(k[["naip_chip_id"]], "chip")
    with pytest.raises(R4.R4Error):
        R4.assert_disjoint(k[["site_id"]], "site")
    with pytest.raises(R4.R4Error):
        R4.assert_disjoint(k[["national2b_wb"]], "water body")
    near = pd.DataFrame({"lat": k["lat"] + 0.005, "lon": k["lon"]})       # ~0.56 km away
    with pytest.raises(R4.R4Error):
        R4.assert_disjoint(near, "nearby site")


@needs_lock
def test_locked_chips_are_excluded_in_every_split_that_lists_them():
    ids = set(R4.load_lock()["keys"]["naip_chip_id"].astype(str))
    roles = json.loads(R4.SPLIT_FILE.read_text())["chip_role"]
    assert {roles[i] for i in ids} == {"excluded"}


@needs_lock
def test_lock_03_supersedes_01_02_and_dev_analogue_is_disjoint():
    L = R4.load_lock()
    assert L["rec"]["supersedes"] == {"lite_r4_fresh_lock.json": "deb936ea7590",
                                      "lite_r4_fresh_lock_02.json": "fa0e3d415404"}
    dev = R4.load_dev_analogue()
    assert not set(dev["naip_item_id"].astype(str)) & set(L["keys"]["naip_item_id"].astype(str))
    assert not set(dev["naip_chip_id"].astype(str)) & set(L["keys"]["naip_chip_id"].astype(str))
    assert R4.assert_disjoint(dev[["naip_chip_id", "site_id", "national2b_wb", "hylak_id", "lat", "lon"]],
                              "VAL-PM7") == len(dev)


@needs_lock
def test_no_label_source_overlaps_fresh_s_or_valpm7():
    r = R4.assert_sources_clean()
    assert r["overlap"] == 0 and r["valpm7_overlap"] == 0


@needs_lock
def test_guard_refuses_a_shared_lake():
    k = R4.load_lock()["keys"]
    k = k[pd.to_numeric(k["hylak_id"], errors="coerce").notna()].iloc[:1]
    far = pd.DataFrame({"hylak_id": k["hylak_id"].to_numpy()})
    with pytest.raises(R4.R4Error):
        R4.assert_disjoint(far, "same lake")


@needs_lock
def test_training_and_validation_keys_are_disjoint():
    keys = R4.read_keys()
    role = keys["naip_chip_id"].astype(str).map(R4.chip_roles())
    used = keys[role.isin(["train", "val", "val_n"])]
    assert R4.assert_disjoint(used[["naip_chip_id", "site_id", "national2b_wb", "lat", "lon"]], "dev") == len(used)


@needs_lock
def test_valpm7_is_pm7_new_only():
    ids = set(R4.load_dev_analogue()["naip_chip_id"].astype(str))
    k = R4.read_keys()
    assert set(k.loc[k["naip_chip_id"].astype(str).isin(ids), "source2"].astype(str)) == {"pm7_new"}


def test_history_resample_to_common_grid():
    import numpy as np

    from sentinel.models.litev2 import r4hist as RH

    a = np.full((4, 427, 427), 100, np.uint8)             # 0.6 m over 256 m
    a[:, :10, :] = 0                                        # outside-image strip
    b = RH.resample_to_grid(a, 0.6)
    assert b.shape == (4, 256, 256) and b.dtype == np.uint8
    assert (b[:, 128, 128] == 100).all() and (b[:, 0, :] == 0).all()
    c = np.full((4, 256, 256), 7, np.uint8)
    assert RH.resample_to_grid(c, 1.0) is c                 # 1.0 m native: unchanged
