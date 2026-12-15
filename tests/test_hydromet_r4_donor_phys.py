# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Nested-LORO donor air2stream (``sentinel.hydromet_sota.r4.donor_phys``; lead ruling 01, L-1 and L-2). Synthetic.

* label perturbation through the WHOLE path (``calibrate_fold`` -> ``nested_predict``): changing every region-k label
  value leaves every output of fold k bit-identical;
* changing region j's labels (j != k) leaves region j's own donor Tw AND 7-DADMax bit-identical (L-2) and moves the
  other training region's series;
* donor masks: region j never draws on a region-j donor; the scored region draws on every fold-k donor.
"""

import types

import numpy as np
import pandas as pd
import pytest

from sentinel.hydromet_sota.r4 import donor_phys as DP

FOLD = "R3"


def _pool(seed=0, per=5, T=760):
    rs = np.random.default_rng(seed)
    regs = ["R1", "R2", "R3"]
    n = per * len(regs)
    dates = pd.date_range("2010-01-01", periods=T, freq="D")
    doy = dates.dayofyear.to_numpy()
    ta = (12 + 10 * np.sin(2 * np.pi * (doy - 110) / 365.25))[None, :] + rs.normal(0, 2, (n, T))
    tw = 0.7 * ta + rs.normal(3, 1, (n, 1)) + rs.normal(0, 0.5, (n, T))
    static = pd.DataFrame({"elev_m": rs.uniform(0, 500, n), "UPLAND_SKM": rs.uniform(10, 1000, n),
                           "tmp_dc_cyr": rs.normal(100, 20, n), "ari_ix_uav": rs.normal(90, 10, n)})
    y = {"temp_c_mean": tw.copy(), "temp_c_max": tw + 2, "temp_c_7dadm": tw + 2.5 + rs.normal(0, 0.3, (n, T)),
         "do_mgl_mean": np.full((n, T), np.nan), "do_mgl_min": np.full((n, T), np.nan)}
    return types.SimpleNamespace(sites=[f"s{i}" for i in range(n)], region=np.repeat(regs, per),
                                 basin_group=np.arange(n), dates=dates, static=static, ta=ta.astype("float32"), y=y)


def _run(pool):
    reg = np.asarray(pool.region)
    tr = np.flatnonzero(reg != FOLD)
    fit, es = tr[:-2], tr[-2:]
    cal = DP.calibrate_fold(pool, FOLD, fit, es, device="cpu", threads=1, iters=40)
    return cal, DP.nested_predict(pool, cal, FOLD, fit, es, n_d=3)


@pytest.fixture(scope="module")
def base():
    pool = _pool()
    return pool, _run(pool)


def test_region_k_labels_never_enter_fold_k(base):
    pool, (cal0, out0) = base
    p2 = _pool()
    k = np.asarray(p2.region) == FOLD
    rs = np.random.default_rng(9)
    for v in p2.y:
        p2.y[v][k] = p2.y[v][k] + rs.normal(0, 5, p2.y[v][k].shape)
    cal1, out1 = _run(p2)
    for p in DP.A2S:
        assert np.array_equal(cal0["params"][p], cal1["params"][p])
    assert np.array_equal(out0["tw"], out1["tw"], equal_nan=True)
    assert np.array_equal(out0["d7"], out1["d7"], equal_nan=True)


def test_region_j_labels_never_enter_region_j_series(base):
    pool, (_, out0) = base
    p2 = _pool()
    j = np.asarray(p2.region) == "R1"
    p2.y["temp_c_mean"][j] += 1.5
    p2.y["temp_c_7dadm"][j] += 3.0
    _, out1 = _run(p2)
    assert np.array_equal(out0["tw"][j], out1["tw"][j], equal_nan=True)
    assert np.array_equal(out0["d7"][j], out1["d7"][j], equal_nan=True)      # L-2: the offset excludes region j
    r2 = np.asarray(p2.region) == "R2"
    assert not np.allclose(out0["d7"][r2], out1["d7"][r2], equal_nan=True)   # R2 does use R1 (donors + offset)


def test_donor_counts(base):
    _, (cal, out) = base
    good = int((cal["nse"] >= 0.5).sum())
    reg = np.repeat(["R1", "R2", "R3"], 5)[cal["idx"]]
    ok = cal["nse"] >= 0.5
    assert out["n_donors"]["R3"] == good
    assert out["n_donors"]["R1"] == int((ok & (reg != "R1")).sum())
    assert out["n_donors"]["R2"] == int((ok & (reg != "R2")).sum())
    assert np.isfinite(out["tw"][:, 400:]).all()


def test_refuses_a_calibration_of_another_fold(base):
    pool, (cal, _) = base
    reg = np.asarray(pool.region)
    tr = np.flatnonzero(reg != "R1")
    with pytest.raises(ValueError):
        DP.nested_predict(pool, cal, "R1", tr, tr[:0])
