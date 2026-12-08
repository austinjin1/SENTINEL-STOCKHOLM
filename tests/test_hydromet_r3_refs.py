# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Round-3 reference adapters (``sentinel.hydromet_sota.r3.refs``) on a synthetic pool: the frozen regional
air2stream runs through ``PoolData``/``PoolFS`` with donors over the schema statics."""

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from sentinel.hydromet_sota.r3 import pool as P  # noqa: E402
from sentinel.hydromet_sota.r3 import refs as R  # noqa: E402
from sentinel.models.hydromet.physics import air2stream_simulate  # noqa: E402


def _pool(S=12, T=900, seed=0):
    rs = np.random.default_rng(seed)
    dates = pd.date_range("2006-01-01", periods=T, freq="D")
    doy = dates.dayofyear.to_numpy()
    ta = (10 + 12 * np.sin(2 * np.pi * (doy - 110) / 365.25))[None, :] + rs.normal(0, 2, (S, T))
    ta = ta.astype("float32")
    attr = rs.uniform(0, 1, S)
    params = {"a1": 0.5 + attr, "a2": np.full(S, 0.2), "a3": np.full(S, 0.25), "a5": np.full(S, 0.3),
              "a6": np.full(S, 0.6)}
    tw = air2stream_simulate(ta.astype("float64"), doy, params)
    y = {"temp_c_mean": (tw + rs.normal(0, 0.3, tw.shape)).astype("float32")}
    for v in ("temp_c_max", "temp_c_7dadm", "do_mgl_mean", "do_mgl_min"):
        y[v] = np.full((S, T), np.nan, "float32")
    y["temp_c_max"] = (y["temp_c_mean"] + 1.5).astype("float32")
    y["temp_c_7dadm"] = (pd.DataFrame(y["temp_c_max"].T).rolling(7).mean().to_numpy().T).astype("float32")
    static = pd.DataFrame({"elev_m": rs.uniform(0, 500, S), "UPLAND_SKM": 10 ** (1 + 3 * attr), "ele_mt_cav": attr * 900,
                           "tmp_dc_cyr": attr * 100}, index=[f"s{i}" for i in range(S)])
    nan = np.full((S, T), np.nan, "float32")
    return P.R3Pool(list(static.index), np.array(["final_sonde"] * S), np.array(["R1"] * S), np.array(["0101"] * S),
                    dates, doy, static, np.zeros((S, T, 11), "float32"), ta, nan.copy(), nan.copy(),
                    np.zeros((S, T, 4), "float32"), y, nan.copy(), nan.copy(), np.zeros(S), {}), params


def test_pooldata_surface_and_train_block_only():
    pool, _ = _pool()
    d = R.PoolData(pool)
    assert d.y.shape == (12, 900, 5) and d.vi("temp_c_7dadm") == 2
    m = d.target_mask("temp_c_mean", "train", [0, 3])
    assert m[0].all() and not m[1].any()
    with pytest.raises(PermissionError):
        d.block_mask("test")


def test_schema_donor_matrix_uses_schema_statics_with_log1p():
    pool, _ = _pool()
    cols = R.schema_attr_cols(pool)
    assert "elev_m" not in cols and cols == ["UPLAND_SKM", "ele_mt_cav", "tmp_dc_cyr"]
    pc = R.PcSchema(cols, k_donors=3, iters=5, device="cpu")
    x = pc._attr_matrix(R.PoolData(pool), [0, 1])
    np.testing.assert_allclose(x[:, 0], np.log1p(pool.static["UPLAND_SKM"].to_numpy()[:2]))
    np.testing.assert_allclose(x[:, 1], pool.static["ele_mt_cav"].to_numpy()[:2])


def test_pc_fits_donors_and_predicts_heldout_sites():
    pool, _ = _pool()
    d, fs = R.PoolData(pool), R.PoolFS(pool)
    pc = R.PcSchema(R.schema_attr_cols(pool), k_donors=3, iters=150, lr=0.05, min_obs=365, min_calib_nse=0.5,
                    device="cpu")
    pc.fit(d, fs, np.arange(0, 8), np.arange(8, 9))
    assert pc.info["n_donors"] >= 3
    pred = pc.predict_full(d, fs, np.arange(9, 12))
    assert pred.shape == (3, 900) and np.isfinite(pred).all()
    obs = pool.y["temp_c_mean"][9:12]
    nse = 1 - ((pred - obs) ** 2).sum() / ((obs - obs.mean()) ** 2).sum()
    assert nse > 0.8
    out = pc.predict(d, fs, np.arange(9, 12), np.arange(900))
    assert set(out) == {"temp_c_mean", "temp_c_7dadm"}
