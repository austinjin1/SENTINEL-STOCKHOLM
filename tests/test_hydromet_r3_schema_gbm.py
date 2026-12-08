# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Common-schema GBM inputs and the per-fold clean-stop Q-hat (``sentinel.hydromet_sota.r3.schema_gbm``)."""

import types

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("lightgbm")

from sentinel.hydromet_sota.gso_mt import data as VD  # noqa: E402
from sentinel.hydromet_sota.r3 import loro as L  # noqa: E402
from sentinel.hydromet_sota.r3 import schema_gbm as SG  # noqa: E402
from sentinel.models.hydromet.data import FORCING_VARS  # noqa: E402


def _r(S=36, T=420, seed=0):
    rs = np.random.default_rng(seed)
    dates = pd.date_range("2006-01-01", periods=T, freq="D")
    forc = rs.gamma(2.0, 2.0, (S, T, len(FORCING_VARS))).astype("float32")
    forc[:, :, FORCING_VARS.index("tmean_c")] = 10 + rs.normal(0, 5, (S, T))
    static = pd.DataFrame({"elev_m": rs.uniform(0, 800, S), "UPLAND_SKM": rs.uniform(10, 1e4, S),
                           "dis_m3_pyr": rs.uniform(0.1, 500, S)})
    solar = rs.uniform(0, 1, (S, T, 4)).astype("float32")
    daily = np.full((S, T, len(VD.DAILY)), np.nan, "float32")
    p7 = pd.DataFrame(forc[:, :, FORCING_VARS.index("precip_mm")].T).rolling(7, min_periods=1).mean().to_numpy().T
    gauged = np.arange(S) % 2 == 0
    daily[gauged, :, VD.DAILY.index("logq")] = (np.log(static["dis_m3_pyr"].to_numpy()[gauged, None])
                                                + 0.1 * p7[gauged] + rs.normal(0, 0.1, (gauged.sum(), T)))
    region = np.array(["R1", "R2", "R3"])[np.arange(S) % 3]
    kind = np.where(gauged, "lever_usgs", "final_sonde")
    basin = np.array([f"{i // 3:04d}" for i in range(S)])
    v2 = types.SimpleNamespace(daily=daily, solar=solar, data=types.SimpleNamespace(forc=forc, dates=dates))
    return types.SimpleNamespace(v2=v2, sites=[f"s{i}" for i in range(S)], region=region, kind=kind,
                                 basin_group=basin, static=static)


def test_schema_featureset_columns():
    r = _r()
    fs = SG.schema_featureset(r.v2.data.forc, r.static, r.v2.solar, r.v2.data.dates)
    cols = fs.columns()
    assert "elev_m" not in cols and {"UPLAND_SKM", "dis_m3_pyr"} <= set(cols)
    assert sum(c.startswith("f_solar_") for c in cols) == 4 and any(c.startswith("f_tmean_c_m") for c in cols)
    assert not any(c.startswith("f_ws_") for c in cols)                  # site-cell channels only
    assert fs.dyn.shape[:2] == (36, 420)


def test_fold_qhat_is_clean_stop_and_never_fits_region_k():
    r = _r()
    fs = SG.schema_featureset(r.v2.data.forc, r.static, r.v2.solar, r.v2.data.dates)
    qhat, info = SG.fold_qhat(r, fs, "R2", log=lambda m: None)
    fit_idx, es_idx, scored = L.fold_sets(r, "R2")
    assert info["qhat_provenance"] == "qhat_clean_stop" and info["stop_on"] == "fit_holdout"
    assert info["n_stop_sites"] + info["n_train_pool_sites"] == len(fit_idx)
    assert not set(np.flatnonzero(r.region == "R2")) & set(fit_idx)
    assert qhat.shape == (36, 420) and np.isfinite(qhat[scored]).mean() > 0.99
