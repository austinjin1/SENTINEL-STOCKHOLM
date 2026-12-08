# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Tests of GBM-hourly (`sentinel/models/sonde_r3/gbm_hourly.py`), on synthetic data only (CPU; no project data).

The synthetic world: 6 sites × 1,100 days, hourly files in a temporary directory, read by the production loaders
(`hx_data.load_hx_hourly`, `gbm_hourly.load_hourly_extra`), a daily `SondeDataV2` cube and one product.
- Site 1: turbidity starts on day 300. Its hourly and daily windows end on day 1030.
- Site 2: the DAILY temperature starts on day 200, so its daily window ends on day 930. The hourly window ends on 730.
- Site 3: no gage column, and 5 % of hours missing.
- Site 0: discharge is provisional on days 900–905.
- The product is missing for issue days 950–959 (past-weather mode).
"""

import dataclasses
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from sentinel.models.baselines.sonde_baselines import QUANTILES
from sentinel.models.sonde_r3 import gbm_hourly as G
from sentinel.models.sonde_r3 import templates as TPL
from sentinel.models.sonde_r3.hx_data import (
    HOURLY_INPUT_COLS,
    HOURLY_INPUTS,
    HX_VARS,
    LEADS_H,
    PRIMARY,
    HXTensors,
    load_hx_hourly,
)
from sentinel.models.sonde_v2 import gbm_resume as GR
from sentinel.models.sonde_v2 import nwp as NWP
from sentinel.models.sonde_v2.gbm_nwp import QLEVELS, GBMNWPConfig, SondeGBMNWP, qname

D0 = pd.Timestamp("2012-10-01")
T, S = 1100, 6
SITES = [f"{i:08d}" for i in range(1, S + 1)]
UTC = {s: (-5.0 if i % 2 else -6.0) for i, s in enumerate(SITES)}
FIT, ES, HELD = np.arange(4), np.array([4]), np.array([5])
DAILY_VARS = ["temp_c_mean", "spcond_uscm_mean", "do_mgl_mean", "discharge_cfs_mean", "turb_fnu_mean",
              "gage_ft_mean"]
TURB_START, DAILY_T_START, PROV, GAP = 300, 200, (900, 906), (950, 960)
F = NWP.F_IDX


def _quiet(*a, **k):
    pass


def _daily_mean(h):
    b = h.reshape(T, 24)
    n = np.isfinite(b).sum(1)
    return np.where(n > 0, np.where(np.isfinite(b), b, 0.0).sum(1) / np.maximum(n, 1), np.nan)


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    from scipy.signal import lfilter

    from sentinel.data.sonde_splits import SondeSplit
    from sentinel.models.sonde import common
    from sentinel.models.sonde.data import Cube
    from sentinel.models.sonde_v2 import prep as PR

    rng = np.random.default_rng(7)
    d = tmp_path_factory.mktemp("hourly_merged")
    hrs = np.arange(T * 24)
    doy = (D0 + pd.to_timedelta(hrs // 24, unit="D")).dayofyear.to_numpy()
    seas = np.cos(2 * np.pi * (doy - 200) / 365.25)
    diel = np.cos(2 * np.pi * (hrs % 24 - 15) / 24)
    raw, daily = {}, np.full((S, T, len(DAILY_VARS)), np.nan, np.float32)
    for i, s in enumerate(SITES):
        ar = lfilter([1.0], [1.0, -0.995], rng.normal(0, 0.05, (5, T * 24)), axis=1)
        temp = 13 + 8 * seas + 2 * diel + 3 * ar[0] + 0.5 * i
        v = {"temp_c_mean": temp, "do_mgl_mean": 14.6 - 0.33 * temp + 0.8 * diel + ar[1],
             "spcond_uscm_mean": 400 * np.exp(0.5 * ar[2]), "ph_median": 7.5 + 0.2 * diel + 0.3 * ar[3],
             "turb_fnu_mean": np.exp(1 + ar[4]), "discharge_cfs_mean": np.exp(4 - 2 * ar[2]),
             "gage_ft_mean": 2 - ar[2]}
        if i == 1:
            v["turb_fnu_mean"][:TURB_START * 24] = np.nan
        if i == 3:
            gone = rng.random(T * 24) < 0.05
            v = {k: np.where(gone, np.nan, x) for k, x in v.items()}
        raw[i] = v
        idx = (D0 + pd.to_timedelta(hrs, unit="h") - pd.Timedelta(hours=UTC[s])).tz_localize("UTC")
        cols = {}
        for u in HOURLY_INPUTS:
            if i == 3 and u == "gage_ft_mean":
                continue
            col, prov = HOURLY_INPUT_COLS[u]
            p = np.zeros(T * 24, bool)
            if i == 0 and u == "discharge_cfs_mean":
                p[PROV[0] * 24:PROV[1] * 24] = True
            cols[col], cols[prov] = v[u].astype(np.float32), p
        pd.DataFrame(cols, index=idx).to_parquet(d / f"{s}.parquet")
        for k, u in enumerate(DAILY_VARS):
            daily[i, :, k] = _daily_mean(v[u])
    daily[3, :, DAILY_VARS.index("gage_ft_mean")] = np.nan
    daily[2, :DAILY_T_START, DAILY_VARS.index("temp_c_mean")] = np.nan
    dates = pd.date_range(D0, periods=T, freq="D")
    cube = Cube(SITES, dates, list(DAILY_VARS), daily, np.zeros(daily.shape, bool))
    split = SondeSplit({s: "train" for s in SITES}, {s: f"B{i}" for i, s in enumerate(SITES)})
    static = pd.DataFrame({"lat": np.linspace(35, 45, S), "lon": np.linspace(-110, -80, S),
                           "huc2": ["01", "01", "02", "02", "03", "03"], "elev_m": np.linspace(10, 500, S),
                           "log_drain_area_km2": np.linspace(3, 7, S)}, index=SITES)
    data = PR.SondeDataV2(cube, None, None, np.array(["train"] * S), static, split,
                          {"temporary": True, "final": False}, {}, ("train", "val"), common.HORIZONS)
    PR.apply_reference_window_climatology(data)
    data.weather = rng.normal(size=(S, T, 6)).astype(np.float32)
    hx = load_hx_hourly(data, UTC, d)
    extra = G.load_hourly_extra(data, UTC, d)
    sd = np.cos(2 * np.pi * (dates.dayofyear.to_numpy() - 200) / 365.25)[None, :, None]
    prod = np.full((S, T, 7, len(NWP.FIELDS)), np.nan, np.float32)
    tmax = 18 + 10 * sd + rng.normal(0, 2, (S, T, 7))
    tmin = tmax - 8 - np.abs(rng.normal(0, 2, (S, T, 7)))
    prod[..., F["tmax_c"]], prod[..., F["tmin_c"]], prod[..., F["tmean_c"]] = tmax, tmin, (tmax + tmin) / 2
    prod[..., F["precip_mm"]] = np.abs(rng.normal(0, 3, (S, T, 7)))
    prod[..., F["srad_wm2"]] = 200 + 80 * sd + rng.normal(0, 20, (S, T, 7))
    prod[:, GAP[0]:GAP[1]] = np.nan
    hxt = HXTensors(SimpleNamespace(data=data), hx, static["lat"].to_numpy(), static["lon"].to_numpy(), UTC)
    hxt.set_raw_product("real", prod)
    rows = tuple(hxt.train_rows(x, 0, T) for x in (FIT, ES, HELD))
    return SimpleNamespace(data=data, hx=hx, extra=extra, hxt=hxt, prod=prod, raw=raw, dir=d, rows=rows)


def _features_with(world, edit):
    """HourlyFeatures over copies of the hourly arrays, with ``edit(x, extra)`` applied."""
    hx = dataclasses.replace(world.hx, x=world.hx.x.copy())
    extra = world.extra.copy()
    edit(hx.x, extra)
    hxt = HXTensors(SimpleNamespace(data=world.data), hx, world.hxt.lat, world.hxt.lon, UTC)
    hxt.set_raw_product("real", world.prod)
    return G.HourlyFeatures(hxt, extra)


def _cfg(name, **kw):
    """The declared configuration on the CPU, with few rounds (unit tests only)."""
    base = {"device": "cpu", "num_threads": 2, "max_rounds": 30, "early_stopping_rounds": 5, "es_max_rows": 250}
    return dataclasses.replace(G.hourly_config(name), **{**base, **kw})


def _fit(m, v, lead, world, store, config, **kw):
    fit, es, _ = world.rows
    return m.fit_var_lead(v, lead, fit_rows=fit, es_rows=es, use="real", store_root=store, config=config,
                          log=_quiet, **kw)


# ----------------------------------------------------------------------------------------------- loader

def test_load_hourly_extra_model_space_provisional_and_reserved(world, monkeypatch):
    ext = world.extra
    assert ext.shape == (S, T * 24, 2) and ext.dtype == np.float32
    np.testing.assert_allclose(ext[2, :, 0], np.log(world.raw[2]["discharge_cfs_mean"] + 0.01), rtol=1e-5)
    np.testing.assert_allclose(ext[2, :, 1], world.raw[2]["gage_ft_mean"], rtol=1e-5)
    assert np.isnan(ext[0, PROV[0] * 24:PROV[1] * 24, 0]).all()             # provisional hours dropped
    assert np.isfinite(ext[0, (PROV[0] - 1) * 24:PROV[0] * 24, 0]).all()
    assert np.isnan(ext[3, :, 1]).all()                                       # no gage column at site 3
    np.testing.assert_allclose(world.hx.x[1, :, 0], world.raw[1]["temp_c_mean"], rtol=1e-5)   # same hour axis
    monkeypatch.setattr(G, "exclude_reserved", lambda s: [x for x in s if x != SITES[5]])
    ext2 = G.load_hourly_extra(world.data, UTC, world.dir)                   # every loader calls reserved (§5.1)
    assert np.isnan(ext2[5]).all() and np.array_equal(ext2[:5], ext[:5], equal_nan=True)


# ----------------------------------------------------------------------------------------------- features

def test_hourly_context_values_and_nan_rules(world):
    jt = HX_VARS.index("temp_c_mean")
    r = 10 + 0.5 * np.arange(48)                    # k = hours since 00:00 of day d − 1
    days = (1000, 1010, 1020, 1030)

    def edit(x, extra):
        for t in days:
            x[0, (t - 1) * 24:(t + 1) * 24, jt] = r
            extra[0, (t - 1) * 24:(t + 1) * 24, 0] = 3 + 0.1 * np.arange(48)
        x[0, 1010 * 24:1010 * 24 + 5, jt] = np.nan            # day d: 19 observed hours
        x[0, 1009 * 24 + 10:1009 * 24 + 14, jt] = np.nan       # day d − 1: 20 observed hours
        x[0, 1020 * 24 + 20:1020 * 24 + 23, jt] = np.nan       # last 6 h: hours 18, 19 and 23 observed
        x[0, 1030 * 24 + 19:1030 * 24 + 24, jt] = np.nan       # last 6 h: hour 18 only; last hour missing

    fe = _features_with(world, edit)
    ti = np.array(days)
    si = np.zeros_like(ti)
    X, _ = fe.table("do_mgl_mean", 6, si, ti, use="real")

    def c(s, u="temp_c_mean"):
        return X[f"h_{u}_{s}"].to_numpy(float)

    assert c("last")[0] == r[47] and c("same_d0")[0] == r[24 + 5] and c("same_d1")[0] == r[5]   # hod 5 at 6 h
    assert c("mean_d0")[0] == pytest.approx(r[24:].mean()) and (c("min_d0")[0], c("max_d0")[0]) == (r[24], r[47])
    assert c("mean_d1")[0] == pytest.approx(r[:24].mean()) and (c("min_d1")[0], c("max_d1")[0]) == (r[0], r[23])
    assert c("amp_d0")[0] == pytest.approx(r[47] - r[24]) and c("slope6")[0] == pytest.approx(0.5)
    month = (D0 + pd.Timedelta(days=1000)).month - 1
    assert c("anom_last")[0] == pytest.approx(r[47] - world.hx.clim_mean[0, jt, 23, month], rel=1e-6)
    assert np.isnan([c("mean_d0")[1], c("min_d0")[1], c("max_d0")[1], c("amp_d0")[1]]).all()     # < 20 hours
    assert c("mean_d1")[1] == pytest.approx(np.r_[r[:10], r[14:24]].mean()) and c("max_d1")[1] == r[23]
    assert c("slope6")[2] == pytest.approx(0.5) and np.isnan(c("slope6")[3])                     # 3 points vs 2
    assert np.isnan(c("last")[3]) and np.isnan(c("anom_last")[3]) and c("same_d0")[3] == r[29]
    # discharge comes from the extra series; discharge and gage have no hourly climatology, so no anomaly column
    assert c("last", "discharge_cfs_mean")[0] == pytest.approx(3 + 4.7, rel=1e-6)
    assert c("slope6", "discharge_cfs_mean")[0] == pytest.approx(0.1, rel=1e-4)
    assert "h_discharge_cfs_mean_anom_last" not in X and "h_gage_ft_mean_anom_last" not in X
    X24, _ = fe.table("do_mgl_mean", 24, si, ti, use="real")                  # target hour 23: same as last
    np.testing.assert_array_equal(X24["h_temp_c_mean_same_d0"], X24["h_temp_c_mean_last"])
    # NaN propagation: no gage at site 3; discharge provisional on days 901–902 at site 0
    Xn, _ = G.build_features(world.hxt, world.extra, "temp_c_mean", 12, [3, 0], [1000, 902], use="real")
    assert Xn.filter(like="h_gage_ft_mean_").iloc[0].isna().all()
    assert Xn.filter(like="h_discharge_cfs_mean_").iloc[1].isna().all()
    assert np.isfinite(Xn["h_temp_c_mean_last"].iloc[1]) and np.isfinite(Xn["h_gage_ft_mean_last"].iloc[1])


def test_v24_blanking_hourly_and_daily(world):
    fe = G.HourlyFeatures(world.hxt, world.extra)
    si, ti = np.array([1, 1, 2, 2]), np.array([900, 1050, 800, 950])
    X, bl = fe.table("temp_c_mean", 12, si, ti, use="real")
    assert world.hx.ref_end_day[1, HX_VARS.index("turb_fnu_mean")] == TURB_START + 730
    a = X["h_turb_fnu_mean_anom_last"].to_numpy(float)
    assert np.isnan(a[0]) and np.isfinite(X["h_turb_fnu_mean_last"].iloc[0]) and np.isfinite(a[1])
    d = X["anom0_turb_fnu_mean"].to_numpy(float)                            # daily context anomaly (stamped rule)
    assert np.isnan(d[0]) and np.isfinite(d[1])
    # site 2: the target's own daily-climatology columns are blanked before its DAILY window end (930); its hourly
    # anomaly and raw daily levels are not (the hourly window ended on 730)
    assert X[list(G.TARGET_CLIM_COLS)].iloc[2].isna().all() and X[list(G.TARGET_CLIM_COLS)].iloc[3].notna().all()
    assert np.isfinite(X["last"].iloc[2]) and np.isfinite(X["h_temp_c_mean_anom_last"].iloc[2])
    assert bl["blanked_per_variable"] == {"hourly": {"turb_fnu_mean": 1},
                                          "daily": {"temp_c_mean": 1, "turb_fnu_mean": 1}}
    assert bl["n_rows"] == 4 and bl["n_rows_blanked"] == 2 and bl["n_cells_blanked"] == 2 + len(G.TARGET_CLIM_COLS)
    # as a context variable of DO, site 2's temperature anomaly is blanked by the stamped predicate
    Xd, bd = fe.table("do_mgl_mean", 12, si, ti, use="real")
    assert np.isnan(Xd["anom0_temp_c_mean"].iloc[2]) and Xd[list(G.TARGET_CLIM_COLS)].iloc[2].notna().all()
    assert bd["blanked_per_variable"]["daily"] == {"temp_c_mean": 1, "turb_fnu_mean": 1}


def test_targets_are_the_network_labels(world):
    fe = G.HourlyFeatures(world.hxt, world.extra)
    si = np.r_[world.rows[0][0], 0, 0]
    ti = np.r_[world.rows[0][1], 700, T - 1]                 # issue before the window rule; target past the axis
    world.hxt.set_scale_floor(world.rows[0])                  # F1: the network labels use the floored scale
    ht = world.hxt.hourly_targets(si[:-1], ti[:-1])
    for v in PRIMARY:
        j = HX_VARS.index(v)
        for k, lead in enumerate(LEADS_H):
            a, cm, cs, ok = fe.targets(v, lead, si, ti)
            assert not ok[-2] and not ok[-1] and np.isfinite(cm[-1])
            yh = ht["yh"][:, k, j]
            assert np.array_equal(ok[:-1], np.isfinite(yh)) and ok.sum() > 1000
            sd = np.maximum(cs, world.hxt.sd_floor[j])
            np.testing.assert_allclose((a / sd)[:-1][ok[:-1]], yh[ok[:-1]], rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(cm[:-1][ok[:-1]], ht["yh_cm"][ok[:-1], k, j], rtol=1e-6)


def test_forecasts_target_hour_forcing_calendar_and_daily_block(world):
    fe = G.HourlyFeatures(world.hxt, world.extra)
    si = np.array([0, 1, 2, 3, 4, 5, 0])
    ti = np.array([1035, 1040, 1000, 1050, 1060, 955, T - 9])
    p, ff = world.prod[si, ti], world.hxt.forecast_forcing(si, ti, "real")
    hxt = world.hxt
    day0 = world.data.cube.dates[ti] + pd.Timedelta(days=1)
    doy = (day0.dayofyear.to_numpy()[:, None] + np.arange(4)[None, :] - 1) % 365 + 1
    lat, lon, tz = hxt.lat[si], hxt.lon[si], hxt.tz[si]
    rise = TPL.sunrise_hour(lat[:, None], lon[:, None], doy, tz[:, None])
    # §5.3: day 4's Tmin closes day 3's evening; only the first 72 hours are used
    tair = TPL.hourly_temperature(p[:, :4, F["tmax_c"]], p[:, :4, F["tmin_c"]], rise)[:, :72]
    swh = TPL.hourly_shortwave(p[:, :4, F["srad_wm2"]], lat, lon, doy, tz)[:, :72]
    prate = TPL.hourly_precip(p[:, :4, F["precip_mm"]])[:, :72]
    saved = world.prod[si, ti, 3, F["tmin_c"]].copy()
    world.prod[si, ti, 3, F["tmin_c"]] = saved - 5.0                    # only day 4's Tmin changes
    ff4 = world.hxt.forecast_forcing(si, ti, "real")
    world.prod[si, ti, 3, F["tmin_c"]] = saved
    ok4 = np.isfinite(saved)
    assert np.allclose(ff4[ok4, :63, 0], ff[ok4, :63, 0])              # before 15:00 of day 3: unchanged ...
    assert (ff4[ok4, 71, 0] < ff[ok4, 71, 0]).all()                    # ... the last evening hour follows day 4's Tmin
    gap = ti == 955
    for lead in LEADS_H:
        X, _ = fe.table("temp_c_mean", lead, si, ti, use="real")
        K = G.lead_days(lead)
        assert list(X.columns[:82]) == G.hourly_columns() and len(G.hourly_columns()) == 7 * 11 + 5
        assert [c for c in X.columns if c.startswith("nwp_")] == G.forecast_columns(lead)
        assert tuple(X.columns[-5:]) == G.CALENDAR_COLUMNS
        for k in range(1, 4):                                   # the days d + 1 … target day, and no later one
            assert (f"nwp_tmax_l{k}" in X) == (k <= K) and (f"nwp_srad_l{k}" in X) == (k <= K)
        for k in range(K):
            for name, f in G.FC_FIELDS:
                np.testing.assert_array_equal(X[f"nwp_{name}_l{k + 1}"], p[:, k, F[f]])
        dd = np.maximum(p[~gap, :K, F["tmean_c"]], 0.0)
        np.testing.assert_allclose(X["nwp_dd_cum"][~gap], dd.sum(1), rtol=1e-5)
        np.testing.assert_allclose(X["nwp_dd_ew"][~gap], (dd * 0.7 ** (K - 1 - np.arange(K))).sum(1), rtol=1e-5)
        # §5.3 templates at the target hour, untransformed ...
        np.testing.assert_allclose(X["nwp_tair_hour"], tair[:, lead - 1], rtol=1e-6)
        np.testing.assert_allclose(X["nwp_sw_hour"], swh[:, lead - 1], rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(X["nwp_prate_hour"], prate[:, lead - 1], rtol=1e-6)
        # ... equal to what the networks get from HXTensors.forecast_forcing (after its transforms)
        av = ff[:, lead - 1, 7] > 0
        assert av.sum() == (~gap).sum()
        np.testing.assert_allclose(((X["nwp_tair_hour"] - 10) / 10)[av], ff[av, lead - 1, 0], atol=1e-5)
        np.testing.assert_allclose((X["nwp_sw_hour"] / 300)[av], ff[av, lead - 1, 1], atol=1e-5)
        np.testing.assert_allclose(np.log1p(X["nwp_prate_hour"])[av], ff[av, lead - 1, 2], atol=1e-5)
        # past-weather rows: NaN (never 0) and availability 0
        assert X.loc[gap, [c for c in G.forecast_columns(lead) if "avail" not in c]].isna().all().all()
        assert (X.loc[gap, ["nwp_avail_t", "nwp_avail_p"]] == 0).all().all()
        assert (X.loc[~gap, ["nwp_avail_t", "nwp_avail_p"]] == 1).all().all()
        # calendar of the target
        hod = (lead - 1) % 24
        np.testing.assert_allclose(X["tgt_hod_sin"], np.sin(2 * np.pi * (hod + 0.5) / 24), rtol=1e-6)
        dt = world.data.cube.dates[ti] + pd.Timedelta(days=K)
        np.testing.assert_allclose(X["tgt_doy_sin"], np.sin(2 * np.pi * (dt.dayofyear.to_numpy() - 1) / 365.25),
                                   rtol=1e-5, atol=1e-6)
        if K == 1:                                               # horizon-1 daily block: same day
            np.testing.assert_array_equal(X["tgt_doy_sin"], X["doy_sin"])
    # the daily block is the stamped GBM-NWP table at h = 1 (rows here are not blanked)
    m = SondeGBMNWP(GBMNWPConfig(), horizons=(1,))
    fb = m._builder(world.data)
    blocks = {**fb.target_block("temp_c_mean"), **fb.context_block(exclude="temp_c_mean"),
              **fb.weather_block(world.data.weather)}
    ref = fb.table("temp_c_mean", si, ti, 1, blocks=blocks)
    pd.testing.assert_frame_equal(X[list(ref.columns)], ref)
    assert {"last", "anom_mean30", "anom0_do_mgl_mean", "logq", "precip_sum7", "clim_tgt", "lat", "huc2"} <= set(X)
    assert isinstance(X["huc2"].dtype, pd.CategoricalDtype)
    assert not {"nwp_tmean_l1", "nwp_p_sum", "nwp_tmean_target", "det_day_length", "det_clearsky_sw"} & set(X)


# ----------------------------------------------------------------------------------------------- GBM

def test_q19_fit_records_and_forecasts(world, tmp_path):
    fe = G.HourlyFeatures(world.hxt, world.extra)
    m = G.GBMHourly(fe, _cfg("Q19"))
    out = _fit(m, "temp_c_mean", 24, world, tmp_path, "Q19")
    fit = world.rows[0]
    _, _, _, ok = fe.targets("temp_c_mean", 24, *fit)
    assert out["n_fit"] == out["n_fit_total"] == ok.sum() and out["max_fit_rows"] is None   # never subsampled
    assert out["fit_rows_sha256"] == GR.array_sha(fit[0][ok], fit[1][ok])
    assert out["fit_rows_in_sha256"] == GR.array_sha(*fit) and out["n_fit_rows_in"] == fit[0].size
    assert out["n_es"] == 250 < out["n_es_total"] and out["es_sites"] == 1 and out["fit_sites"] == 4
    assert pd.Timestamp(out["fit_target_max"]) <= world.data.cube.dates[-1] + pd.Timedelta(hours=23)
    assert len(out["rounds"]) == 19 and list(out["boosters"]) == [qname(a) for a in QUANTILES]
    assert all(b["device"] == "cpu" and b["fitted_for_config"] == "Q19" for b in out["boosters"].values())
    assert 0 <= out["es_cov90"] <= 1 and out["columns"] == m.feature_columns[("temp_c_mean", 24)]
    d = tmp_path / "temp_c_mean" / "l24"
    assert {f.name for f in d.glob("q*.txt")} == {f"{qname(a)}.txt" for a in QUANTILES}
    rec = json.loads((d / "unit__Q19.json").read_text())
    assert rec["columns"] == out["columns"] and rec["fit_rows_sha256"] == out["fit_rows_sha256"]
    assert rec["processes"][0]["end"] == "complete" and rec["lead_h"] == 24 and rec["settings"]["max_bin"] == 255
    meta = json.loads((d / "q50.json").read_text())
    assert meta["rounds_run"] >= meta["best_iteration"] >= 1 and meta["file_vs_fitted_max_abs_diff"] == 0.0
    hs, ht = world.rows[2]
    q = m.predict("temp_c_mean", 24, hs, ht, use="real")
    assert q.shape == (hs.size, 19) and q.dtype == np.float32
    assert np.isfinite(q).all() and (np.diff(q, axis=1) >= 0).all()                   # sorted quantiles
    a, cm, _, okh = fe.targets("temp_c_mean", 24, hs, ht)
    y = a + cm
    assert np.nanmean(np.abs(y - q[:, 9])[okh]) < np.nanmean(np.abs(a)[okh])          # beats climatology
    qn = m.predict("temp_c_mean", 24, [5, 5], [700, 1000], use="real")              # issue rule: 700 < 772
    assert np.isnan(qn[0]).all() and np.isfinite(qn[1]).all()


def test_q_reuses_the_q19_boosters(world, tmp_path):
    fe = G.HourlyFeatures(world.hxt, world.extra)
    o19 = _fit(G.GBMHourly(fe, _cfg("Q19")), "do_mgl_mean", 6, world, tmp_path, "Q19")
    cfg7 = _cfg("Q")
    proc = GR.GBMProcess("adhoc", "test", cfg7, log=_quiet)
    m7 = G.GBMHourly(fe, cfg7)
    o7 = _fit(m7, "do_mgl_mean", 6, world, tmp_path, "Q", process=proc)
    assert len(proc.loaded) == 7 and not proc.fitted                                   # read, not refitted
    assert [b["fitted_for_config"] for b in o7["boosters"].values()] == ["Q19"] * 7
    assert o7["rounds"] == [o19["boosters"][qname(a)]["best_iteration"] for a in QLEVELS]
    q = m7.predict("do_mgl_mean", 6, *world.rows[2], use="real")
    assert q.shape[1] == 19 and np.isfinite(q).all() and (np.diff(q, axis=1) >= 0).all()


def test_resume_reads_every_booster_and_refits_nothing(world, tmp_path):
    fe = G.HourlyFeatures(world.hxt, world.extra)
    cfg = _cfg("Q")
    m1 = G.GBMHourly(fe, cfg)
    out1 = _fit(m1, "spcond_uscm_mean", 48, world, tmp_path / "s", "Q")
    q1 = m1.predict("spcond_uscm_mean", 48, *world.rows[2], use="real")
    proc = GR.GBMProcess("adhoc", "test", cfg, log=_quiet)
    m2 = G.GBMHourly(fe, cfg)
    out2 = _fit(m2, "spcond_uscm_mean", 48, world, tmp_path / "s", "Q", process=proc)
    assert len(proc.loaded) == 7 and not proc.fitted and out2["rounds"] == out1["rounds"]
    assert np.array_equal(m2.predict("spcond_uscm_mean", 48, *world.rows[2], use="real"), q1)
    rec = json.loads((tmp_path / "s" / "spcond_uscm_mean" / "l48" / "unit__Q.json").read_text())
    assert [p["end"] for p in rec["processes"]] == ["complete", "complete"]
    # booster-level resume: a process that may not start the 4th booster stops; the same call continues
    pa = GR.GBMProcess("adhoc", "test", cfg, log=_quiet)
    inner, n = pa.before_booster, []

    def before(what):
        if len(n) >= 3:
            raise GR.ProcessBudgetReached(what)
        n.append(what)
        inner(what)

    pa.before_booster = before
    with pytest.raises(GR.ProcessBudgetReached):
        _fit(G.GBMHourly(fe, cfg), "spcond_uscm_mean", 48, world, tmp_path / "r", "Q", process=pa)
    assert len(list((tmp_path / "r" / "spcond_uscm_mean" / "l48").glob("q*.json"))) == 3
    rec = json.loads((tmp_path / "r" / "spcond_uscm_mean" / "l48" / "unit__Q.json").read_text())
    assert rec["processes"][0]["end"] == "budget" and rec["processes"][0]["next_booster"] == "q50"
    pb = GR.GBMProcess("adhoc", "test", cfg, log=_quiet)
    m3 = G.GBMHourly(fe, cfg)
    _fit(m3, "spcond_uscm_mean", 48, world, tmp_path / "r", "Q", process=pb)
    assert len(pb.loaded) == 3 and len(pb.fitted) == 4
    assert np.array_equal(m3.predict("spcond_uscm_mean", 48, *world.rows[2], use="real"), q1)
    # a unit of other rows, seed or settings is a hard error, never a silent refit
    with pytest.raises(GR.ResumeError):
        _fit(G.GBMHourly(fe, dataclasses.replace(cfg, seed=1)), "spcond_uscm_mean", 48, world, tmp_path / "s", "Q")


def test_ls_mode_and_predict_all(world, tmp_path):
    fe = G.HourlyFeatures(world.hxt, world.extra)
    m = G.GBMHourly(fe, _cfg("LS"))
    outs = {(v, ld): _fit(m, v, ld, world, tmp_path, "LS") for ld in LEADS_H for v in PRIMARY}
    o = outs[("do_mgl_mean", 72)]
    assert set(o["boosters"]) == {"ls_loc", "ls_scale"} and o["n_residual_rows"] == o["n_es"] == 250
    fl = o["scale_floor"]
    j = HX_VARS.index("do_mgl_mean")
    assert fl["n_used"] == 4 and fl["value"] == pytest.approx(0.05 * np.nanmedian(world.hx.clim_sd[FIT, j]))
    hs, ht = world.rows[2]
    P = m.predict_all(hs, ht, use="real")
    assert P.shape == (hs.size, 5, 3, 19) and np.isfinite(P).all() and (np.diff(P, axis=-1) >= 0).all()
    np.testing.assert_array_equal(P[:, LEADS_H.index(48), PRIMARY.index("spcond_uscm_mean")],
                                  m.predict("spcond_uscm_mean", 48, hs, ht, use="real"))
    m.drop("temp_c_mean", 6)
    with pytest.raises(KeyError):
        m.predict_all(hs, ht, use="real")


def test_skipped_unit_and_guards(world, tmp_path):
    fe = G.HourlyFeatures(world.hxt, world.extra)
    fit, es, held = world.rows
    few = (fit[0][:500], fit[1][:500])                                     # < 1,000 fit rows: skipped, recorded
    m = G.GBMHourly(fe, _cfg("Q"))
    o = m.fit_var_lead("temp_c_mean", 12, fit_rows=few, es_rows=es, use="real", store_root=tmp_path, config="Q",
                       log=_quiet)
    assert o["skipped"] and json.loads((tmp_path / "temp_c_mean" / "l12" / "unit__Q.json").read_text())["skipped"]
    assert np.isnan(m.predict("temp_c_mean", 12, *held, use="real")).all()
    kw = {"fit_rows": fit, "es_rows": es, "use": "real", "config": "Q19", "log": _quiet}
    with pytest.raises(ValueError, match="G-2"):
        G.GBMHourly(fe, _cfg("Q19", max_fit_rows=1000))
    with pytest.raises(ValueError, match="threads"):
        G.GBMHourly(fe, _cfg("Q19", num_threads=8))
    with pytest.raises(ValueError, match="GPU lock"):                     # a GPU fit needs the driver's process
        G.GBMHourly(fe, _cfg("Q19", device="gpu")).fit_var_lead("temp_c_mean", 6, **kw)
    with pytest.raises(ValueError, match="§6"):
        G.GBMHourly(fe, _cfg("Q19")).fit_var_lead("temp_c_mean", 6, **{**kw, "es_rows": fit})
    with pytest.raises(ValueError, match="declares"):
        G.GBMHourly(fe, _cfg("Q19")).fit_var_lead("temp_c_mean", 6, **{**kw, "config": "Q"})
    with pytest.raises(ValueError, match="PRIMARY"):
        G.GBMHourly(fe, _cfg("Q19")).fit_var_lead("turb_fnu_mean", 6, **kw)
    with pytest.raises(ValueError, match="lead"):
        G.GBMHourly(fe, _cfg("Q19")).fit_var_lead("temp_c_mean", 36, **kw)
    with pytest.raises(ValueError, match="perfect-prog"):                # §6: never the perfect-prog sample
        G.GBMHourly(fe, _cfg("Q19")).fit_var_lead("temp_c_mean", 6, **{**kw, "use": "train"})
    with pytest.raises(ValueError, match="perfect-prog"):
        m.predict("temp_c_mean", 12, *held, use="train")
    with pytest.raises(KeyError):
        fe.table("temp_c_mean", 6, *held, use="pp")                      # no product registered under that use


def test_chunking_does_not_change_the_table(world, monkeypatch):
    fe = G.HourlyFeatures(world.hxt, world.extra)
    si, ti = world.rows[0]
    X1, b1 = fe.table("do_mgl_mean", 48, si, ti, use="real")
    monkeypatch.setattr(G, "CHUNK_ROWS", 97)
    X2, b2 = fe.table("do_mgl_mean", 48, si, ti, use="real")
    pd.testing.assert_frame_equal(X1, X2)
    assert GR.frame_sha(X1) == GR.frame_sha(X2) and b1 == b2 and b1["n_rows"] == si.size


def test_declared_recipe_and_gpu_settings():
    """The frozen recipe (G-5) and GPU device settings (G-6) come from the stamped declaration."""
    c = G.hourly_config("Q19")
    assert (c.learning_rate, c.max_rounds, c.early_stopping_rounds, c.num_leaves, c.min_data_in_leaf,
            c.feature_fraction, c.bagging_fraction, c.bagging_freq, c.lambda_l2, c.max_bin, c.num_threads,
            c.es_max_rows, c.seed, c.device, c.max_fit_rows, c.quantile_mode, c.quantile_levels) == (
        0.05, 2000, 100, 63, 200, 0.8, 0.8, 1, 1.0, 255, 6, 400_000, 0, "gpu", None, "quantile", 19)
    assert G.hourly_config("Q").quantile_levels == 7 and G.hourly_config("LS").quantile_mode == "location_scale"
    assert G.hourly_config("Q19", seed=2).seed == 2
    p = SondeGBMNWP(c)._params()
    assert p["device_type"] == "gpu" and p["gpu_use_dp"] is False and "force_row_wise" not in p
    with pytest.raises(KeyError):
        G.hourly_config("C1")
