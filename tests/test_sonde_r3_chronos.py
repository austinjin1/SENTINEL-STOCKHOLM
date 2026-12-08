# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Tests of the hourly Chronos-2 zero-shot wrappers (synthetic data and a fake pipeline; no model download)."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from sentinel.models.sonde_r3 import chronos_h3 as C
from sentinel.models.sonde_r3.hx_data import HX_VARS, HXHourly

S, T = 2, 60
LEVELS21 = [0.01] + [round(0.05 * k, 2) for k in range(1, 20)] + [0.99]


def _hxt(seed=0):
    r = np.random.default_rng(seed)
    V = len(HX_VARS)
    x = r.normal(size=(S, T * 24, V)).astype(np.float32)
    x[1, :, 1] = np.nan                                             # site 1 never measures SC
    cm = r.normal(size=(S, V, 24, 12)).astype(np.float32)
    hx = HXHourly(d0=pd.Timestamp("2015-01-01"), T=T, x=x, clim_mean=cm, clim_sd=np.ones_like(cm),
                  ref_end_day=np.full((S, V), 20), has=np.ones(S, bool))
    w = r.normal(size=(S, T, 6)).astype(np.float32)
    w[..., 1] += 15.0
    w[..., 3] = np.abs(w[..., 3]) * 100

    def forecast_forcing(si, ti, use):
        f = np.ones((si.size, 72, 8), np.float32)
        f[:, 48:, 7] = 0.0                                          # lead day 3 unavailable
        return f
    return SimpleNamespace(hx=hx, ten=SimpleNamespace(data=SimpleNamespace(weather=w)),
                           dates=pd.date_range("2015-01-01", periods=T, freq="D"), lat=np.array([40.0, 35.0]),
                           lon=np.array([-90.0, -100.0]), tz=np.array([-6.0, -6.0]),
                           forecast_forcing=forecast_forcing)


def test_uni_multi_cov_rows_and_v24():
    h = _hxt()
    si, ti = np.array([0, 1, 0]), np.array([30, 30, 15])           # row 2: issue before the window end (V24)
    uni = C.build_inputs(h, si, ti, 0, "uni")
    assert uni[0]["context"].shape == (1, 336) and uni[0]["n_covariates"] == 0
    mul = C.build_inputs(h, si, ti, 0, "multi")
    V = len(HX_VARS)
    assert mul[0]["n_targets"] == V and mul[0]["n_covariates"] == V           # every variable + its climatology
    assert mul[1]["n_targets"] == V - 1                                       # SC absent at site 1
    assert mul[2]["n_covariates"] == 0                                        # V24: no climatology before window end
    assert torch.isnan(mul[0]["future_covariates"][:V]).all()                 # target rows carry no future values
    cov = C.build_inputs(h, si, ti, 0, "cov")
    assert cov[0]["n_covariates"] == V + 6 and cov[0]["context"].shape == (2 * V + 6, 336)
    f = cov[0]["future_covariates"]
    assert torch.isnan(f[2 * V, 48:]).all() and not torch.isnan(f[2 * V, :48]).any()   # unavailable lead day → NaN
    assert not torch.isnan(f[2 * V + 3:]).any()                                         # deterministic rows


def test_past_forcing_never_uses_same_day_weather():
    h = _hxt()
    pf = C.past_forcing(h, np.array([0]), np.array([30]))
    assert pf.shape == (1, 336, 3)
    assert np.isnan(pf[0, -24:]).all() and np.isfinite(pf[0, :-24]).all()     # day ti: not yet published
    h2 = _hxt()
    h2.ten.data.weather[0, 31:] = 99.0                                         # weather of day ≥ 30 (index ≥ 31)
    assert np.allclose(np.nan_to_num(C.past_forcing(h2, np.array([0]), np.array([30]))), np.nan_to_num(pf))


class FakePipe:
    quantiles = LEVELS21

    def predict(self, inputs, prediction_length, batch_size, context_length):
        out = []
        for x in inputs:
            k = x["n_targets"]
            q = torch.tensor(LEVELS21)[None, :, None] * torch.arange(1, prediction_length + 1)[None, None, :]
            out.append(q.repeat(k, 1, 1))
        return out


def test_predict_selects_leads_levels_and_sorts():
    h = _hxt()
    si, ti = np.array([0, 1]), np.array([30, 30])
    q = C.predict(FakePipe(), h, si, ti, 1, "uni")                             # SC: site 1 has no context
    assert q.shape == (2, 5, 19) and np.isnan(q[1]).all()
    assert np.all(np.diff(q[0], axis=-1) >= 0)
    assert np.isclose(q[0, 0, 9], 0.5 * 6) and np.isclose(q[0, 4, 0], 0.05 * 72)       # lead 6 h median, lead 72 h q05


def test_select_sorts_crossed_quantiles():
    pred = np.tile(np.linspace(1.0, 0.0, 21)[:, None], (1, 72))                 # every level crossed
    q = C.select(pred, LEVELS21)
    assert q.shape == (5, 19) and np.all(np.diff(q, axis=-1) >= 0)
