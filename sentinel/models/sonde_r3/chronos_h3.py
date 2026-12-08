# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Chronos-2 zero-shot references on track M1-H3 (`docs/preregistration/sonde_round3_amendment.md` §4.5, §2.7).

**Model and API.** `amazon/chronos-2` (Apache-2.0), `chronos-forecasting` 2.3.2 in `sentinel2`, unchanged.
- It is loaded with the stamped `sonde.chronos.load_pipeline` (fp32; local Hugging Face cache).
- Inputs are given in the PreparedInput form of the stamped `ChronosForecaster.prepared_inputs`:
  - `context` rows = [targets | covariates];
  - `future_covariates` = NaN on target rows;
  - plus `n_targets`, `n_covariates`, `n_future_covariates`.
- The target is always row 0, so its forecast is output row 0.

**Hourly framing (§4.5).**
- Context: the 336 hours before issue (days d − 13 … d), in model space (the stamped `to_model_space`; NaN is
  missing and is handled natively). Prediction length: 72 hours.
- Scored: the five lead hours (6, 12, 24, 48, 72 h) and our 19 levels (0.05 … 0.95), a subset of Chronos-2's 21
  levels, taken directly and sorted.

**Modes.**
- **`uni`:** the target series alone.
- **`multi`:** as stamped. Every co-located HX variable with ≥ 1 value in the context is a target of the group
  (each acts as a past covariate for the others). Each such variable's hourly reference climatology is a
  known-future covariate (hour × month mean, past 336 h and future 72 h), deterministic at issue.
  - V24: a variable's climatology covariate is included only if the issue day is on or after its reference-window
    end.
- **`cov` (Chronos-2-cov ZS):** `multi` plus the §5.3 hourly forcing as known-future covariates, in the scaled
  units of `fc_h`:
  - air temperature, shortwave and precipitation;
  - hour-of-day sin/cos and sin(solar elevation), which are deterministic;
  - future 72 h: the product registered for the use (`HXTensors.forecast_forcing`), NaN where the lead's forecast
    is unavailable;
  - past 336 h: the same templates applied to the OBSERVED daily weather (`data.weather`, published with a 1-day
    lag).
  - Day t's weather sits at index t + 1, so for issue day d it is available for days d − 13 … d − 1. Day d's hours
    are NaN: never same-day weather.

The fine-tuned member (Chronos-2-cov FT, §8) is part of the secondary arm E2-H, which runs after S-1. It is not in
this module.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import templates as TPL
from .hx_data import HX_VARS, LEADS_H, H_FC, _clim_at

CTX_H = 336
MODES = ("uni", "multi", "cov")
LEVELS = [round(0.05 * k, 2) for k in range(1, 20)]


def past_forcing(hxt, si: np.ndarray, ti: np.ndarray) -> np.ndarray:
    """(B, 336, 3) observed hourly [air T, SW, P] for days ti − 13 … ti in fc_h's scaled units; NaN where
    unavailable (always on day ti: 1-day publication lag)."""
    w = hxt.ten.data.weather                                                     # (S, T, W): index t = day t − 1
    days = ti[:, None] + np.arange(-13, 1)[None, :]                               # (B, 14)
    idx = days + 1
    ok = (idx <= ti[:, None]) & (idx >= 0) & (idx < w.shape[1])
    wd = np.where(ok[..., None], w[si[:, None], np.clip(idx, 0, w.shape[1] - 1)], np.nan)
    prc, tmax, tmin, sw = wd[..., 0], wd[..., 1], wd[..., 2], wd[..., 3]
    doy = pd.DatetimeIndex(hxt.dates[np.clip(days, 0, len(hxt.dates) - 1).ravel()]).dayofyear.to_numpy().reshape(
        days.shape)
    lat, lon, tz = hxt.lat[si][:, None], hxt.lon[si][:, None], hxt.tz[si][:, None]
    rise = TPL.sunrise_hour(lat, lon, doy, tz)
    tair = TPL.hourly_temperature(tmax, tmin, rise)
    swh = TPL.hourly_shortwave(sw, hxt.lat[si], hxt.lon[si], doy, hxt.tz[si])
    ph = TPL.hourly_precip(prc)
    return np.stack([(tair - 10.0) / 10.0, swh / 300.0, np.log1p(np.maximum(ph, 0))], -1).astype(np.float32)


def known_hourly(hxt, si: np.ndarray, ti: np.ndarray, start: int, n: int) -> np.ndarray:
    """(B, n, 3) hour-of-day sin/cos and sin(solar elevation) for hours (ti + 1)·24 + start … + n − 1."""
    hrs = (ti[:, None] + 1) * 24 + start + np.arange(n)[None, :]
    day = np.clip(hrs // 24, 0, len(hxt.dates) - 1)
    doy = pd.DatetimeIndex(hxt.dates[day.ravel()]).dayofyear.to_numpy().reshape(day.shape)
    hod = hrs % 24 + 0.5
    elev = TPL.solar_elevation(hxt.lat[si][:, None], hxt.lon[si][:, None], doy, hod, hxt.tz[si][:, None])
    ang = 2 * np.pi * hod / 24
    return np.stack([np.sin(ang), np.cos(ang), np.sin(elev)], -1).astype(np.float32)


def build_inputs(hxt, si: np.ndarray, ti: np.ndarray, target: int, mode: str, use: str = "real") -> list:
    """One PreparedInput dict per row (None if the target has no value in the context)."""
    import torch
    if mode not in MODES:
        raise ValueError(mode)
    hx = hxt.hx
    hrs = (ti[:, None] + 1) * 24 + np.arange(-CTX_H, 0)[None, :]
    nh = hx.x.shape[1]
    ctx = hx.x[si[:, None], np.clip(hrs, 0, nh - 1)]                              # (B, 336, V) model space
    ctx = np.where(((hrs >= 0) & (hrs < nh))[..., None], ctx, np.nan)
    has = np.isfinite(ctx).any(axis=1)                                            # (B, V)
    fut_h = (ti[:, None] + 1) * 24 + np.arange(H_FC)[None, :]
    if mode == "cov":
        fc = hxt.forecast_forcing(si, ti, use)                                    # (B, 72, 8), zeros if unavailable
        f_fut = np.where(fc[..., 7:8] > 0.5, fc[..., :3], np.nan)
        f_past = past_forcing(hxt, si, ti)
        k_past, k_fut = known_hourly(hxt, si, ti, -CTX_H, CTX_H), known_hourly(hxt, si, ti, 0, H_FC)
    clim_p, clim_f = {}, {}
    if mode in ("multi", "cov"):
        for j in range(len(HX_VARS)):
            clim_p[j] = _clim_at(hx, si, j, hrs)[0]                                  # (B, 336)
            clim_f[j] = _clim_at(hx, si, j, fut_h)[0]                                # (B, 72)
    out = []
    for i in range(si.size):
        if not has[i, target]:
            out.append(None)
            continue
        tg = [target] if mode == "uni" else [target] + [j for j in range(len(HX_VARS)) if j != target and has[i, j]]
        rows_c, rows_f = [], []
        if mode in ("multi", "cov"):
            for j in tg:
                if ti[i] >= hx.ref_end_day[si[i], j] >= 0:                          # V24
                    rows_c.append(clim_p[j][i])
                    rows_f.append(clim_f[j][i])
        if mode == "cov":
            for c in range(3):
                rows_c.append(f_past[i, :, c])
                rows_f.append(f_fut[i, :, c])
            for c in range(3):
                rows_c.append(k_past[i, :, c])
                rows_f.append(k_fut[i, :, c])
        k, nc = len(tg), len(rows_c)
        context = np.concatenate([ctx[i, :, tg].reshape(k, CTX_H)] + ([np.stack(rows_c)] if nc else []), 0)
        future = np.concatenate([np.full((k, H_FC), np.nan, np.float32)] + ([np.stack(rows_f)] if nc else []), 0)
        out.append({"context": torch.from_numpy(np.ascontiguousarray(context, dtype=np.float32)),
                    "future_covariates": torch.from_numpy(np.ascontiguousarray(future, dtype=np.float32)),
                    "n_targets": k, "n_covariates": nc, "n_future_covariates": nc})
    return out


def select(pred: np.ndarray, levels) -> np.ndarray:
    """(21, 72) Chronos-2 output of the target row → (5, 19) at our leads and levels, sorted."""
    lv = [round(float(q), 4) for q in levels]
    qi = [lv.index(round(q, 4)) for q in LEVELS]
    p = np.asarray(pred, dtype=np.float32)[qi][:, np.asarray(LEADS_H) - 1]        # (19, 5)
    return np.sort(p.T, axis=-1)


def predict(pipe, hxt, si: np.ndarray, ti: np.ndarray, target: int, mode: str, *, use: str = "real",
            batch_size: int = 256, chunk: int = 4096) -> np.ndarray:
    """(n, 5, 19) model-space quantiles of HX_VARS[target]; NaN rows where the target has no context."""
    import torch
    out = np.full((si.size, len(LEADS_H), len(LEVELS)), np.nan, np.float32)
    for a in range(0, si.size, chunk):
        inp = build_inputs(hxt, si[a:a + chunk], ti[a:a + chunk], target, mode, use)
        keep = [i for i, x in enumerate(inp) if x is not None]
        if not keep:
            continue
        with torch.no_grad():
            pr = pipe.predict([inp[i] for i in keep], prediction_length=H_FC, batch_size=batch_size,
                              context_length=CTX_H)
        for i, p in zip(keep, pr):
            out[a + i] = select(np.asarray(p.cpu() if hasattr(p, "cpu") else p)[0], pipe.quantiles)
    return out
