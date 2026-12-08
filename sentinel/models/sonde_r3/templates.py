# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Deterministic hourly disaggregation of daily weather fields (`docs/preregistration/sonde_round3_amendment.md` §5.3).

The rules are fixed in the stamped amendment; nothing here is fitted. Hours are local standard time (LST); hour h is
the interval [h, h + 1), evaluated at its midpoint h + 0.5.

**Air temperature.**
- From sunrise to 15:00 LST: Tmin + (Tmax − Tmin) · ½[1 − cos(π (h − h_rise) / (15 − h_rise))].
- From 15:00 LST to the next sunrise: linear to the next day's Tmin. On the last day, or where the next day has no
  field, the same day's Tmin is used.
- Hours before the day's sunrise belong to the previous day's evening segment. On the first day of a series they use
  the day's own Tmin.

**Shortwave.** SW(h) = SW_day · cs(h) / mean_h cs(h), with cs(h) = max(0, sin(solar elevation at the hour midpoint)).

**Precipitation.** P(h) = P_day / 24.

Solar geometry uses standard approximations (no fitted parameter): Spencer (1971) declination and equation of time,
and the hour angle from local solar time. Sunrise is where the elevation crosses 0 (the hour angle of
cos ω = −tan φ tan δ), clipped to [0, 14.5] h.
"""

from __future__ import annotations

import numpy as np

PEAK_HOUR = 15.0


def _decl_eot(doy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    g = 2 * np.pi / 365.0 * (np.asarray(doy, dtype=np.float64) - 1)
    decl = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g)
            + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    eot_min = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g) - 0.014615 * np.cos(2 * g)
                        - 0.040849 * np.sin(2 * g))
    return decl, eot_min


def solar_elevation(lat_deg, lon_deg, doy, hour_lst, tz_offset_h) -> np.ndarray:
    """Solar elevation (radians) at local standard time ``hour_lst`` (fractional hours) on day-of-year ``doy``.
    ``tz_offset_h`` is the standard-time offset from UTC (e.g. −5 for EST). Arrays broadcast."""
    decl, eot = _decl_eot(doy)
    lat = np.radians(np.asarray(lat_deg, dtype=np.float64))
    solar_time = np.asarray(hour_lst, dtype=np.float64) + (eot + 4 * np.asarray(lon_deg) - 60 * np.asarray(tz_offset_h)) / 60
    omega = np.radians(15 * (solar_time - 12))
    s = np.sin(lat) * np.sin(decl) + np.cos(lat) * np.cos(decl) * np.cos(omega)
    return np.arcsin(np.clip(s, -1, 1))


def sunrise_hour(lat_deg, lon_deg, doy, tz_offset_h) -> np.ndarray:
    """Sunrise (fractional LST hours), clipped to [0, PEAK_HOUR − 0.5]."""
    decl, eot = _decl_eot(doy)
    lat = np.radians(np.asarray(lat_deg, dtype=np.float64))
    x = np.clip(-np.tan(lat) * np.tan(decl), -1, 1)
    omega0 = np.degrees(np.arccos(x))
    noon = 12 - (eot + 4 * np.asarray(lon_deg) - 60 * np.asarray(tz_offset_h)) / 60
    return np.clip(noon - omega0 / 15, 0.0, PEAK_HOUR - 0.5)


def hourly_temperature(tmax: np.ndarray, tmin: np.ndarray, rise: np.ndarray) -> np.ndarray:
    """(…, D) daily Tmax, Tmin and sunrise hour → (…, D·24) hourly air temperature by the §5.3 template.
    NaN propagates: an hour is NaN where a field it needs is NaN."""
    tmax, tmin, rise = (np.asarray(a, dtype=np.float64) for a in (tmax, tmin, rise))
    D = tmax.shape[-1]
    h = np.arange(24) + 0.5
    nxt = np.concatenate([tmin[..., 1:], tmin[..., -1:]], axis=-1)
    nxt = np.where(np.isfinite(nxt), nxt, tmin)
    prev_tmax = np.concatenate([tmin[..., :1], tmax[..., :-1]], axis=-1)            # first day: own Tmin
    prev_tmin_next = tmin                                                             # previous evening ends at Tmin(d)
    r = rise[..., None]
    rising = (h >= r) & (h <= PEAK_HOUR)
    frac = np.clip((h - r) / (PEAK_HOUR - r), 0, 1)
    rise_val = tmin[..., None] + (tmax - tmin)[..., None] * 0.5 * (1 - np.cos(np.pi * frac))
    # evening of day d: 15:00 → next sunrise (24 + rise_next); linear from Tmax(d) to Tmin(d+1)
    rise_next = np.concatenate([rise[..., 1:], rise[..., -1:]], axis=-1)[..., None] + 24
    eve_frac = np.clip((h - PEAK_HOUR) / (rise_next - PEAK_HOUR), 0, 1)
    eve_val = tmax[..., None] + (nxt - tmax)[..., None] * eve_frac
    # pre-dawn of day d: continuation of the evening of d−1: from Tmax(d−1) at 15:00 of d−1 to Tmin(d) at rise(d)
    span = (24 + r) - PEAK_HOUR
    pre_frac = np.clip((24 + h - PEAK_HOUR) / span, 0, 1)
    pre_val = prev_tmax[..., None] + (prev_tmin_next - prev_tmax)[..., None] * pre_frac
    first = np.zeros(D, bool)
    first[0] = True
    pre_val = np.where(first[:, None] if tmax.ndim == 1 else first[None, :, None], tmin[..., None], pre_val)
    out = np.where(h < r, pre_val, np.where(rising, rise_val, eve_val))
    return out.reshape(tmax.shape[:-1] + (D * 24,))


def hourly_shortwave(sw_day: np.ndarray, lat_deg, lon_deg, doy: np.ndarray, tz_offset_h) -> np.ndarray:
    """(…, D) daily mean shortwave → (…, D·24) hourly shortwave with the same daily mean (clear-sky shape)."""
    sw_day = np.asarray(sw_day, dtype=np.float64)
    h = np.arange(24) + 0.5
    lat = np.asarray(lat_deg, dtype=np.float64)[..., None, None]
    lon = np.asarray(lon_deg, dtype=np.float64)[..., None, None]
    tz = np.asarray(tz_offset_h, dtype=np.float64)[..., None, None]
    cs = np.maximum(0.0, np.sin(solar_elevation(lat, lon, np.asarray(doy)[..., None], h, tz)))
    m = cs.mean(axis=-1, keepdims=True)
    shape = np.where(m > 0, cs / np.where(m > 0, m, 1), 0.0)
    out = sw_day[..., None] * shape
    return out.reshape(sw_day.shape[:-1] + (sw_day.shape[-1] * 24,))


def hourly_precip(p_day: np.ndarray) -> np.ndarray:
    """(…, D) daily precipitation → (…, D·24) uniform hourly rate (same daily sum)."""
    p = np.asarray(p_day, dtype=np.float64)
    return np.repeat(p / 24.0, 24, axis=-1)
