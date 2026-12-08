# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Tests of the §5.3 deterministic hourly disaggregation (sentinel/models/sonde_r3/templates.py)."""

import numpy as np

from sentinel.models.sonde_r3 import templates as T


def test_noon_elevation_equinox():
    # 40 N on the central meridian of its zone at the March equinox: elevation near 90 - 40 = 50 degrees at noon
    e = T.solar_elevation(40.0, -75.0, 80, 12.0, -5)
    assert abs(np.degrees(e) - 50.0) < 1.5


def test_sunrise_reasonable():
    r_summer = T.sunrise_hour(40.0, -75.0, 172, -5)
    r_winter = T.sunrise_hour(40.0, -75.0, 355, -5)
    assert 4.0 < r_summer < 5.5 and 6.8 < r_winter < 7.8


def test_temperature_bounds_peak_and_continuity():
    tmax = np.array([25.0, 28.0, 20.0])
    tmin = np.array([10.0, 12.0, 8.0])
    rise = np.array([5.5, 5.5, 5.5])
    h = T.hourly_temperature(tmax, tmin, rise).reshape(3, 24)
    lo = np.minimum(tmin, np.r_[tmin[0], tmax[:-1]])[:, None] - 1e-9
    hi = np.maximum(tmax, np.r_[tmin[0], tmax[:-1]])[:, None] + 1e-9
    assert np.all(h >= lo) and np.all(h <= hi)
    assert np.allclose(h[:, 14], tmax, atol=0.2)                 # hour 14 (midpoint 14.5) is next to the 15:00 peak
    assert np.all(np.abs(h[:-1, 23] - h[1:, 0]) < 1.5)           # no jump across midnight


def test_temperature_nan_propagates():
    h = T.hourly_temperature(np.array([25.0, np.nan]), np.array([10.0, 11.0]), np.array([5.5, 5.5]))
    assert np.isnan(h[24 + 12])


def test_shortwave_keeps_daily_mean_and_is_zero_at_night():
    sw = np.array([[200.0, 50.0]])
    h = T.hourly_shortwave(sw, np.array([40.0]), np.array([-75.0]), np.array([[172, 173]]), np.array([-5]))
    h = h.reshape(1, 2, 24)
    assert np.allclose(h.mean(axis=-1), sw, rtol=1e-9)
    assert np.all(h[0, :, 0] == 0) and np.all(h[0, :, 23] == 0)


def test_precip_sum():
    p = np.array([[24.0, 0.0, 6.0]])
    h = T.hourly_precip(p).reshape(1, 3, 24)
    assert np.allclose(h.sum(axis=-1), p)
