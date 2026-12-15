# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Round-4 diagnostics (``sentinel.hydromet_sota.r4.diag``): the MSE decomposition is exact, seasons partition the
cells, and lag-1 sees only consecutive masked days. Synthetic data only."""

import numpy as np

from sentinel.hydromet_sota.r4 import diag as D


def _data(seed=0, n=5, T=800):
    rs = np.random.default_rng(seed)
    dates = np.datetime64("2010-01-01") + np.arange(T).astype("timedelta64[D]")
    err = rs.normal(0, 1, (n, T)) + rs.normal(0, 2, (n, 1)) + np.sin(np.arange(T) / 58.0)[None, :]
    mask = rs.random((n, T)) > 0.3
    mask[0, :] = False
    return err, mask, dates


def test_decomposition_is_exact():
    err, mask, dates = _data()
    d = D.decompose(err, mask, dates)
    assert d["n"] == int(mask.sum())
    assert np.isclose(d["site"] + d["season"] + d["anom"], d["sse"], rtol=1e-10)
    assert np.isclose(d["sse"], float((err[mask] ** 2).sum()))


def test_pure_offset_is_all_site():
    _, mask, dates = _data(1)
    err = np.repeat(np.arange(5.0)[:, None], mask.shape[1], 1)
    d = D.decompose(err, mask, dates)
    assert np.isclose(d["site"], d["sse"]) and d["season"] < 1e-9 and d["anom"] < 1e-9


def test_seasons_partition_cells():
    err, mask, dates = _data(2)
    s = D.season_table(err, mask, dates)
    assert sum(v["n"] for v in s.values()) == int(mask.sum())
    assert np.isclose(sum(v["sse"] for v in s.values()), float((err[mask] ** 2).sum()))


def test_site_mse_and_lag1():
    err, mask, _ = _data(3)
    m = D.site_mse(err, mask)
    assert np.isnan(m[0]) and np.isclose(m[1], np.mean(err[1][mask[1]] ** 2))
    rs = np.random.default_rng(4)
    x = np.zeros((2, 5000))
    for t in range(1, 5000):
        x[:, t] = 0.8 * x[:, t - 1] + rs.normal(0, 1, 2)
    assert abs(D.lag1(x, np.ones_like(x, bool)) - 0.8) < 0.03
    mk = np.zeros_like(x, bool)
    mk[:, ::2] = True                                           # no consecutive pair
    assert np.isnan(D.lag1(x, mk))
