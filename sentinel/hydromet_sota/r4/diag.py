# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Round-4 diagnostics of the round-3 K2 LORO-dev predictions (development evidence only; no fit, no new split).

All functions work on the K2 common cells (``sentinel.hydromet_sota.r3.k2.common_masks``), so pooled totals reproduce
the registered K2 J_T exactly. Errors are e = prediction - observation.

* :func:`decompose` splits a model's pooled MSE, exactly, into three orthogonal parts:
  - **site offset**: the per-site mean error (cell-weighted mean of b_s^2);
  - **seasonal**: the per-site, per-calendar-month mean error after the site offset;
  - **anomaly**: the rest (day-to-day error).
* :func:`season_table` gives SSE and bias by meteorological season.
* :func:`site_mse` gives per-site MSE (for win counts and attribute bins).
* :func:`lag1` gives the cell-weighted lag-1 autocorrelation of the anomaly residual within runs of consecutive days.
"""

from __future__ import annotations

import numpy as np

SEASONS = {"DJF": (12, 1, 2), "MAM": (3, 4, 5), "JJA": (6, 7, 8), "SON": (9, 10, 11)}


def _months(dates) -> np.ndarray:
    d = np.asarray(dates).astype("datetime64[M]")
    return (d.astype(int) % 12) + 1


def decompose(err: np.ndarray, mask: np.ndarray, dates) -> dict:
    """``err``, ``mask``: (n, T). Returns sums (not means) of squared parts over the masked cells:
    {"n", "sse", "site", "season", "anom"}; site + season + anom == sse up to rounding."""
    mon = _months(dates)
    e = np.where(mask, err, 0.0).astype("float64")
    w = mask.astype("float64")
    n_s = w.sum(1)
    b = np.divide(e.sum(1), n_s, out=np.zeros_like(n_s), where=n_s > 0)
    site = float((b ** 2 * n_s).sum())
    e1 = np.where(mask, e - b[:, None], 0.0)
    season = 0.0
    resid = np.zeros_like(e1)
    for m in range(1, 13):
        cols = mon == m
        wm = w[:, cols]
        nm = wm.sum(1)
        mm = np.divide(e1[:, cols].sum(1), nm, out=np.zeros_like(nm), where=nm > 0)
        season += float((mm ** 2 * nm).sum())
        resid[:, cols] = np.where(mask[:, cols], e1[:, cols] - mm[:, None], 0.0)
    anom = float((resid ** 2).sum())
    return {"n": int(w.sum()), "sse": float((e ** 2).sum()), "site": site, "season": season, "anom": anom,
            "resid": resid}


def season_table(err: np.ndarray, mask: np.ndarray, dates) -> dict:
    mon = _months(dates)
    out = {}
    for s, ms in SEASONS.items():
        cols = np.isin(mon, ms)
        m = mask[:, cols]
        e = err[:, cols][m].astype("float64")
        out[s] = {"n": int(e.size), "sse": float((e ** 2).sum()), "bias": float(e.mean()) if e.size else None}
    return out


def site_mse(err: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """(n,) per-site MSE over the mask; NaN for a site with no cell."""
    n = mask.sum(1)
    s = np.where(mask, err.astype("float64") ** 2, 0.0).sum(1)
    return np.divide(s, n, out=np.full(n.shape, np.nan), where=n > 0)


def lag1(resid: np.ndarray, mask: np.ndarray) -> float:
    """Lag-1 autocorrelation of ``resid`` over pairs of consecutive masked days at the same site."""
    pair = mask[:, 1:] & mask[:, :-1]
    a, b = resid[:, 1:][pair], resid[:, :-1][pair]
    if a.size < 3:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])
