# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""Training core shared by C1 and its free head (round-3 amendment §5.1; ``round3_config.json`` ``arms.C1``).

* **standardisation:** statics standardised on the training locations of the fold, after log1p on the fixed list
  ``LOG1P``; labels standardised per target on the fold's training rows;
* **sampler:** one window of 730 days per batch (the frozen integrators share one day-of-year vector); 256 locations
  drawn among training locations with at least one label in the window's loss days (the last 365);
* **loss:** MSE in standardised units over sonde daily mean, daily maximum and 7-DADMax, plus grab rows through the
  diel operator with a fixed total weight of 0.5 of the sonde term. Each station's weight is min(1, 365 / n_obs) per
  row type.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import torch

from . import a2s as M

LOG1P = ("UPLAND_SKM", "CATCH_SKM", "dis_m3_pyr", "dor_pc_pva", "rev_mc_usu", "lka_pc_use", "ppd_pk_cav", "ppd_pk_uav",
         "rdd_mk_uav", "nli_ix_uav", "sgr_dk_rav", "gwt_cm_cav")
WINDOW, LOSS_DAYS = 730, 365
SONDE_TERMS = (("temp_c_mean", "tw"), ("temp_c_max", "dmax"), ("temp_c_7dadm", "d7"))
GRAB_WEIGHT = 0.5


@dataclasses.dataclass
class Scales:
    z_mean: np.ndarray
    z_std: np.ndarray
    y_mean: dict
    y_std: dict


def static_matrix(static, cols) -> np.ndarray:
    x = static[cols].to_numpy(dtype="float64").copy()
    for j, c in enumerate(cols):
        if c in LOG1P:
            x[:, j] = np.log1p(np.clip(x[:, j], 0, None))
    return x


def fit_scales(pool, train_idx) -> Scales:
    cols = [c for c in pool.static.columns if c != "elev_m"]
    z = static_matrix(pool.static, cols)[train_idx]
    zm, zs = np.nanmean(z, 0), np.nanstd(z, 0)
    zs[~np.isfinite(zs) | (zs == 0)] = 1.0
    ym, ys = {}, {}
    for v in ("temp_c_mean", "temp_c_max", "temp_c_7dadm"):
        a = pool.y[v][train_idx]
        ym[v], ys[v] = float(np.nanmean(a)), float(np.nanstd(a)) or 1.0
    ym["inst_t"], ys["inst_t"] = ym["temp_c_mean"], ys["temp_c_mean"]
    return Scales(zm, zs, ym, ys)


def z_tensor(pool, idx, sc: Scales, device) -> torch.Tensor:
    cols = [c for c in pool.static.columns if c != "elev_m"]
    z = (static_matrix(pool.static, cols)[idx] - sc.z_mean) / sc.z_std
    return torch.tensor(np.nan_to_num(z, nan=0.0), dtype=torch.float32, device=device)


def station_weights(pool) -> dict:
    """Per pool location (length S): min(1, 365 / n_obs) for each row type (the labels are train-block rows)."""
    out = {}
    for v, _ in SONDE_TERMS:
        n = np.isfinite(pool.y[v]).sum(1)
        out[v] = np.where(n > 0, np.minimum(1.0, 365.0 / np.maximum(n, 1)), 0.0)
    n = (np.isfinite(pool.inst_t) & np.isfinite(pool.inst_hour)).sum(1)      # a grab row without a time is unusable
    out["inst_t"] = np.where(n > 0, np.minimum(1.0, 365.0 / np.maximum(n, 1)), 0.0)
    return out


class WindowSampler:
    """One window end per batch; locations with a label in the window's loss days."""

    def __init__(self, pool, train_idx, seed: int = 0, batch: int = 256):
        self.pool, self.idx, self.batch = pool, np.asarray(train_idx, int), batch
        self.rs = np.random.default_rng(seed)
        T = len(pool.dates)
        lab = np.zeros((len(self.idx), T), bool)
        for v, _ in SONDE_TERMS:
            lab |= np.isfinite(pool.y[v][self.idx])
        lab |= np.isfinite(pool.inst_t[self.idx]) & np.isfinite(pool.inst_hour[self.idx])   # as the loss uses them
        self.cum = np.concatenate([np.zeros((len(self.idx), 1), int), np.cumsum(lab, 1)], 1)
        self.ends = np.arange(WINDOW - 1, T)

    def draw(self):
        for _ in range(100):
            e = int(self.rs.choice(self.ends))
            s0 = e - LOSS_DAYS + 1
            have = (self.cum[:, e + 1] - self.cum[:, s0]) > 0
            if have.any():
                pick = self.rs.choice(np.flatnonzero(have), size=self.batch, replace=True)
                return self.idx[pick], e
        raise RuntimeError("no training location has a label in 100 drawn windows")


def batch_tensors(pool, sites, end, sc: Scales, device, need_theta=False, qhat=None):
    sl = slice(end - WINDOW + 1, end + 1)
    t = lambda a: torch.tensor(np.ascontiguousarray(a[sites, sl]), dtype=torch.float32, device=device)  # noqa: E731
    b = {"z": z_tensor(pool, sites, sc, device), "ta": t(pool.ta), "drange": t(pool.drange), "cloud": t(pool.cloud),
         "doy": pool.doy[sl]}
    if need_theta:
        q = np.exp(qhat[sites, sl].astype("float64"))
        b["theta"] = torch.tensor(q / np.nanmean(np.exp(qhat[sites].astype("float64")), 1, keepdims=True),
                                  dtype=torch.float32, device=device)
    for v, _ in SONDE_TERMS:
        b[v] = t(pool.y[v])
    b["inst_t"], b["inst_hour"] = t(pool.inst_t), t(pool.inst_hour)
    return b


def _masked_sq(p: torch.Tensor, y: torch.Tensor, m: torch.Tensor, scale: float) -> torch.Tensor:
    """Squared standardised error on ``m``, exactly 0 elsewhere. The difference is masked BEFORE the square: squaring a
    NaN difference and selecting afterwards sends 0 x NaN = NaN into the backward pass (K1 attempt 1, 2026-12-07)."""
    d = torch.where(m, p - torch.nan_to_num(y), torch.zeros_like(p))
    return (d / scale) ** 2


def loss_fn(out: dict, b: dict, sc: Scales, w: dict, sites) -> torch.Tensor:
    """``sites``: pool indices of the batch rows; ``w``: :func:`station_weights`."""
    ld = slice(WINDOW - LOSS_DAYS, WINDOW)
    terms = []
    for v, key in SONDE_TERMS:
        y = b[v][:, ld]
        p = out[key][:, ld]
        m = torch.isfinite(y) & torch.isfinite(p)
        if m.any():
            ww = torch.tensor(w[v][sites], dtype=y.dtype, device=y.device)[:, None].expand_as(y) * m
            e = _masked_sq(p, y, m, sc.y_std[v])
            terms.append((e * ww).sum() / ww.sum().clamp_min(1e-9))
    sonde = torch.stack(terms).mean() if terms else None
    yi, hi = b["inst_t"][:, ld], b["inst_hour"][:, ld]
    mi = torch.isfinite(yi) & torch.isfinite(hi)
    grab = None
    if mi.any():
        pi = M.instantaneous({k: (v[:, ld] if k in ("tw", "amp") else v) for k, v in out.items()},
                             torch.nan_to_num(hi, nan=12.0))
        mi = mi & torch.isfinite(pi)
        ww = torch.tensor(w["inst_t"][sites], dtype=yi.dtype, device=yi.device)[:, None].expand_as(yi) * mi
        e = _masked_sq(pi, yi, mi, sc.y_std["inst_t"])
        grab = (e * ww).sum() / ww.sum().clamp_min(1e-9)
    if sonde is None and grab is None:
        return None
    if sonde is None:
        return GRAB_WEIGHT * grab
    return sonde if grab is None else sonde + GRAB_WEIGHT * grab
