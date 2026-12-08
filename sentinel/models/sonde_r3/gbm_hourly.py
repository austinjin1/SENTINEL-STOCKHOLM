# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""GBM-hourly, the strongest simple baseline of track M1-H3 (`docs/preregistration/sonde_round3_amendment.md` §2.7,
§2.8, §4.1, §6, §12).

**Model.** Quantile LightGBM, one model per variable v ∈ PRIMARY and lead ℓ ∈ LEADS_H.
- **Target:** the model-space anomaly a = y − m of the hourly value y at the target hour (d + 1)·24 + ℓ − 1, where m is
  the design-B hour × month reference climatology at that hour (`HXHourly.clim_mean`). A forecast quantile is
  m + the predicted anomaly quantile. This mirrors the stamped GBM-NWP target (`sonde/gbm.py`, `_target`).
- **Labels** are those of the networks (`HXTensors.hourly_targets`): issue day ≥ the variable's window end + 42 d, a
  finite value and a finite climatology. A target hour past the end of the hourly axis has no label (no clipping).
- **Configurations** (`declared.CONFIGS["gbm_nwp"]`, the same three, reused here):
  - **Q19** (mandatory): 19 quantile boosters; the 19 predictions of a row are sorted.
  - **Q:** 7 boosters (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95), interpolated to 19 by the stamped
    `interp_quantiles`. Its boosters ARE Q19's: same file names and identical keys, so they are read, not refitted.
  - **LS:** an L1 location booster (`ls_loc`) and an L2 booster (`ls_scale`) on log(|r| + 1e-3), where r = residual /
    max(clim sd at the target hour, floor). The 19 quantiles of the re-scaled residuals come from the early-stopping
    rows.
- **Recipe:** the frozen one, as the stamped declaration gives it (:func:`hourly_config` = `declared.gbm_config`):
  - lr 0.05, ≤ 2,000 rounds, early stopping 100, 63 leaves, ≥ 200 rows per leaf, feature fraction 0.8, bagging 0.8
    every round, L2 1.0, max_bin 255, seed 0, 6 threads;
  - device gpu (`device_type=gpu`, `gpu_use_dp=False`);
  - LightGBM parameters from the stamped `SondeGBMNWP._params`.

**Rows (A4 / §2.8 parity).** The caller passes the rows: `HXTensors.train_rows` of the fit sites and of the
early-stopping sites, the same rows the networks get.
- A unit (v, ℓ) uses the passed rows that carry a label for (v, ℓ). A network masks the same missing labels in its
  loss.
- **Fit rows are never subsampled.** A fit-row cap is refused (G-2).
- Early-stopping rows: after the label mask, at most `es_max_rows` (400,000) by the stamped seeded site-stratified
  `stratified_cap`. The early-stopping sites must not be fit sites (§6).
- A unit with < 1,000 fit rows or < 200 early-stopping rows is skipped and recorded (stamped `MIN_FIT_ROWS`,
  `MIN_ES_ROWS`); its forecasts are NaN.
- Fits, early stopping and forecasts use the archived GEFS c00 product, as the stamped CV GBM did (V05, V10). The
  perfect-prog product name `"train"` is refused (§6: out-of-fold forecasts never use perfect prog).

**Boosters (V12b, G-3, G-6), through the stamped `gbm_resume` by import:**
- The store layout is `<store_root>/<v>/l<ℓ:02d>/`, e.g. `temp_c_mean/l06`. It holds one `<name>.txt` and one
  `<name>.json` per booster (q05 … q95, ls_loc, ls_scale), plus `unit__<config>.json`.
- A booster with a record is read back and never refitted; a record with another key is a hard error. A process that
  may not start the next booster raises `ProcessBudgetReached`, and the driver exits 75.
- One non-blocking lock per unit directory.
- GPU fits need the driver's `GBMProcess.start(...)` (GPU lock, placement and foreign-process checks). Without a process
  only `device="cpu"` runs (unit tests).
- **This module writes no registry row.** `GBMProcess.finish()` is called by drivers only. It writes the stamped
  `sonde_arch_v2/gbm_gpu_hours` row with `split` = the driver's stage, so a round-3 stage name keeps the accounts apart.

**Feature list (§4.1, fixed).** Missing values are NaN, read natively by LightGBM. The groups are in this column order:
1. **Hourly context**, `h_<u>_<stat>` for every u ∈ HOURLY_INPUTS (T, DO, SC, pH, turbidity, discharge, gage).
   Model space; NaN where u is absent. Day d is the issue day, hours 0–23 LST; the issue time is 00:00 after day d.
   - `last`: hour 23 of day d (no fill from earlier hours);
   - `same_d0`, `same_d1`: the target's hour of day, (ℓ − 1) mod 24, on day d and on day d − 1;
   - `mean_d0`, `min_d0`, `max_d0`, `mean_d1`, `min_d1`, `max_d1`: over the day's observed hours, NaN with fewer than
     20 (`MIN_DAY_HOURS`, the IV-defined daily rule of `hx_data`);
   - `amp_d0` = `max_d0` − `min_d0`;
   - `slope6`: OLS slope per hour over hours 18–23 of day d, ≥ 3 observed (the stamped `rolling_slope` minimum);
   - `anom_last`, for u ∈ HX_VARS only: `last` − u's hour × month reference mean at hour 23 of day d. It is NaN unless
     the issue day is ≥ u's hourly window end (V24). Discharge and gage have no hourly climatology, so no column.
   - Discharge and gage hourly series come from :func:`load_hourly_extra`, which reads the merged hourly directory as
     `hx_data` does.
2. **Daily context:** the stamped GBM-NWP daily table for v at day d.
   - It is `FeatureBuilder.table(v, si, ti, h=1)` over the frozen target, context and gridMET-lag-1 weather blocks, with
     statics and HUC2, from `SondeGBMNWP._builder`.
   - **Horizon convention: h = 1 at every lead.** `clim_tgt`, `clim_std_tgt`, `doy_sin` and `doy_cos` are therefore
     those of day d + 1, and the daily context is the same at every lead ("at day d").
   - V07's NWP and V17's deterministic columns are not included. Group 3 replaces the NWP columns, and group 4 gives
     day length and day of year of the target day.
   - **V24.** The stamped `blank_unusable_context` is not called. It asserts the target's DAILY issue rule, which
     hourly rows need not meet (the step-1 defect D-S1). Its predicate `prep.clim_usable` is applied instead:
     - `anom0_<u>` is NaN where u's daily window has not ended;
     - the target's own daily-climatology columns (`TARGET_CLIM_COLS`) are NaN where v's daily window has not ended.
3. **Forecasts** of the product registered as `HXTensors.raw_products[use]` (bias-corrected GEFS c00, raw units):
   - `nwp_{tmax,tmin,precip,srad}_l<k>` for k = 1 … K, with K = ⌈ℓ/24⌉, the days d + 1 … target day;
   - `nwp_dd_cum`, `nwp_dd_ew`: V07's degree-days over leads 1..K, computed by the stamped `nwp.gbm_nwp_blocks`;
   - `nwp_tair_hour`, `nwp_sw_hour`, `nwp_prate_hour`: the §5.3 template forcing at the target hour (°C, W m⁻²,
     mm h⁻¹). It is computed exactly as `HXTensors.forecast_forcing` (lead days 1–3, day 4's Tmin closing day 3's
     evening), but untransformed and with NaN kept, never 0;
   - `nwp_avail_t`, `nwp_avail_p`: V07's availability shares over leads 1..K.
4. **Calendar:**
   - `tgt_hod_sin`, `tgt_hod_cos`: the target hour, at its midpoint. This is constant within a lead's model;
   - `tgt_doy_sin`, `tgt_doy_cos`: the target day, by the stamped `target_doy`. For ℓ ≤ 24 h they equal the daily
     `doy_sin`/`doy_cos`;
   - `tgt_day_length`: the target day, by the stamped `data_v2.day_length`, with `_det_blocks`' latitude and DOY
     convention.

**Forecasts and records.** Forecasts are NaN for rows the issue rule of v does not allow: their climatology may hold
later data, and they are never scored. Each fit returns, and partly writes to its unit record:
- row counts and sha256 of the passed rows and of the fit and early-stopping rows;
- the fit window;
- the V24 blanking counts;
- the feature columns and their sha256, and the X / y hashes in every booster key;
- per booster: the stopping round, rounds run, wall time, device and pid;
- for LS, the scale floor and its sites.
"""

from __future__ import annotations

import tempfile
import warnings
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from sentinel.data.reserved import exclude_reserved
from sentinel.models.baselines.sonde_baselines import QUANTILES
from sentinel.models.sonde.data import to_model_space
from sentinel.models.sonde_v2 import declared as D
from sentinel.models.sonde_v2 import gbm_resume as GR
from sentinel.models.sonde_v2 import hourly as H
from sentinel.models.sonde_v2 import nwp as NWP
from sentinel.models.sonde_v2.data_v2 import day_length
from sentinel.models.sonde_v2.gbm_nwp import (
    MIN_ES_ROWS,
    MIN_FIT_ROWS,
    QLEVELS,
    GBMNWPConfig,
    SondeGBMNWP,
    interp_quantiles,
    qname,
    stratified_cap,
)
from sentinel.models.sonde_v2.prep import clim_usable

from . import templates as TPL
from .hx_data import HOURLY_INPUT_COLS, HOURLY_INPUTS, HX_VARS, LEADS_H, PRIMARY, _clim_at

ARM = "gbm_hourly"
CONFIGS = ("Q19", "Q", "LS")                     # declared.CONFIGS["gbm_nwp"]: same names and overrides
MANDATORY = "Q19"
HOURLY_EXTRA = ("discharge_cfs_mean", "gage_ft_mean")   # hourly inputs with no hourly climatology
HOURLY_STATS = ("last", "same_d0", "same_d1", "mean_d0", "min_d0", "max_d0", "mean_d1", "min_d1", "max_d1",
                "amp_d0", "slope6")
MIN_DAY_HOURS = 20                              # observed hours for a day statistic (hx_data's IV-defined daily rule)
SLOPE_HOURS = 6
SLOPE_MIN_OBS = 3                               # the stamped rolling_slope minimum
DAILY_H = 1                                     # horizon convention of the daily block (every lead)
TARGET_CLIM_COLS = ("anom0", "sanom0", "anom_lag1", "anom_lag2", "anom_mean3", "anom_mean7", "anom_mean30",
                    "clim_tgt", "clim_std_tgt")  # columns of the stamped daily table built on v's daily climatology
FC_FIELDS = (("tmax", "tmax_c"), ("tmin", "tmin_c"), ("precip", "precip_mm"), ("srad", "srad_wm2"))
CALENDAR_COLUMNS = ("tgt_hod_sin", "tgt_hod_cos", "tgt_doy_sin", "tgt_doy_cos", "tgt_day_length")
MAX_THREADS = 6                                 # amendment §12
CHUNK_ROWS = 200_000                            # rows per feature-building chunk (memory only; values unaffected)
PERFECT_PROG_USE = "train"                      # the networks' stage-1 perfect-prog product (train_hx, V2Tensors)


def _check_use(*uses: str) -> None:
    """GBM-hourly is fitted, early-stopped and forecast on the archived GEFS c00 product (stamped V05 and V10; §6:
    out-of-fold forecasts never use perfect prog, for every model)."""
    if PERFECT_PROG_USE in uses:
        raise ValueError(f"product {PERFECT_PROG_USE!r} is the perfect-prog sample; GBM-hourly uses the archived "
                         "GEFS c00 forecasts (V05, V10, amendment §6)")


# ----------------------------------------------------------------------------------------------- small helpers

def lead_days(lead: int) -> int:
    """K = ⌈ℓ/24⌉: the target hour (d + 1)·24 + ℓ − 1 lies on day d + K."""
    return (int(lead) - 1) // 24 + 1


def target_hour_of_day(lead: int) -> int:
    return (int(lead) - 1) % 24


def unit_dir(store_root, v: str, lead: int) -> Path:
    """Booster directory of one unit: ``<store_root>/<v>/l<ℓ:02d>`` (store_root = arm, seed and fold of the driver)."""
    return Path(store_root) / v / f"l{int(lead):02d}"


def hourly_columns() -> list[str]:
    cols = []
    for u in HOURLY_INPUTS:
        cols += [f"h_{u}_{s}" for s in HOURLY_STATS]
        if u in HX_VARS:
            cols.append(f"h_{u}_anom_last")
    return cols


def forecast_columns(lead: int) -> list[str]:
    cols = [f"nwp_{n}_l{k}" for k in range(1, lead_days(lead) + 1) for n, _ in FC_FIELDS]
    return cols + ["nwp_dd_cum", "nwp_dd_ew", "nwp_tair_hour", "nwp_sw_hour", "nwp_prate_hour", "nwp_avail_t",
                   "nwp_avail_p"]


def _check_unit(v: str, lead: int) -> None:
    if v not in PRIMARY:
        raise ValueError(f"GBM-hourly models the PRIMARY variables {PRIMARY}; got {v!r}")
    if int(lead) not in LEADS_H:
        raise ValueError(f"lead {lead!r} h is not one of {LEADS_H}")


def _day_stats(blk: np.ndarray):
    """(n, 24) → mean, min, max over the observed hours; NaN with fewer than MIN_DAY_HOURS observed."""
    fin = np.isfinite(blk)
    n = fin.sum(1)
    ok = n >= MIN_DAY_HOURS
    mean = np.where(fin, blk, 0.0).sum(1) / np.maximum(n, 1)
    mn = np.where(fin, blk, np.inf).min(1)
    mx = np.where(fin, blk, -np.inf).max(1)
    return np.where(ok, mean, np.nan), np.where(ok, mn, np.nan), np.where(ok, mx, np.nan)


def _ols_slope(w: np.ndarray) -> np.ndarray:
    """(n, k) consecutive hours → OLS slope per hour over the observed ones; NaN with fewer than SLOPE_MIN_OBS."""
    fin = np.isfinite(w)
    t = np.where(fin, np.arange(w.shape[1], dtype=np.float64)[None, :], 0.0)
    y = np.where(fin, w, 0.0)
    n = fin.sum(1).astype(np.float64)
    st, sy, stt, sty = t.sum(1), y.sum(1), (t * t).sum(1), (t * y).sum(1)
    den = n * stt - st * st
    with np.errstate(invalid="ignore", divide="ignore"):
        slope = (n * sty - st * sy) / den
    return np.where((n >= SLOPE_MIN_OBS) & (den > 1e-9), slope, np.nan)


def _frame(d: dict) -> pd.DataFrame:
    return pd.DataFrame({k: np.asarray(a, dtype=np.float32) for k, a in d.items()})


# ----------------------------------------------------------------------------------------------- configuration

def hourly_config(cname: str, *, seed: int | None = None) -> GBMNWPConfig:
    """The declared configuration `cname` ∈ CONFIGS: the stamped `declared.gbm_config("gbm_nwp", cname)`.
    It carries the frozen recipe, device gpu and full fit rows, and refuses unruled settings or a fit-row cap. For a
    CPU unit test, `dataclasses.replace(cfg, device="cpu", ...)`."""
    if cname not in CONFIGS:
        raise KeyError(f"configuration {cname!r} is not one of {CONFIGS}")
    return D.gbm_config("gbm_nwp", cname, seed=seed)


def _check_config(cfg: GBMNWPConfig, config: str | None = None) -> None:
    if cfg.max_fit_rows is not None:
        raise ValueError("GBM ruling G-2: fit rows are never capped (max_fit_rows must be None)")
    if cfg.physics:
        raise ValueError("GBM-hourly has no physics features (amendment §4.1)")
    if cfg.device not in ("cpu", "gpu"):
        raise ValueError(f"device {cfg.device!r}")
    if int(cfg.num_threads) > MAX_THREADS:
        raise ValueError(f"at most {MAX_THREADS} CPU threads per job (amendment §12); got {cfg.num_threads}")
    if cfg.quantile_mode not in ("quantile", "location_scale"):
        raise ValueError(cfg.quantile_mode)
    if cfg.quantile_mode == "quantile" and int(cfg.quantile_levels) not in (19, 7):
        raise ValueError(f"quantile_levels must be 19 (Q19) or 7 (Q); got {cfg.quantile_levels}")
    if config is not None:
        if config not in CONFIGS:
            raise KeyError(f"configuration {config!r} is not one of {CONFIGS}")
        over = D.CONFIGS["gbm_nwp"][config]
        diff = {k: (val, getattr(cfg, k)) for k, val in over.items() if getattr(cfg, k) != val}
        if diff:
            raise ValueError(f"configuration {config!r} declares {over}; the config object differs: {diff}")


# ----------------------------------------------------------------------------------------------- loader

def load_hourly_extra(data, utc: dict, hourly_dir) -> np.ndarray:
    """(S, T·24, 2) float32 hourly discharge and gage height (HOURLY_EXTRA order), on the daily cube's hourly axis.
    Model space; NaN = missing. Read exactly as `hx_data.load_hx_hourly` reads its variables:
    - the `<site>.parquet` files of the merged hourly directory, through the stamped `hourly_series` (local standard
      time; provisional values dropped);
    - columns from `hx_data.HOURLY_INPUT_COLS`, then `to_model_space` (log for discharge, identity for gage).

    Reserved sites are refused through `sentinel.data.reserved` (§5.1); a site without a file stays NaN."""
    sites = list(data.cube.sites)
    d0, T = data.cube.dates[0], len(data.cube.dates)
    hd = Path(hourly_dir)
    out = np.full((len(sites), T * 24, len(HOURLY_EXTRA)), np.nan, np.float32)
    keep = set(exclude_reserved([s for s in sites if (hd / f"{s}.parquet").exists()]))
    for i, s in enumerate(sites):
        if s not in keep:
            continue
        df = pd.read_parquet(hd / f"{s}.parquet")
        for j, v in enumerate(HOURLY_EXTRA):
            col, prov = HOURLY_INPUT_COLS[v]
            raw = H.hourly_series(df, col, prov, utc.get(s, -6.0), d0, T)
            out[i, :, j] = np.where(np.isfinite(raw), to_model_space(v, raw), np.nan)
    return out


# ----------------------------------------------------------------------------------------------- features

class HourlyFeatures:
    """The §4.1 feature tables of GBM-hourly for rows (site index, issue day) of one (v, ℓ).

    ``hxt`` is the round-3 :class:`hx_data.HXTensors`. Its ``ten.data`` is the daily SondeDataV2, ``hx`` the hourly
    values and climatology, ``raw_products`` the products. ``extra`` comes from :func:`load_hourly_extra`. The dense
    daily blocks of one variable are cached until the next variable is asked for (:meth:`release` frees them)."""

    def __init__(self, hxt, extra: np.ndarray, *, cfg: GBMNWPConfig | None = None):
        self.hxt, self.hx, self.data = hxt, hxt.hx, hxt.ten.data
        cube = self.data.cube
        S, T = len(cube.sites), len(cube.dates)
        if self.hx.x.shape[:2] != (S, T * 24) or int(self.hx.T) != T or pd.Timestamp(self.hx.d0) != cube.dates[0]:
            raise ValueError("HXHourly is not on the daily cube's site × hour axis")
        if np.shape(extra) != (S, T * 24, len(HOURLY_EXTRA)):
            raise ValueError(f"extra must be (S, T·24, {len(HOURLY_EXTRA)}) = {(S, T * 24, len(HOURLY_EXTRA))}; "
                             f"got {np.shape(extra)}")
        self.extra = extra
        self.cfg = cfg or GBMNWPConfig()                # only dd_base_c and ew_decay are read here (V07)
        self.fb = SondeGBMNWP(self.cfg, horizons=(DAILY_H,))._builder(self.data)   # the stamped frozen builder
        lat = self.data.static["lat"].to_numpy(float)
        self._lat_dl = np.where(np.isfinite(lat), lat, 40.0)                       # stamped _det_blocks convention
        self._daily: tuple[str | None, dict | None] = (None, None)

    # ------------------------------------------------------------------ rows and inputs
    def rows(self, si, ti) -> tuple[np.ndarray, np.ndarray]:
        si = np.asarray(si, dtype=np.int64).ravel()
        ti = np.asarray(ti, dtype=np.int64).ravel()
        if si.shape != ti.shape:
            raise ValueError("si and ti differ in length")
        S, T = len(self.data.cube.sites), len(self.data.cube.dates)
        if si.size and (si.min() < 0 or si.max() >= S or ti.min() < 0 or ti.max() >= T):
            raise IndexError("row outside the cube")
        return si, ti

    def product(self, use: str) -> np.ndarray:
        if use not in self.hxt.raw_products:
            raise KeyError(f"no raw product registered under {use!r} (HXTensors.set_raw_product)")
        p = self.hxt.raw_products[use]
        if not isinstance(p, np.ndarray) or p.ndim != 4 or p.shape[-1] != len(NWP.FIELDS) or p.shape[2] < 3:
            raise ValueError("exactly one declared NWP product (S, T, L ≥ 3, F) per use")
        return p

    def release(self) -> None:
        """Drop the cached daily blocks."""
        self._daily = (None, None)

    # ------------------------------------------------------------------ targets
    def targets(self, v: str, lead: int, si, ti):
        """(anomaly, clim mean, clim sd, label mask) at the target hour (d + 1)·24 + ℓ − 1. The mask is that of
        `HXTensors.hourly_targets`: issue rule, finite value, finite climatology. A target past the hourly axis has
        no label."""
        _check_unit(v, lead)
        si, ti = self.rows(si, ti)
        hx, j = self.hx, HX_VARS.index(v)
        nh = hx.x.shape[1]
        tgt = (ti + 1) * 24 + int(lead) - 1
        m, s = _clim_at(hx, si, j, tgt[:, None])
        m, s = m[:, 0].astype(np.float64), s[:, 0].astype(np.float64)
        y = np.where(tgt < nh, hx.x[si, np.minimum(tgt, nh - 1), j], np.nan).astype(np.float64)
        ok = (ti >= hx.issue_start[si, j]) & np.isfinite(y) & np.isfinite(m) & np.isfinite(s)
        return np.where(ok, y - m, np.nan), m, s, ok

    # ------------------------------------------------------------------ blocks
    def _series(self, u: str):
        if u in HX_VARS:
            return self.hx.x, HX_VARS.index(u)
        return self.extra, HOURLY_EXTRA.index(u)

    def hourly_block(self, si, ti, lead: int) -> tuple[dict, dict, np.ndarray]:
        """Group 1. Returns (columns, rows blanked per variable, row mask of any blanked cell)."""
        hod = target_hour_of_day(lead)
        nh = self.hx.x.shape[1]
        idx = (ti[:, None] - 1) * 24 + np.arange(48)[None, :]          # day d − 1 (0..23) and day d (24..47)
        inside = (idx >= 0) & (idx < nh)
        idxc = np.clip(idx, 0, nh - 1)
        last_idx = (ti + 1) * 24 - 1
        out, blanked = {}, {}
        any_bad = np.zeros(si.size, bool)
        for u in HOURLY_INPUTS:
            arr, j = self._series(u)
            w = np.where(inside, arr[si[:, None], idxc, j], np.nan).astype(np.float64)
            prev, day = w[:, :24], w[:, 24:]
            st = {"last": w[:, -1], "same_d0": day[:, hod], "same_d1": prev[:, hod]}
            st["mean_d0"], st["min_d0"], st["max_d0"] = _day_stats(day)
            st["mean_d1"], st["min_d1"], st["max_d1"] = _day_stats(prev)
            st["amp_d0"] = st["max_d0"] - st["min_d0"]
            st["slope6"] = _ols_slope(w[:, -SLOPE_HOURS:])
            for name in HOURLY_STATS:
                out[f"h_{u}_{name}"] = st[name]
            if u in HX_VARS:                                           # V24: u's hourly window must have ended
                jv = HX_VARS.index(u)
                cm, _ = _clim_at(self.hx, si, jv, last_idx[:, None])
                end = self.hx.ref_end_day[si, jv]
                ok = (end >= 0) & (ti >= end)
                out[f"h_{u}_anom_last"] = np.where(ok, st["last"] - cm[:, 0], np.nan)
                blanked[u] = int((~ok).sum())
                any_bad |= ~ok
        return out, blanked, any_bad

    def daily_table(self, v: str, si, ti) -> pd.DataFrame:
        """Group 2 before blanking: the stamped `FeatureBuilder.table(v, si, ti, 1)` over the frozen target, context
        and gridMET-lag-1 blocks of v."""
        if self._daily[0] != v:
            self._daily = (None, None)
            if v not in self.data.cube.variables:
                raise ValueError(f"{v!r} is not a variable of the daily cube")
            fb = self.fb
            self._daily = (v, {**fb.target_block(v), **fb.context_block(exclude=v),
                               **fb.weather_block(self.data.weather)})
        return self.fb.table(v, si, ti, DAILY_H, blocks=self._daily[1])

    def blank_daily(self, X: pd.DataFrame, v: str, si, ti) -> tuple[dict, int, np.ndarray]:
        """V24 on the daily table, with the stamped predicate `prep.clim_usable` (issue day ≥ daily window end):
        - `anom0_<u>` is NaN where u's window has not ended (the stamped `blank_unusable_context`);
        - the target's own climatology columns are NaN where v's window has not ended.

        Returns (rows blanked per variable, cells blanked, row mask)."""
        miss = [c for c in TARGET_CLIM_COLS if c not in X.columns]
        if miss:
            raise RuntimeError(f"the stamped daily table lacks {miss}")
        ctx = [c[len("anom0_"):] for c in X.columns if c.startswith("anom0_")]
        ok = clim_usable(self.data, si, ti, variables=[v, *ctx])
        groups = [(v, TARGET_CLIM_COLS)] + [(u, (f"anom0_{u}",)) for u in ctx]
        per, cells, any_bad = {}, 0, np.zeros(len(X), bool)
        for k, (u, cols) in enumerate(groups):
            bad = ~ok[:, k]
            nb = int(bad.sum())
            if not nb:
                continue
            for c in cols:
                a = X[c].to_numpy(copy=True)
                a[bad] = np.nan
                X[c] = a
            per[u] = nb
            cells += nb * len(cols)
            any_bad |= bad
        return per, cells, any_bad

    def target_hour_forcing(self, si, ti, lead: int, use: str):
        """§5.3 forcing at the target hour (air temperature °C, shortwave W m⁻², precipitation mm h⁻¹). The
        computation of `HXTensors.forecast_forcing` (same product slice, lead days 1–3 plus day 4's Tmin for day 3's
        evening, DOY, sunrise and templates), untransformed and with NaN kept."""
        hxt = self.hxt
        p = self.product(use)[si, ti, :4]
        tmax, tmin = p[..., NWP.F_IDX["tmax_c"]], p[..., NWP.F_IDX["tmin_c"]]
        prc, sw = p[..., NWP.F_IDX["precip_mm"]], p[..., NWP.F_IDX["srad_wm2"]]
        day0 = hxt.dates[ti] + pd.Timedelta(days=1)
        doy = (pd.DatetimeIndex(day0).dayofyear.to_numpy()[:, None] + np.arange(p.shape[1])[None, :] - 1) % 365 + 1
        lat, lon, tz = hxt.lat[si], hxt.lon[si], hxt.tz[si]
        rise = TPL.sunrise_hour(lat[:, None], lon[:, None], doy, tz[:, None])
        k = int(lead) - 1
        return (TPL.hourly_temperature(tmax, tmin, rise)[:, k], TPL.hourly_shortwave(sw, lat, lon, doy, tz)[:, k],
                TPL.hourly_precip(prc)[:, k])

    def forecast_block(self, si, ti, lead: int, use: str) -> dict:
        """Group 3, from the product registered under `use` (bias-corrected GEFS c00, raw units)."""
        K = lead_days(lead)
        p = np.asarray(self.product(use)[si, ti], dtype=np.float32)               # (n, L, F)
        out = {}
        for k in range(K):
            for name, f in FC_FIELDS:
                out[f"nwp_{name}_l{k + 1}"] = p[:, k, NWP.F_IDX[f]]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            b = NWP.gbm_nwp_blocks(p[:, None], K, base_c=self.cfg.dd_base_c, decay=self.cfg.ew_decay)
        out["nwp_dd_cum"], out["nwp_dd_ew"] = b["nwp_dd_cum"][:, 0], b["nwp_dd_ew"][:, 0]
        out["nwp_tair_hour"], out["nwp_sw_hour"], out["nwp_prate_hour"] = self.target_hour_forcing(si, ti, lead, use)
        out["nwp_avail_t"], out["nwp_avail_p"] = b["nwp_avail_t"][:, 0], b["nwp_avail_p"][:, 0]
        return out

    def calendar_block(self, si, ti, lead: int) -> dict:
        """Group 4: the target hour, day of year and day length."""
        K = lead_days(lead)
        ang = 2 * np.pi * (target_hour_of_day(lead) + 0.5) / 24
        d = self.fb.target_doy(ti, K)                                              # stamped DOY convention
        doy_dl = (self.data.cube.dates[ti].dayofyear.to_numpy() - 1 + K) % 365       # stamped _det_blocks
        return {"tgt_hod_sin": np.full(si.size, np.sin(ang)), "tgt_hod_cos": np.full(si.size, np.cos(ang)),
                "tgt_doy_sin": np.sin(2 * np.pi * d / 365.25), "tgt_doy_cos": np.cos(2 * np.pi * d / 365.25),
                "tgt_day_length": day_length(self._lat_dl[si], doy_dl[:, None])[:, 0]}

    # ------------------------------------------------------------------ table
    def table(self, v: str, lead: int, si, ti, *, use: str) -> tuple[pd.DataFrame, dict]:
        """(X, V24 blanking counts) for rows (si, ti) of unit (v, ℓ). Columns: hourly, daily, forecasts, calendar."""
        _check_unit(v, lead)
        si, ti = self.rows(si, ti)
        self.product(use)
        parts = []
        acc = {"n_rows": 0, "n_rows_blanked": 0, "n_cells_blanked": 0,
               "blanked_per_variable": {"daily": {}, "hourly": {}}}
        for a in range(0, max(si.size, 1), CHUNK_ROWS):
            s, t = si[a:a + CHUNK_ROWS], ti[a:a + CHUNK_ROWS]
            hourly, hb, hbad = self.hourly_block(s, t, lead)
            daily = self.daily_table(v, s, t)
            db, dcells, dbad = self.blank_daily(daily, v, s, t)
            X = pd.concat([_frame(hourly), daily, _frame(self.forecast_block(s, t, lead, use)),
                           _frame(self.calendar_block(s, t, lead))], axis=1)
            parts.append(X)
            acc["n_rows"] += int(s.size)
            acc["n_rows_blanked"] += int((hbad | dbad).sum())
            acc["n_cells_blanked"] += int(sum(hb.values())) + dcells
            for grp, cnt in (("hourly", hb), ("daily", db)):
                for u, n in cnt.items():
                    if n:
                        acc["blanked_per_variable"][grp][u] = acc["blanked_per_variable"][grp].get(u, 0) + n
        X = parts[0] if len(parts) == 1 else pd.concat(parts, axis=0, ignore_index=True)
        if not X.columns.is_unique:
            raise RuntimeError("duplicate feature column names")
        cols = list(X.columns)
        nh, nf = len(hourly_columns()), len(forecast_columns(lead))
        if (cols[:nh] != hourly_columns() or cols[-len(CALENDAR_COLUMNS) - nf:-len(CALENDAR_COLUMNS)]
                != forecast_columns(lead) or tuple(cols[-len(CALENDAR_COLUMNS):]) != CALENDAR_COLUMNS):
            raise RuntimeError("feature columns are not in the declared order")
        acc["columns"] = [c for c in cols if c in TARGET_CLIM_COLS or c.startswith("anom0_")
                          or c.endswith("_anom_last")]
        return X, acc


def build_features(hxt, extra, v: str, lead: int, si, ti, *, use: str) -> tuple[pd.DataFrame, dict]:
    """One-off convenience: :meth:`HourlyFeatures.table`. Drivers keep one :class:`HourlyFeatures` instead, so the
    daily blocks are computed once per variable."""
    return HourlyFeatures(hxt, extra).table(v, lead, si, ti, use=use)


# ----------------------------------------------------------------------------------------------- model

class GBMHourly:
    """Fit, resume and forecast of GBM-hourly units (v, ℓ) for one configuration (`cfg`, e.g. :func:`hourly_config`).
    ``features`` is a :class:`HourlyFeatures`. It may be shared by the Q19, Q and LS objects of one fold."""

    def __init__(self, features: HourlyFeatures, cfg: GBMNWPConfig):
        _check_config(cfg)
        if (features.cfg.dd_base_c, features.cfg.ew_decay) != (cfg.dd_base_c, cfg.ew_decay):
            raise ValueError("the feature builder uses other degree-day settings than the configuration")
        self.features, self.cfg = features, cfg
        self.gbm = SondeGBMNWP(cfg, horizons=(DAILY_H,))      # the stamped LightGBM parameters (`_params`)
        self.units: dict = {}            # (v, ℓ) -> boosters and constants of the unit (read from the store)
        self.rows_info: dict = {}        # (v, ℓ) -> row record
        self.blanked: dict = {}          # (v, ℓ) -> V24 blanking counts of the fit and early-stopping tables
        self.scale_floor: dict = {}      # v -> LS scale floor and the sites it was computed from
        self.feature_columns: dict = {}  # (v, ℓ) -> columns

    # ------------------------------------------------------------------ rows
    def labelled_rows(self, v: str, lead: int, si, ti, *, cap: int | None, salt: int):
        """(si, ti, anomaly, clim sd, n before the cap): the passed rows with a label for (v, ℓ), then the seeded
        site-stratified cap (early-stopping rows only; fit rows are passed with cap None)."""
        a, _, s, ok = self.features.targets(v, lead, si, ti)
        si, ti = self.features.rows(si, ti)
        si, ti, y, s = si[ok], ti[ok], a[ok], s[ok]
        rng = np.random.default_rng([int(self.cfg.seed), zlib.crc32(v.encode()), int(lead), int(salt)])
        pick = stratified_cap(si, cap, rng)
        return si[pick], ti[pick], y[pick], s[pick], int(si.size)

    def _scale_floor(self, v: str, si, ti) -> dict:
        """LS scale floor = scale_floor_frac × the median hourly climatological sd over the fit sites that have a fit
        row allowed by v's issue rule. Their reference windows ended before those rows: in-fold fit data only (§6,
        V24)."""
        hx, j = self.features.hx, HX_VARS.index(v)
        sites = np.unique(si[ti >= hx.issue_start[si, j]])
        cs = hx.clim_sd[sites, j]
        val = float(self.cfg.scale_floor_frac * np.nanmedian(cs)) if cs.size and np.isfinite(cs).any() else 1e-3
        self.scale_floor[v] = {"n_fit_sites": int(np.unique(si).size), "n_used": int(sites.size), "value": val}
        return self.scale_floor[v]

    # ------------------------------------------------------------------ fit
    def fit_var_lead(self, v: str, lead: int, *, fit_rows, es_rows, use: str, es_use: str | None = None,
                     store_root=None, process=None, config: str, log=print) -> dict:
        """Fit (or read from their files) every booster of unit (v, ℓ) for configuration `config`.
        - `fit_rows` and `es_rows` are (si, ti) pairs: `HXTensors.train_rows` of the fit sites and of the
          early-stopping sites.
        - `use` and `es_use` name the raw product (archived GEFS c00) of the fit and early-stopping rows.
        - `store_root` is the booster root of this arm, seed and fold (a temporary one if None).
        - `process` is the driver's `GBMProcess` (needed for device gpu).

        Raises `gbm_resume.ProcessBudgetReached` when the process may not start the next booster; calling again
        continues."""
        import lightgbm as lgb

        _check_unit(v, lead)
        _check_config(self.cfg, config)
        lead = int(lead)
        es_use = use if es_use is None else es_use
        _check_use(use, es_use)
        f_si, f_ti = self.features.rows(*fit_rows)
        e_si, e_ti = self.features.rows(*es_rows)
        T = len(self.features.data.cube.dates)
        for name, s, t in (("fit", f_si, f_ti), ("early-stopping", e_si, e_ti)):
            if np.unique(s * T + t).size != s.size:
                raise ValueError(f"duplicate {name} rows")
        if np.intersect1d(f_si, e_si).size:
            raise ValueError("early-stopping sites must not be fit sites (amendment §6)")
        if process is None:
            if self.cfg.device != "cpu":
                raise ValueError("a GPU fit needs the GBMProcess of the driver (GPU lock, G-6)")
            process = GR.GBMProcess("adhoc", "adhoc", self.cfg, log=log)
        elif process.cfg.device != self.cfg.device:
            raise ValueError(f"process device {process.cfg.device!r} differs from the configuration's "
                             f"{self.cfg.device!r}")
        tmp = None
        if store_root is None:
            tmp = tempfile.TemporaryDirectory(prefix="sonde_r3_gbm_hourly_")
            store_root = tmp.name
        directory = unit_dir(store_root, v, lead)
        lock = GR.unit_lock(directory)
        try:
            out = self._fit_unit(lgb, v, lead, (f_si, f_ti), (e_si, e_ti), use, es_use, directory, process, config)
        finally:
            lock.close()
            if tmp is not None:
                tmp.cleanup()
        log(f"[gbm_hourly] {config} {v} lead {lead} h: n_fit={out['n_fit']} n_es={out['n_es']} "
            f"skipped={out['skipped']} rounds={out.get('rounds')}")
        return out

    def _fit_unit(self, lgb, v, lead, fit_rows, es_rows, use, es_use, directory, process, config) -> dict:
        cfg, feats = self.cfg, self.features
        si, ti, y_fit, s_fit, n_total = self.labelled_rows(v, lead, *fit_rows, cap=None, salt=0)
        if int(si.size) != n_total:
            raise RuntimeError("GBM ruling G-2: the fit rows are not the full labelled rows")
        esi, eti, y_es, s_es, n_es_total = self.labelled_rows(v, lead, *es_rows, cap=cfg.es_max_rows, salt=1)
        info = {"n_fit_rows_in": int(fit_rows[0].size), "fit_rows_in_sha256": GR.array_sha(*fit_rows),
                "n_es_rows_in": int(es_rows[0].size), "es_rows_in_sha256": GR.array_sha(*es_rows),
                "n_fit_total": n_total, "n_fit": int(si.size), "max_fit_rows": None,
                "n_es_total": n_es_total, "n_es": int(esi.size), "es_max_rows": int(cfg.es_max_rows),
                "fit_rows_sha256": GR.array_sha(si, ti), "es_rows_sha256": GR.array_sha(esi, eti)}
        dates = feats.data.cube.dates
        if si.size:
            last_target = dates[ti.max()] + pd.Timedelta(days=1) + pd.Timedelta(hours=lead - 1)
            info.update({"fit_issue_min": str(dates[ti.min()].date()), "fit_issue_max": str(dates[ti.max()].date()),
                         "fit_target_max": last_target.isoformat(), "fit_sites": int(np.unique(si).size),
                         "es_sites": int(np.unique(esi).size)})
        self.rows_info[(v, lead)] = info
        unit = {"arm": ARM, "variable": v, "lead_h": lead, "seed": int(cfg.seed), "quantile_mode": cfg.quantile_mode,
                "quantile_levels": int(cfg.quantile_levels), "use": use, "es_use": es_use, **info}
        if si.size < MIN_FIT_ROWS or esi.size < MIN_ES_ROWS:
            GR.UnitStore(directory, config=config, process=process, info={**unit, "skipped": True}).close("skipped")
            self.units[(v, lead)] = {"skipped": True}
            return {**info, "variable": v, "lead_h": lead, "config": config, "skipped": True}
        X_fit, bl_fit = feats.table(v, lead, si, ti, use=use)
        X_es, bl_es = feats.table(v, lead, esi, eti, use=es_use)
        cols = list(X_fit.columns)
        if list(X_es.columns) != cols:
            raise RuntimeError("fit and early-stopping tables have different columns")
        self.blanked[(v, lead)] = {"fit": bl_fit, "es": bl_es}
        self.feature_columns[(v, lead)] = cols
        floor = self._scale_floor(v, *fit_rows) if cfg.quantile_mode == "location_scale" else None
        base = self.gbm._params()
        xf, xe = GR.frame_sha(X_fit), GR.frame_sha(X_es)
        unit.update({"skipped": False, "n_columns": len(cols), "columns_sha256": GR._sha(cols), "columns": cols,
                     "x_fit_sha256": xf, "x_es_sha256": xe, "settings": {k: base[k] for k in sorted(base)},
                     "max_rounds": int(cfg.max_rounds), "early_stopping_rounds": int(cfg.early_stopping_rounds)})
        if floor is not None:
            unit["scale_floor"] = floor
        store = GR.UnitStore(directory, config=config, process=process, info=unit)
        metas = {}

        def booster(name, params, y, yes):
            key, parts = GR.booster_key(params, max_rounds=cfg.max_rounds,
                                        early_stopping_rounds=cfg.early_stopping_rounds, x_fit=xf,
                                        y_fit=GR.array_sha(y), x_es=xe, y_es=GR.array_sha(yes), columns=cols)

            def fit(counter):
                ds = lgb.Dataset(X_fit, y, free_raw_data=False)
                vs = [lgb.Dataset(X_es, yes, reference=ds)]
                return lgb.train(params, ds, num_boost_round=cfg.max_rounds, valid_sets=vs,
                                 callbacks=[lgb.log_evaluation(0), counter,
                                            lgb.early_stopping(cfg.early_stopping_rounds, verbose=False)])

            b, meta = store.get(name, key, parts, fit, check=X_es)
            metas[name] = GR.booster_brief(meta)
            return b

        try:
            if cfg.quantile_mode == "quantile":
                levels = QUANTILES if int(cfg.quantile_levels) == 19 else QLEVELS
                boosters = [booster(qname(a), {**base, "objective": "quantile", "alpha": float(a)}, y_fit, y_es)
                            for a in levels]
                pc = np.stack([b.predict(X_es) for b in boosters], 1)
                q19 = np.sort(pc, axis=1) if int(cfg.quantile_levels) == 19 else interp_quantiles(pc)
                res = {"es_cov90": float(np.mean((y_es >= q19[:, 0]) & (y_es <= q19[:, -1])))}
                unit_obj = {"mode": "quantile", "boosters": boosters}
            else:
                fl = floor["value"]
                loc = booster("ls_loc", {**base, "objective": "l1"}, y_fit, y_es)
                r_fit = (y_fit - loc.predict(X_fit)) / np.maximum(s_fit, fl)
                r_es0 = (y_es - loc.predict(X_es)) / np.maximum(s_es, fl)
                sc = booster("ls_scale", {**base, "objective": "l2"}, np.log(np.abs(r_fit) + 1e-3),
                             np.log(np.abs(r_es0) + 1e-3))
                r = r_es0 / np.exp(sc.predict(X_es))
                r = r[np.isfinite(r)]
                res_q = np.quantile(r, QUANTILES)                  # residual quantiles: early-stopping rows
                res = {"n_residual_rows": int(r.size), "scale_floor": floor}
                unit_obj = {"mode": "location_scale", "loc": loc, "scale": sc, "res_q": res_q, "floor": fl}
        except BaseException as e:
            store.close(f"error:{type(e).__name__}")       # no effect if the store has closed itself (budget, …)
            raise
        store.close("complete")
        self.units[(v, lead)] = {**unit_obj, "columns": cols}
        return {**info, **res, "variable": v, "lead_h": lead, "config": config, "use": use, "es_use": es_use,
                "skipped": False, "blanked": self.blanked[(v, lead)], "columns": cols,
                "rounds": [m["best_iteration"] for m in metas.values()], "boosters": metas}

    # ------------------------------------------------------------------ forecast
    def predict(self, v: str, lead: int, si, ti, *, use: str) -> np.ndarray:
        """(n, 19) model-space quantiles of unit (v, ℓ) from the boosters read from the store. Rows whose issue day
        the rule of v does not allow, and every row of a skipped unit, are NaN."""
        _check_unit(v, lead)
        _check_use(use)
        lead = int(lead)
        if (v, lead) not in self.units:
            raise KeyError(f"unit {(v, lead)} was not fitted or read by this object (call fit_var_lead first)")
        u = self.units[(v, lead)]
        si, ti = self.features.rows(si, ti)
        q = np.full((si.size, len(QUANTILES)), np.nan, np.float32)
        if u.get("skipped") or not si.size:
            return q
        ok = ti >= self.features.hx.issue_start[si, HX_VARS.index(v)]
        if not ok.any():
            return q
        s, t = si[ok], ti[ok]
        _, cm, cs, _ = self.features.targets(v, lead, s, t)
        X, _ = self.features.table(v, lead, s, t, use=use)
        if list(X.columns) != u["columns"]:
            raise RuntimeError("the forecast table's columns differ from the fitted unit's")
        if u["mode"] == "quantile":
            pk = np.stack([b.predict(X) for b in u["boosters"]], 1)
            qq = np.sort(pk, axis=1) if pk.shape[1] == len(QUANTILES) else interp_quantiles(pk)
            q[ok] = cm[:, None] + qq
        else:
            sd = np.maximum(cs, u["floor"]) * np.exp(u["scale"].predict(X))
            q[ok] = (cm + u["loc"].predict(X))[:, None] + sd[:, None] * u["res_q"][None, :]
        return q

    def predict_all(self, si, ti, *, use: str) -> np.ndarray:
        """(n, 5, 3, 19) model-space quantiles, axes LEADS_H × PRIMARY × levels. Every unit must have been fitted or
        read by this object."""
        miss = [(v, ld) for ld in LEADS_H for v in PRIMARY if (v, ld) not in self.units]
        if miss:
            raise KeyError(f"units not fitted or read: {miss}")
        si, ti = self.features.rows(si, ti)
        out = np.full((si.size, len(LEADS_H), len(PRIMARY), len(QUANTILES)), np.nan, np.float32)
        for a, ld in enumerate(LEADS_H):
            for b, v in enumerate(PRIMARY):
                out[:, a, b] = self.predict(v, ld, si, ti, use=use)
        return out

    def drop(self, v: str, lead: int) -> None:
        """Free the boosters of a unit after its forecasts are written (they stay in the store)."""
        self.units.pop((v, int(lead)), None)
