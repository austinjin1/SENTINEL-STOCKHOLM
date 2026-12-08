# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""SONDE-HX data path (`docs/preregistration/sonde_round3_amendment.md` §2.1–§2.2, §3.1, §5, §6).

**Reused unchanged, by import:** the stamped round-v2 tensors (`sonde_v2.data_v2.V2Tensors`).
- They provide the daily 365-d hindcast, statics, the daily GEFS c00 product slot, and the 336-h hourly hindcast
  channels, with the F-03 / F-5 blanking.
- So SONDE-HX and every network reference see SONDE-HF's daily inputs and its batch logic.
- The hourly hindcast channels come from :func:`load_hourly_inputs`: the stamped loader's recipe with discharge and
  gage added (§3.1(2)). They read :func:`merged_hourly_dir`, a directory of symlinks to the two hourly tiers (the
  stamped tier and the round-3 snapshot; no site is in both). They are installed in the attributes the stamped
  `batch` reads, so the F-03 blanking of the hourly channels is the stamped one.

**Added here (round 3):**
- **Hourly-IV targets.** Hourly means of Approved IV, local standard time, read with the stamped
  `sonde_v2.hourly.hourly_series`.
  - Primary: temperature, SC, DO. Auxiliary: turbidity, pH.
  - Model space as the daily tier (`sonde.data.to_model_space`).
- **The design-B reference window** per site × variable, from the stamped `ref_window_hourly_clim`: first 730 days,
  ≥ 365 days with data, hour × month mean and sd.
  - Issue rule: issue day ≥ window end + 42 days (§2.2).
  - Inputs derived from a variable's climatology are blanked before that variable's window end (the V24 principle).
- **The diel-persistence anchor** (§3.1(5)): the stamped `naive_point("diel")`, standardised by the target hour's
  climatology.
- **The hourly forecast forcing** (§3.1(4), §5.3): the product's daily Tmax / Tmin / P / SW for lead days 1–3,
  disaggregated by `templates`. Plus hour of day, solar elevation, day length, lead and an availability flag.
- **Secondary daily targets** (days 1–7): IV-defined daily mean / min / max of the hourly values (≥ 20 observed
  hours), on the day's mean hourly climatology (one affine map per variable and day, so the ordering is kept).

Issue time is 00:00 LST after issue day d. Lead ℓ (h) targets hour index (d + 1)·24 + ℓ − 1 (stamped convention).

**Review fixes of code-pin entry 08:**
- **F1:** every hourly standardisation divides by max(hour × month SD, floor). Per variable and fold, the floor is
  0.05 × the pooled SD of the raw (model-space) target over the fold's fit rows: the lead's default rule of
  2026-12-08. `set_scale_floor` must run before any batch; `yh_cs` is the floored SD.
- **F5:**
  - The hourly hindcast also carries, per HX variable, the anomaly against its hour × month climatology (V24-blanked).
    It also carries sin(solar elevation) and day length.
  - Declared (re-check R5f): discharge and gage have no hourly anomaly channel. They have no hourly reference
    climatology, as for GBM-hourly (review F14). Their levels and observed flags are among the 16 stamped-recipe
    channels.
  - The daily hindcast gains day length.
  - The decoder forcing gains day length (`N_FC_CH` = 9). A4 zeroes only `FC_NWP_CHANNELS` (F6).
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from sentinel.core import paths
from sentinel.data.reserved import exclude_reserved
from sentinel.models.sonde.data import to_model_space
from sentinel.models.sonde_v2 import hourly as H
from sentinel.models.sonde_v2.data_v2 import HOURLY_COLS, day_length
from sentinel.models.sonde_v2.nwp import F_IDX

from . import templates as TPL

PRIMARY = ("temp_c_mean", "spcond_uscm_mean", "do_mgl_mean")
AUX = ("turb_fnu_mean", "ph_median")
HX_VARS = PRIMARY + AUX
LEADS_H = tuple(H.LEADS_H)                     # (6, 12, 24, 48, 72)
H_FC = 72
DAYS_D = 7
REF_EMBARGO_DAYS = 42
N_FC_CH = 9                                    # T_air, SW, P, hod sin, hod cos, sin(elev), lead/72, available,
                                               # day length / 24 (review F5)
FC_NWP_CHANNELS = (0, 1, 2, 7)                 # the forecast fields and their availability flag (A4 zeroes these)
N_HOURLY_ADDED = len(("temp", "sc", "do", "turb", "ph")) + 2   # F5: 5 hourly anomalies, sin(elevation), day length
TIERS = ("sonde_hourly", "sonde_hourly_round3")


def merged_hourly_dir(dest: Path | None = None) -> tuple[Path, dict]:
    """A directory of symlinks <site>.parquet → the file in whichever hourly tier holds it (reserved sites refused).
    Returns the path and a record (counts per tier, sha256 of the sorted 'site<TAB>target' list)."""
    dest = Path(dest or paths.RUNS_ROOT / "sonde" / "round3" / "cache" / "hourly_merged")
    dest.mkdir(parents=True, exist_ok=True)
    seen, per = {}, {}
    for tier in TIERS:
        d = paths.processed(tier) / "sites"
        files = sorted(d.glob("*.parquet")) if d.is_dir() else []
        keep = set(exclude_reserved([f.stem for f in files]))
        per[tier] = 0
        for f in files:
            if f.stem in keep and f.stem not in seen:
                seen[f.stem] = f.resolve()
                per[tier] += 1
    for s, target in seen.items():
        link = dest / f"{s}.parquet"
        if link.is_symlink() and os.readlink(link) == str(target):
            continue
        if link.exists() or link.is_symlink():
            link.unlink()
        link.symlink_to(target)
    for link in dest.glob("*.parquet"):                        # drop links no tier holds any more
        if link.stem not in seen:
            link.unlink()
    listing = "\n".join(f"{s}\t{t}" for s, t in sorted(seen.items()))
    return dest, {"per_tier": per, "n_sites": len(seen), "listing_sha256": hashlib.sha256(listing.encode()).hexdigest()}


def utc_offsets(sites) -> dict:
    """Standard-time UTC offset per site, from the site registry, exactly as the stamped drivers read it."""
    sreg = pd.read_parquet(paths.PROCESSED / "sites" / "sites.parquet").set_index("site_key")["utc_offset_h"]
    return {s: float(sreg.get(f"USGS-{s}", -6.0)) for s in sites}


HOURLY_INPUTS = ("temp_c_mean", "do_mgl_mean", "spcond_uscm_mean", "ph_median", "turb_fnu_mean",
                 "discharge_cfs_mean", "gage_ft_mean")
HOURLY_INPUT_COLS = {**HOURLY_COLS, "discharge_cfs_mean": ("discharge_cfs_mean", "discharge_cfs_prov"),
                     "gage_ft_mean": ("gage_ft_mean", "gage_ft_prov")}


def load_hourly_inputs(data, st, utc: dict, hourly_dir: Path):
    """The hourly hindcast channels of amendment §3.1(2): T, DO, SC, pH, turbidity, discharge and gage.

    This is the stamped `data_v2.load_hourly_cube` recipe with the two hydrologic channels added (round 3; the
    stamped loader carries five WQ channels). Per variable: the model-space level standardised with the SAME
    per-site summaries as the daily tensors (`st.m_site`, `st.s_site`), clipped to ±8, NaN → 0, and an observed
    flag. Then hour-of-day sin/cos. Provisional values dropped. Returns (cube float16 (n, T·24, 2V + 2), row map,
    variable names, index of each variable in `st.variables` (−1 if absent)), the contract the stamped
    `V2Tensors.batch` uses for the F-03 blanking."""
    sites = list(data.cube.sites)
    keep = set(exclude_reserved([s for s in sites if (Path(hourly_dir) / f"{s}.parquet").exists()]))
    rows = np.full(len(sites), -1, dtype=np.int64)
    T, d0 = len(data.cube.dates), data.cube.dates[0]
    Vh = len(HOURLY_INPUTS)
    hod = np.arange(T * 24) % 24
    base = np.stack([np.sin(2 * np.pi * hod / 24), np.cos(2 * np.pi * hod / 24)], -1).astype(np.float16)
    cubes = []
    for i, s in enumerate(sites):
        if s not in keep:
            continue
        df = pd.read_parquet(Path(hourly_dir) / f"{s}.parquet")
        t = pd.DatetimeIndex(df.index).tz_convert("UTC").tz_localize(None)
        hi = (((t + pd.Timedelta(hours=float(utc.get(s, -6.0)))) - d0) / pd.Timedelta(hours=1)).to_numpy().astype(np.int64)
        ok = (hi >= 0) & (hi < T * 24)
        x = np.zeros((T * 24, 2 * Vh + 2), np.float16)
        x[:, 2 * Vh:] = base
        for j, v in enumerate(HOURLY_INPUTS):
            col, prov = HOURLY_INPUT_COLS[v]
            if col not in df or v not in st.variables:
                continue
            k = st.variables.index(v)
            val = df[col].to_numpy(float)
            good = ok & np.isfinite(val) & ~(df[prov].fillna(False).to_numpy(bool) if prov in df
                                             else np.zeros(len(df), bool))
            lvl = np.clip((to_model_space(v, val[good]) - st.m_site[i, k]) / st.s_site[i, k], -8, 8)
            x[hi[good], j] = np.nan_to_num(lvl)
            x[hi[good], Vh + j] = 1.0
        rows[i] = len(cubes)
        cubes.append(x)
    cube = np.stack(cubes) if cubes else np.zeros((0, T * 24, 2 * Vh + 2), np.float16)
    vmap = [st.variables.index(v) if v in st.variables else -1 for v in HOURLY_INPUTS]
    return cube, rows, list(HOURLY_INPUTS), vmap


def site_meta(sites) -> pd.DataFrame:
    """lat, lon, huc4 and utc_offset_h per site from the site registry (index = site id; missing → NaN)."""
    reg = pd.read_parquet(paths.PROCESSED / "sites" / "sites.parquet").set_index("site_key")
    keys = [f"USGS-{s}" for s in sites]
    m = reg.reindex(keys)[["lat", "lon", "huc4", "utc_offset_h"]]
    m.index = list(sites)
    return m


def build_v2_tensors(data, *, fit_sites: np.ndarray, utc: dict, hourly_dir: Path, L: int = 7):
    """The stamped V2Tensors (daily hindcast, statics, NWP slot, F-03 blanking in `batch`), built WITHOUT its own
    hourly loader; the round-3 hourly channels of :func:`load_hourly_inputs` are then installed in the attributes
    the stamped `batch` reads (`hourly`, `hourly_row`, `hourly_vars`, `hourly_vmap`)."""
    from sentinel.models.sonde_v2.data_v2 import V2Tensors
    from sentinel.models.sonde_v2.prep import NOT_MODELLED

    ten = V2Tensors(data, variables=[v for v in data.cube.variables if v not in NOT_MODELLED], L=L,
                    use_weather=True, hourly=False, utc_offset=utc, stat_sites=fit_sites)
    ten.hourly, ten.hourly_row, ten.hourly_vars, ten.hourly_vmap = load_hourly_inputs(data, ten.st, utc, hourly_dir)
    return ten


@dataclass
class HXHourly:
    """Raw model-space hourly values and the design-B reference climatology of HX_VARS for every cube site."""
    d0: pd.Timestamp
    T: int
    x: np.ndarray                    # (S, T·24, V) float32, NaN missing (Approved only)
    clim_mean: np.ndarray            # (S, V, 24, 12) float32, NaN if no reference window
    clim_sd: np.ndarray              # (S, V, 24, 12) float32
    ref_end_day: np.ndarray          # (S, V) int, −1 if no reference window
    has: np.ndarray                  # (S,) bool: the site has an hourly table
    info: dict = field(default_factory=dict)

    @property
    def issue_start(self) -> np.ndarray:
        return np.where(self.ref_end_day >= 0, self.ref_end_day + REF_EMBARGO_DAYS, np.iinfo(np.int32).max)


def load_hx_hourly(data, utc: dict, hourly_dir: Path) -> HXHourly:
    sites = list(data.cube.sites)
    d0, T = data.cube.dates[0], len(data.cube.dates)
    V = len(HX_VARS)
    x = np.full((len(sites), T * 24, V), np.nan, np.float32)
    cm = np.full((len(sites), V, 24, 12), np.nan, np.float32)
    cs = np.full_like(cm, np.nan)
    ref_end = np.full((len(sites), V), -1, np.int64)
    has = np.zeros(len(sites), bool)
    for i, s in enumerate(sites):
        p = Path(hourly_dir) / f"{s}.parquet"
        if not p.exists():
            continue
        df = pd.read_parquet(p)
        has[i] = True
        for j, v in enumerate(HX_VARS):
            col, prov = HOURLY_COLS[v]
            raw = H.hourly_series(df, col, prov, utc.get(s, -6.0), d0, T)
            z = np.where(np.isfinite(raw), to_model_space(v, raw), np.nan).astype(np.float32)
            x[i, :, j] = z
            c = H.ref_window_hourly_clim(z, d0)
            if c is not None:
                cm[i, j], cs[i, j] = c
                ref_end[i, j] = int(np.flatnonzero(np.isfinite(z))[0] // 24) + 730
    return HXHourly(d0=d0, T=T, x=x, clim_mean=cm, clim_sd=cs, ref_end_day=ref_end, has=has,
                    info={"n_sites_hourly": int(has.sum()),
                          "n_site_vars_with_window": {v: int((ref_end[:, j] >= 0).sum()) for j, v in enumerate(HX_VARS)}})


def _month_of_day(hx: HXHourly, n_days: int) -> np.ndarray:
    """Month index (0-11) of day k = 0 … n_days − 1 after hx.d0, cached on hx (a speed-only change in entry 16: the
    values equal pandas' calendar months of d0 + k days, as before)."""
    cache = getattr(hx, "_month_cache", None)
    if cache is None or cache.size < n_days:
        n = max(int(n_days), (hx.T + 400) if getattr(hx, "T", None) else int(n_days))
        cache = (pd.DatetimeIndex(hx.d0 + pd.to_timedelta(np.arange(n), unit="D")).month.to_numpy() - 1).astype(np.int8)
        hx._month_cache = cache
    return cache


def _clim_at(hx: HXHourly, si: np.ndarray, j: int, hour_idx: np.ndarray):
    """clim mean/sd (n, K) of variable j at absolute hour indices hour_idx (n, K) for sites si (n,)."""
    hod = hour_idx % 24
    day = np.clip(hour_idx, 0, None) // 24
    month = _month_of_day(hx, int(day.max()) + 1 if day.size else 1)[day]
    return hx.clim_mean[si[:, None], j, hod, month], hx.clim_sd[si[:, None], j, hod, month]


class HXTensors:
    """One batch = the stamped V2Tensors batch plus the round-3 keys documented in the module docstring."""

    def __init__(self, ten, hx: HXHourly, lat: np.ndarray, lon: np.ndarray, utc: dict):
        self.ten, self.hx = ten, hx
        self.lat, self.lon = np.asarray(lat, float), np.asarray(lon, float)
        self.tz = np.array([utc.get(s, -6.0) for s in ten.data.cube.sites], float)
        self.dates = ten.data.cube.dates
        self.raw_products: dict[str, np.ndarray] = {}
        self.sd_floor: np.ndarray | None = None          # (V,) model-space floor of the hourly SD (F1); set per fold
        self.floor_info: dict = {}

    # ------------------------------------------------------------------ scale floor (F1)
    SENSOR_RESOLUTION = {"temp_c_mean": 0.1, "spcond_uscm_mean": 1.0, "do_mgl_mean": 0.1, "turb_fnu_mean": 0.1,
                         "ph_median": 0.1}             # raw units: USGS reporting resolution (counts only, F1)
    LOG_OFFSET = {"spcond_uscm_mean": 1.0, "turb_fnu_mean": 0.1}      # model space log(x + offset)

    def set_scale_floor(self, fit_rows: tuple, *, frac: float = 0.05, n_max: int = 200_000,
                        seed: int = 20261207) -> dict:
        """F1, the lead's default rule (2026-12-08; the amendment fixes no value for the hourly path): per variable,
        floor = ``frac`` × the pooled SD of the RAW (model-space) hourly target over the fold's TRAINING rows (the fit
        rows, the five leads, labels allowed by the issue rule; a seeded sample of ≤ ``n_max`` rows). Every hourly
        standardisation then divides by max(hour × month SD, floor), and ``yh_cs`` returns that floored SD.

        Returns, per variable: the floor; the number of fit sites with ≥ 1 hour × month cell below it ("sites
        floored"); the max |z| on the sample before and after the floor; and, as counts only, the fit sites with
        ≥ 1 cell whose SD is below the sensor's reporting resolution (suspected flat lines; nothing is dropped)."""
        hx, V = self.hx, len(HX_VARS)
        si, ti = (np.asarray(a) for a in fit_rows)
        if si.size > n_max:
            sel = np.sort(np.random.default_rng(seed).choice(si.size, n_max, replace=False))
            si, ti = si[sel], ti[sel]
        tgt = (ti[:, None] + 1) * 24 + np.asarray(LEADS_H)[None, :] - 1
        nh = hx.x.shape[1]
        sites = np.unique(np.asarray(fit_rows[0]))
        floors, info = np.ones(V, np.float64), {}
        for j, v in enumerate(HX_VARS):
            ok_issue = ti >= hx.issue_start[si, j]
            yy = hx.x[si[:, None], np.clip(tgt, 0, nh - 1), j]
            m, sd = _clim_at(hx, si, j, tgt)
            good = ok_issue[:, None] & (tgt < nh) & np.isfinite(yy) & np.isfinite(m) & np.isfinite(sd)
            raw = yy[good]
            floors[j] = frac * float(np.std(raw)) if raw.size > 1 else 1e-6
            floors[j] = max(floors[j], 1e-6)
            with np.errstate(all="ignore"):
                z0 = np.abs((yy - m) / np.maximum(sd, 1e-6))[good]
                z1 = np.abs((yy - m) / np.maximum(sd, floors[j]))[good]
            cells = hx.clim_sd[sites, j]                                          # (n_sites, 24, 12)
            below = np.nanmin(np.where(np.isfinite(cells), cells, np.inf), axis=(1, 2))
            raw_sd = cells if v not in self.LOG_OFFSET else cells * np.exp(hx.clim_mean[sites, j])
            flat = np.nanmin(np.where(np.isfinite(raw_sd), raw_sd, np.inf), axis=(1, 2))
            info[v] = {"floor": floors[j], "pooled_raw_sd": float(np.std(raw)) if raw.size > 1 else None,
                       "n_label_rows_sample": int(raw.size), "n_fit_sites": int(sites.size),
                       "n_sites_floored": int((below < floors[j]).sum()),
                       "max_abs_z_before": float(z0.max()) if z0.size else None,
                       "max_abs_z_after": float(z1.max()) if z1.size else None,
                       "n_sites_cell_sd_below_sensor_resolution": int((flat < self.SENSOR_RESOLUTION[v]).sum())}
        self.sd_floor = floors
        self.floor_info = {"frac": frac, "rule": "frac x pooled raw SD of the fold's fit-row targets (lead default "
                                                 "rule, 2026-12-08)", "per_variable": info}
        return self.floor_info

    def _sd(self, s: np.ndarray, j: int) -> np.ndarray:
        if self.sd_floor is None:
            raise RuntimeError("hourly scale floor not set (F1): call set_scale_floor(fit rows) for the fold first")
        return np.maximum(s, self.sd_floor[j])

    def set_raw_product(self, use: str, product: np.ndarray) -> None:
        """Register the RAW-unit product (S, T, L, F) for ``use`` (°C, mm, W m⁻²): the stamped V2Tensors keeps only
        the standardised copy, and the §5.3 templates need physical units. Same array as given to
        ``ten.set_products(use, ...)``."""
        self.raw_products[use] = product

    # ------------------------------------------------------------------ rows
    def train_rows(self, sites: np.ndarray, t_lo: int, t_hi: int) -> tuple[np.ndarray, np.ndarray]:
        """(site, issue day) rows of ``sites`` with issue days in [t_lo, t_hi] (inclusive; every lead's target hour
        inside the cube) where at least one PRIMARY variable has a finite target at some lead on an issue day its
        reference-window rule allows."""
        t_hi = min(t_hi, self.hx.T - (DAYS_D + 1))
        ti_all = np.arange(max(t_lo, 0), t_hi + 1)
        out_s, out_t = [], []
        for s in np.asarray(sites):
            if not self.hx.has[s]:
                continue
            keep = np.zeros(ti_all.size, bool)
            for j in range(len(PRIMARY)):
                ok_issue = ti_all >= self.hx.issue_start[s, j]
                if not ok_issue.any():
                    continue
                y = H.targets_at(self.hx.x[s, :, j], ti_all)
                keep |= ok_issue & np.isfinite(y).any(1)
            out_s.append(np.full(int(keep.sum()), s, np.int64))
            out_t.append(ti_all[keep])
        if not out_s:
            return np.zeros(0, np.int64), np.zeros(0, np.int64)
        return np.concatenate(out_s), np.concatenate(out_t)

    # ------------------------------------------------------------------ forcing
    def forecast_forcing(self, si: np.ndarray, ti: np.ndarray, use: str) -> np.ndarray:
        """(B, 72, N_FC_CH) hourly forcing for the 72 forecast hours from the product registered under ``use``
        (lead days 1–3; perfect-prog sample in training, the archived GEFS c00 forecast out-of-fold). Lead day 4 enters
        only through its Tmin, which ends day 3's evening segment of the temperature template (§5.3: "linear to the
        next sunrise"); its hours are not used."""
        p = self.raw_products[use][si, ti, :4]                                   # (B, 4, F) raw units
        tmax, tmin = p[..., F_IDX["tmax_c"]], p[..., F_IDX["tmin_c"]]
        prc, sw = p[..., F_IDX["precip_mm"]], p[..., F_IDX["srad_wm2"]]
        day0 = (self.dates[ti] + pd.Timedelta(days=1))
        doy = (pd.DatetimeIndex(day0).dayofyear.to_numpy()[:, None] + np.arange(p.shape[1])[None, :] - 1) % 365 + 1
        rise = TPL.sunrise_hour(self.lat[si][:, None], self.lon[si][:, None], doy, self.tz[si][:, None])
        tair = TPL.hourly_temperature(tmax, tmin, rise)[:, :H_FC]                # (B, 72)
        swh = TPL.hourly_shortwave(sw, self.lat[si], self.lon[si], doy, self.tz[si])[:, :H_FC]
        ph = TPL.hourly_precip(prc)[:, :H_FC]
        h = np.tile(np.arange(24) + 0.5, 3)[None, :]
        elev = TPL.solar_elevation(self.lat[si][:, None], self.lon[si][:, None], np.repeat(doy[:, :3], 24, axis=1), h,
                                   self.tz[si][:, None])
        avail = np.repeat(np.isfinite(tmax[:, :3]) & np.isfinite(tmin[:, :3]), 24, axis=1)
        dlen = np.repeat(day_length(self.lat[si], doy[:, :3]), 24, axis=1) / 24.0
        ang = 2 * np.pi * (np.arange(H_FC) % 24 + 0.5) / 24
        f = np.stack([np.where(avail, (tair - 10.0) / 10.0, 0.0),
                      np.where(avail & np.isfinite(swh), swh / 300.0, 0.0),
                      np.where(avail & np.isfinite(ph), np.log1p(np.maximum(ph, 0)), 0.0),
                      np.broadcast_to(np.sin(ang), tair.shape), np.broadcast_to(np.cos(ang), tair.shape),
                      np.sin(elev), np.broadcast_to((np.arange(H_FC) + 1) / H_FC, tair.shape),
                      avail.astype(float), dlen], -1)
        return np.nan_to_num(f).astype(np.float32)

    # ------------------------------------------------------------------ targets
    def hourly_targets_raw(self, si: np.ndarray, ti: np.ndarray) -> np.ndarray:
        """(B, 5, V) model-space targets at the five leads: the value where the issue day passes the variable's issue
        rule and the value and its reference climatology are finite (the label rule of `hourly_targets`), else NaN.
        No standardisation, so no fold-derived floor or statistic (entry 18: fold-free Chronos-2 zero-shot)."""
        hx, V = self.hx, len(HX_VARS)
        tgt = (ti[:, None] + 1) * 24 + np.asarray(LEADS_H)[None, :] - 1
        nh = hx.x.shape[1]
        out = np.full((si.size, len(LEADS_H), V), np.nan, np.float32)
        for j in range(V):
            ok_issue = ti >= hx.issue_start[si, j]
            m, s = _clim_at(hx, si, j, tgt)
            yy = hx.x[si[:, None], np.clip(tgt, 0, nh - 1), j]
            good = ok_issue[:, None] & np.isfinite(yy) & np.isfinite(m) & np.isfinite(s)
            out[..., j] = np.where(good, yy, np.nan)
        return out

    def hourly_targets(self, si: np.ndarray, ti: np.ndarray) -> dict:
        """Standardised hourly targets (B, 5, V), mask, climatology at the target hours and the diel anchor."""
        hx, V = self.hx, len(HX_VARS)
        tgt = (ti[:, None] + 1) * 24 + np.asarray(LEADS_H)[None, :] - 1           # (B, 5)
        y = np.full((si.size, len(LEADS_H), V), np.nan, np.float32)
        cm = np.full_like(y, np.nan)
        cs = np.full_like(y, np.nan)
        anc = np.zeros_like(y)
        anc_ok = np.zeros(y.shape, bool)
        nh = hx.x.shape[1]
        for j in range(V):
            ok_issue = ti >= hx.issue_start[si, j]
            m, s = _clim_at(hx, si, j, tgt)
            yy = hx.x[si[:, None], np.clip(tgt, 0, nh - 1), j]
            good = ok_issue[:, None] & np.isfinite(yy) & np.isfinite(m) & np.isfinite(s)
            y[..., j] = np.where(good, (yy - m) / self._sd(s, j), np.nan)
            cm[..., j], cs[..., j] = m, np.where(np.isfinite(s), self._sd(s, j), np.nan)
            # diel-persistence anchor: same hour of day on issue day d + climatological change to the target hour
            same = ti[:, None] * 24 + (np.asarray(LEADS_H)[None, :] - 1) % 24
            xs = hx.x[si[:, None], np.clip(same, 0, nh - 1), j]
            ms, _ = _clim_at(hx, si, j, same)
            point = xs + (m - ms)
            a_ok = ok_issue[:, None] & np.isfinite(point) & np.isfinite(m) & np.isfinite(s)
            anc[..., j] = np.where(a_ok, (point - m) / self._sd(s, j), 0.0)
            anc_ok[..., j] = a_ok
        return {"yh": y, "yh_ok": np.isfinite(y), "yh_cm": np.nan_to_num(cm), "yh_cs": np.nan_to_num(cs, nan=1.0),
                "ah": anc.astype(np.float32), "ah_ok": anc_ok}

    def daily_targets(self, si: np.ndarray, ti: np.ndarray) -> dict:
        """(B, 7, 3·3) IV-defined daily mean/min/max of the PRIMARY variables, standardised per variable-day by the
        day's mean hourly climatology (mean and sd), with ≥ 20 observed hours."""
        hx = self.hx
        out = np.full((si.size, DAYS_D, 3 * len(PRIMARY)), np.nan, np.float32)
        nh = hx.x.shape[1]
        for j in range(len(PRIMARY)):
            ok_issue = ti >= hx.issue_start[si, j]
            for k in range(DAYS_D):
                a = (ti + 1 + k) * 24
                idx = np.clip(a[:, None] + np.arange(24)[None, :], 0, nh - 1)
                blk = hx.x[si[:, None], idx, j]
                n = np.isfinite(blk).sum(1)
                m, s = _clim_at(hx, si, j, idx)
                cmd, csd = np.nanmean(m, 1), np.nanmean(s, 1)
                okd = ok_issue & (n >= 20) & np.isfinite(cmd) & np.isfinite(csd)
                with np.errstate(all="ignore"):
                    stats = np.stack([np.nanmean(blk, 1), np.nanmin(blk, 1), np.nanmax(blk, 1)], -1)
                z = (stats - cmd[:, None]) / self._sd(csd, j)[:, None]
                out[:, k, 3 * j:3 * j + 3] = np.where(okd[:, None], z, np.nan)
        return {"yd": out, "yd_ok": np.isfinite(out)}

    # ------------------------------------------------------------------ batch
    path_before: int = 0             # > 0: batches also carry "yh_path" (MF-LSTM-NWP's assimilated target signal)

    def target_path(self, si: np.ndarray, ti: np.ndarray, before: int) -> np.ndarray:
        """(B, before + 72, V) hourly targets in the SAME standardisation as ``yh`` (each hour on its own hour × month
        reference climatology), over hours (ti + 1)·24 − before … (ti + 1)·24 + 71: the last ``before`` hindcast hours,
        then the 72 forecast hours (lead 1 … 72 h). NaN where missing, or where the issue day precedes the variable's
        issue rule (window end + 42 d), so a blanked variable carries no signal."""
        hx, V = self.hx, len(HX_VARS)
        hrs = (ti[:, None] + 1) * 24 + np.arange(-before, H_FC)[None, :]
        nh = hx.x.shape[1]
        out = np.full((si.size, hrs.shape[1], V), np.nan, np.float32)
        for j in range(V):
            ok_issue = ti >= hx.issue_start[si, j]
            m, s = _clim_at(hx, si, j, hrs)
            yy = hx.x[si[:, None], np.clip(hrs, 0, nh - 1), j]
            good = ok_issue[:, None] & (hrs >= 0) & (hrs < nh) & np.isfinite(yy) & np.isfinite(m) & np.isfinite(s)
            out[..., j] = np.where(good, (yy - m) / self._sd(s, j), np.nan)
        return out

    def hindcast_extra(self, si: np.ndarray, ti: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Review F5 (§3.1(1–2)). (B, 336, 7) extra hourly hindcast channels and (B, 365, 1) daily day length:
        - per HX variable, the anomaly against its hour × month reference climatology, on the floored SD (F1), 0 where
          missing and over EVERY hour of a row whose issue day precedes that variable's window end (V24 / F-03);
        - sin(solar elevation) and day length / 24 for each hindcast hour; day length / 24 for each daily row."""
        hx, V = self.hx, len(HX_VARS)
        hrs = (ti[:, None] + 1) * 24 + np.arange(-336, 0)[None, :]
        nh = hx.x.shape[1]
        out = np.zeros((si.size, 336, V + 2), np.float32)
        for j in range(V):
            ok = (ti >= hx.ref_end_day[si, j]) & (hx.ref_end_day[si, j] >= 0)
            m, s = _clim_at(hx, si, j, hrs)
            yy = hx.x[si[:, None], np.clip(hrs, 0, nh - 1), j]
            with np.errstate(all="ignore"):
                a = (yy - m) / self._sd(s, j)
            out[..., j] = np.where(ok[:, None] & np.isfinite(a), np.clip(a, -8, 8), 0.0)
        day = np.clip(hrs // 24, 0, len(self.dates) - 1)
        doy = pd.DatetimeIndex(self.dates[day.ravel()]).dayofyear.to_numpy().reshape(day.shape)
        out[..., V] = np.sin(TPL.solar_elevation(self.lat[si][:, None], self.lon[si][:, None], doy, hrs % 24 + 0.5,
                                                 self.tz[si][:, None]))
        out[..., V + 1] = day_length(self.lat[si], doy) / 24.0
        dd = np.clip(ti[:, None] + np.arange(-364, 1)[None, :], 0, len(self.dates) - 1)
        ddoy = pd.DatetimeIndex(self.dates[dd.ravel()]).dayofyear.to_numpy().reshape(dd.shape)
        return out, (day_length(self.lat[si], ddoy) / 24.0).astype(np.float32)[..., None]

    def batch(self, si: np.ndarray, ti: np.ndarray, use: str = "train") -> dict:
        b = self.ten.batch(si, ti, use)
        xh_extra, dl_daily = self.hindcast_extra(si, ti)
        if "x_hourly" in b:
            b["x_hourly"] = np.concatenate([b["x_hourly"], xh_extra], -1)
        b["x_dyn"] = np.concatenate([b["x_dyn"], dl_daily], -1)              # day length after the stamped channels
        b["fc_h"] = self.forecast_forcing(si, ti, use)
        b.update(self.hourly_targets(si, ti))
        b.update(self.daily_targets(si, ti))
        if self.path_before > 0:
            b["yh_path"] = self.target_path(si, ti, self.path_before)
        b["v_daily"] = np.asarray(len(self.ten.variables), np.int64)       # x_dyn layout: 3·V per-variable channels first
        return b
