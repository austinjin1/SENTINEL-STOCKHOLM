# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""The round-3 US common pool (amendment §2.3, §4; ``round3_config.json`` ``pool_us``).

Rows, labels and site-cell forcing come from the **pinned arch-v2 pool** (``gso_mt.data.load_v2_train(grab=True,
require_pins=True)``). This module applies, and verifies by sha256, the round-3 location and static tables written
by ``scripts/data/hydromet_r3_us_pool.py`` (``processed/hydromet_r3_pool``):

* keep locations within 1 km of a RiverATLAS reach that have a LORO region;
* replace the statics with the 40 schema attributes (no lat/lon);
* keep only the dynamic channels the round-3 arms read (``tmean_c``, ``tmax_c − tmin_c``, the solar cloud ratio, and
  for GBM parity the 11 site-cell channels);
* drop DO labels at mixed-sensor sites, and drop duplicated grab rows.

Every file read passes :mod:`.guards`. ``subset`` (a list of site keys) serves smoke runs.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json

import numpy as np
import pandas as pd

from ...core import paths
from . import guards as G

POOL_DIR = paths.PROCESSED / "hydromet_r3_pool"
CONFIG = paths.REPO_ROOT / "configs" / "hydromet_sota" / "r3" / "round3_config.json"


def _sha(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


@dataclasses.dataclass
class R3Pool:
    sites: list
    kind: np.ndarray              # final_sonde / lever_usgs / grab
    region: np.ndarray            # LORO region
    basin_group: np.ndarray
    dates: pd.DatetimeIndex
    doy: np.ndarray               # (T,)
    static: pd.DataFrame          # (S, 40 + elev_m), raw units
    forc: np.ndarray              # (S, T, 11) site-cell channels (FORCING_VARS order)
    ta: np.ndarray                # (S, T) tmean_c
    drange: np.ndarray            # (S, T) tmax_c − tmin_c
    cloud: np.ndarray             # (S, T) solar cloud ratio
    solar: np.ndarray             # (S, T, 4)
    y: dict                       # target -> (S, T): temp_c_mean, temp_c_max, temp_c_7dadm, do_mgl_mean, do_mgl_min
    inst_t: np.ndarray            # (S, T) grab temperature
    inst_hour: np.ndarray         # (S, T) local solar hour (NaN: no time)
    lat: np.ndarray
    info: dict


def verify_pool_pins() -> dict:
    pins = json.loads(G.assert_allowed_path(POOL_DIR / "CONTENT_PINS.json").read_text())
    for name in ("locations.parquet", "statics_riveratlas.parquet", "grab_duplicates.parquet"):
        got = _sha(POOL_DIR / name)
        if got != pins[name]:
            raise RuntimeError(f"{name}: sha256 {got[:12]}… differs from CONTENT_PINS.json")
    return pins


def load_r3_pool(*, subset=None, log=print) -> R3Pool:
    from ...models.hydromet.data import FORCING_VARS
    from ..gso_mt import data as VD
    from ..gso_mt.solar import SOLAR_CHANNELS

    G.install_open_guard()
    pins = verify_pool_pins()
    cfg = json.loads(CONFIG.read_text())
    static_cols = ["elev_m"] + list(cfg["schema"]["static"])
    loc = G.guarded_read_parquet(POOL_DIR / "locations.parquet")
    loc = loc[loc["keep"]].set_index("site")
    stat = G.guarded_read_parquet(POOL_DIR / "statics_riveratlas.parquet").set_index("site")
    dup = G.guarded_read_parquet(POOL_DIR / "grab_duplicates.parquet")
    v2 = VD.load_v2_train(grab=True, require_pins=True, log=log)
    sites_all = list(v2.data.sites)
    want = [s for s in sites_all if s in loc.index and (subset is None or s in set(subset))]
    idx = np.array([sites_all.index(s) for s in want], int)
    F = len(FORCING_VARS)
    forc = v2.data.forc[idx][:, :, :F].astype("float32")
    fi = FORCING_VARS.index
    ta = forc[:, :, fi("tmean_c")]
    drange = forc[:, :, fi("tmax_c")] - forc[:, :, fi("tmin_c")]
    solar = v2.solar[idx].astype("float32")
    cloud = solar[:, :, SOLAR_CHANNELS.index("cloud_ratio")]
    dj = VD.DAILY.index
    daily = v2.daily[idx]
    y = {"temp_c_mean": daily[:, :, dj("T_mean")], "temp_c_max": daily[:, :, dj("T_max")],
         "temp_c_7dadm": daily[:, :, dj("T_7dadm")], "do_mgl_mean": daily[:, :, dj("DO_mean")].copy(),
         "do_mgl_min": daily[:, :, dj("DO_min")].copy()}
    mixed = loc.reindex(want)["do_mixed_sensor"].fillna(False).to_numpy(bool)
    for v in ("do_mgl_mean", "do_mgl_min"):
        y[v][mixed] = np.nan
    inst_t = v2.inst_val[idx][:, :, 0].copy()
    inst_hour = v2.inst_hour[idx][:, :, 0].copy()
    if len(dup):
        pos = {s: i for i, s in enumerate(want)}
        dpos = {d: j for j, d in enumerate(v2.data.dates)}
        for r in dup[dup["var"] == "T"].itertuples(index=False):
            i, j = pos.get(r.dropped), dpos.get(pd.Timestamp(r.date))
            if i is not None and j is not None:
                inst_t[i, j] = np.nan
    lat = v2.data.static["lat"].to_numpy()[idx] if "lat" in v2.data.static.columns else np.full(len(idx), np.nan)
    info = {"pool_pins": pins, "v2_pins_sha256": v2.info.get("pins_sha256"), "n_sites": len(want),
            "n_by_kind": pd.Series(loc.reindex(want)["kind"]).value_counts().to_dict(),
            "do_mixed_sensor_sites": int(mixed.sum()), "config_version": cfg["version"]}
    return R3Pool(want, loc.reindex(want)["kind"].to_numpy(), loc.reindex(want)["region"].to_numpy(),
                  loc.reindex(want)["basin_group"].to_numpy(), v2.data.dates,
                  v2.data.dates.dayofyear.to_numpy(), stat.reindex(want)[static_cols], forc, ta, drange, cloud, solar,
                  y, inst_t, inst_hour, lat, info)
