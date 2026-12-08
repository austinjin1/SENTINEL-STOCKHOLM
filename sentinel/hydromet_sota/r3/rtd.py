# MIT License — Bryan Cheng, 2026
# Part of SENTINEL v2
"""R-TDc (amendment §6): the round-2 R-TD recipe re-run in the round-3 common schema, in both label forms.

* **Recipe, unchanged:** ``configs/hydromet_sota/v2/rtd.yaml`` (pinned; ``common.yaml`` training recipe; the published
  hidden size 100 and dropout 0.5), the frozen ``gso_mt`` :class:`Trainer`, network, loss, early-stopping criterion and
  resume logic.
* **Schema, the only change:** :class:`R3Trainer` overrides ``_arrays`` so the network reads the round-3 inputs — the 11
  site-cell forcing channels, the 4 solar channels and the frozen day-of-year harmonics (dynamic, 19), and the 40
  RiverATLAS statics with C1's log1p transform (static, 40) — each standardised on the fold's FINAL fit sites x train
  block. Labels, label scales and the criterion are the frozen ones.
* **Rows:** the round-3 US pool (the locations of ``processed/hydromet_r3_pool``, its hygiene: every DO label at a
  mixed-sensor site and every duplicated grab row removed), folds and early-stopping groups of
  :mod:`sentinel.hydromet_sota.r3.loro`.
* **Forms:** ``fixed`` (grab rows, share 0.5) and ``published`` (no grab rows: sonde and USGS daily labels only).
"""

from __future__ import annotations

import dataclasses
import json

import numpy as np
import pandas as pd

from ...models.hydromet.data import FORCING_VARS, doy_harmonics
from ..gso_mt import data as VD
from ..gso_mt.solar import SOLAR_CHANNELS
from ..gso_mt.trainer import Trainer
from . import guards as G
from . import loro as L
from . import pool as P
from . import train as TRN

FORMS = ("fixed", "published")
N_DYN = len(FORCING_VARS) + 4 + 4          # forcing + solar + DOY harmonics
N_STATIC = 40


@dataclasses.dataclass
class R3V2:
    v2: VD.V2Train                # hygienic subset over the round-3 pool locations, in pool order
    sites: list
    kind: np.ndarray
    region: np.ndarray
    basin_group: np.ndarray
    static: pd.DataFrame          # elev_m + the 40 schema statics, pool order
    info: dict


def load_r3_v2(*, log=print) -> R3V2:
    """The pinned arch-v2 pool restricted to the round-3 locations, with the round-3 label hygiene."""
    G.install_open_guard()
    pins = P.verify_pool_pins()
    cfg = json.loads(P.CONFIG.read_text())
    static_cols = ["elev_m"] + list(cfg["schema"]["static"])
    loc = G.guarded_read_parquet(P.POOL_DIR / "locations.parquet")
    loc = loc[loc["keep"]].set_index("site")
    stat = G.guarded_read_parquet(P.POOL_DIR / "statics_riveratlas.parquet").set_index("site")
    dup = G.guarded_read_parquet(P.POOL_DIR / "grab_duplicates.parquet")
    v2 = VD.load_v2_train(grab=True, require_pins=True, log=log)
    pos_all = {s: i for i, s in enumerate(v2.data.sites)}
    want = [s for s in v2.data.sites if s in loc.index]
    v2s = v2.subset(np.array([pos_all[s] for s in want], int))
    del v2
    mixed = loc.reindex(want)["do_mixed_sensor"].fillna(False).to_numpy(bool)
    for j, k in enumerate(VD.DAILY):
        if k.startswith("DO_"):
            v2s.daily[mixed, :, j] = np.nan
    v2s.inst_val[mixed, :, 1] = np.nan
    v2s.inst_hour[mixed, :, 1] = np.nan
    hr = v2s.hourly_row[mixed]
    if (hr >= 0).any():
        v2s.hourly[hr[hr >= 0], ..., 1] = np.nan
    n_dup = 0
    if len(dup):
        pos = {s: i for i, s in enumerate(want)}
        dpos = {d: j for j, d in enumerate(v2s.data.dates)}
        for r in dup.itertuples(index=False):
            i, j = pos.get(r.dropped), dpos.get(pd.Timestamp(r.date))
            vi = {"T": 0, "DO": 1}.get(str(r.var))
            if i is not None and j is not None and vi is not None:
                v2s.inst_val[i, j, vi] = np.nan
                v2s.inst_hour[i, j, vi] = np.nan
                n_dup += 1
    lw = loc.reindex(want)
    info = {"pool_pins": pins, "v2_pins_sha256": v2s.info.get("pins_sha256"), "n_sites": len(want),
            "do_mixed_sensor_sites": int(mixed.sum()), "grab_duplicate_cells_removed": n_dup}
    return R3V2(v2s, want, lw["kind"].to_numpy(), lw["region"].to_numpy(), lw["basin_group"].to_numpy(),
                stat.reindex(want)[static_cols], info)


def fold_v2(r: R3V2, fold: str, form: str):
    """(V2Train for fold k and form, es_idx, scored_idx). Index sets come from :func:`loro.fold_sets`."""
    if form not in FORMS:
        raise ValueError(form)
    fit_idx, es_idx, scored = L.fold_sets(r, fold)
    k = r.kind
    train = np.flatnonzero(r.region != fold)
    es_all = np.setdiff1d(train, fit_idx)                    # every location of the early-stopping groups
    v2f = dataclasses.replace(
        r.v2, fit_idx=fit_idx[np.isin(k[fit_idx], ["final_sonde", "lever_usgs"])], inner_idx=es_idx,
        final_fit_idx=fit_idx[k[fit_idx] == "final_sonde"], grab_fit_idx=fit_idx[k[fit_idx] == "grab"],
        grab_inner_idx=es_all[k[es_all] == "grab"])
    if form == "published":
        v2f = dataclasses.replace(v2f, grab_fit_idx=np.array([], int), grab_inner_idx=np.array([], int),
                                  inst_val=np.full_like(v2f.inst_val, np.nan),
                                  inst_hour=np.full_like(v2f.inst_hour, np.nan))
    return v2f, es_idx, scored


def r3_inputs(v2, static: pd.DataFrame, ref_idx):
    """Schema inputs standardised on ``ref_idx`` (the fold's FINAL fit sites) x train block (the whole frame)."""
    F = len(FORCING_VARS)
    forc = v2.data.forc[:, :, :F].astype("float64")
    ref = forc[ref_idx].reshape(-1, F)
    fm, fs = np.nanmean(ref, 0), np.maximum(np.nanstd(ref, 0), 1e-6)
    sol = v2.solar.astype("float64")
    sref = sol[ref_idx].reshape(-1, sol.shape[-1])
    sm, ss = np.nanmean(sref, 0), np.maximum(np.nanstd(sref, 0), 1e-6)
    cal = doy_harmonics(v2.data.dates).to_numpy(dtype="float64")
    S, T = forc.shape[:2]
    z = lambda a, m, s: np.nan_to_num(np.clip((a - m) / s, -10, 10), nan=0.0).astype("float32")  # noqa: E731
    dyn = np.concatenate([z(forc, fm, fs), z(sol, sm, ss), np.broadcast_to(cal[None], (S, T, cal.shape[1]))
                          .astype("float32")], axis=-1)
    cols = [c for c in static.columns if c != "elev_m"]
    x = TRN.static_matrix(static, cols)
    xm, xs = np.nanmean(x[ref_idx], 0), np.nanstd(x[ref_idx], 0)
    xs[~np.isfinite(xs) | (xs == 0)] = 1.0
    st = z(x, xm, xs)
    names_d = [f"f_{v}" for v in FORCING_VARS] + [f"solar_{c}" for c in SOLAR_CHANNELS] + \
              list(doy_harmonics(v2.data.dates[:1]).columns)
    return dyn, st, names_d, cols


class R3Trainer(Trainer):
    """The frozen trainer, reading the round-3 schema inputs (``_arrays`` only)."""

    def __init__(self, cfg, static: pd.DataFrame, **kw):
        super().__init__(cfg, **kw)
        self.static = static
        self.expect_inputs = (N_DYN, N_STATIC)
        self.r3_inputs = None

    def _arrays(self, v2):
        if self.scales is None:
            self.scales = VD.fit_scales(v2)                 # frozen label scales and criterion factors
        dyn, st, dn, sn = r3_inputs(v2, self.static, v2.final_fit_idx)
        Yd, inst, hourly = VD.standardise_labels(v2, self.scales)
        self.n_dyn, self.n_static = dyn.shape[-1], st.shape[-1]
        if (self.n_dyn, self.n_static) != tuple(self.expect_inputs):
            raise RuntimeError(f"inputs {self.n_dyn} dynamic / {self.n_static} static; expected {self.expect_inputs}")
        self.info["inputs"] = {"dynamic": dn, "static": sn}
        self.r3_inputs = (dyn, st)
        return dyn, st, Yd, inst, hourly


def to_units(daily: np.ndarray, scales) -> dict:
    """Model-space daily statistics (n, T, 7) -> physical units, keyed as the J_T scorer reads them."""
    out = daily * scales.label_std[None, None, :daily.shape[-1]] + scales.label_mean[None, None, :daily.shape[-1]]
    j = VD.DAILY.index
    return {"tw": out[..., j("T_mean")], "dmax": out[..., j("T_max")], "d7": out[..., j("T_7dadm")],
            "do_mean": out[..., j("DO_mean")], "do_min": out[..., j("DO_min")]}
